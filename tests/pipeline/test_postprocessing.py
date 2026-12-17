# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from types import MappingProxyType

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from divi.pipeline._compilation import _map_rows_to_nodes, batch_lineage
from divi.pipeline._postprocessing import (
    _build_basis,
    _counts_to_cost_variance,
    _counts_to_expvals,
    _counts_to_observable_covariance,
    _counts_to_probs,
    _counts_to_wrs_cost_variance,
    _expval_dicts_to_indexed,
    _read_wrs_values,
)
from divi.pipeline.abc import (
    OBS_GROUP_AXIS,
    PARAM_SET_AXIS,
    ChildResults,
    ContractViolation,
)
from tests._helpers import exact_match
from tests.pipeline._helpers import (
    build_measurement_pipeline,
    get_first_node,
    meta_from_circuit,
)


def _trace_measurement(
    env,
    observable,
    n_qubits=None,
    grouping_strategy="wires",
    parametric=False,
    **stage_kw,
):
    """Forward pass of one counts-measured observable, with its lineage and node.

    ``env`` must sample: a backend that computes expectation values itself takes
    the analytic path under every grouping, which carries no counts. A
    ``parametric`` circuit gets one row per parameter set.
    """
    if n_qubits is None:
        n_qubits = observable.num_qubits
    qc = QuantumCircuit(n_qubits)
    readout = {"observable": observable}
    if parametric:
        theta = Parameter("theta")
        qc.rz(theta, 0)
        readout["parameters"] = (theta,)
    pipeline = build_measurement_pipeline(
        meta_from_circuit(qc, **readout),
        grouping_strategy=grouping_strategy,
        **stage_kw,
    )
    trace = pipeline.run_forward_pass("x", env)
    return (
        trace,
        batch_lineage(trace.final_batch),
        get_first_node(trace),
    )


def _map_rows(trace, n_param_sets=1):
    """Each raw row's node, as the pipeline routes them."""
    return _map_rows_to_nodes(trace.final_batch, n_param_sets)


def _map_rows_to_spec_keys(raw):
    """Each raw row's node in a hand-built batch keyed by its spec label alone."""
    return {key: key[:1] for key in raw}


def _trace_weighted_random(env, observable, parametric=False):
    """``_trace_measurement`` under weighted-random sampling, with its shot plan."""
    trace, lineage, _ = _trace_measurement(
        env, observable, parametric=parametric, shot_distribution="weighted_random"
    )
    (plan,) = next(iter(trace.stage_tokens[1].values())).shot_plans
    return trace, lineage, plan


def _read_plan_rows(plan, rows):
    """The group term weights and empty-draw count of ``plan`` for each row."""
    weights = {bk: plan.term_weights_by_group[dict(bk)[OBS_GROUP_AXIS]] for bk in rows}
    return weights, dict.fromkeys(rows, plan.empty_draws)


def _list_rows_per_param_set(trace, counts_by_param_set) -> ChildResults:
    """Raw results of every branch of a parametric trace, one histogram per
    parameter set."""
    lineage = batch_lineage(trace.final_batch, len(counts_by_param_set))
    return {
        bk: counts_by_param_set[dict(bk)[PARAM_SET_AXIS]] for bk in lineage.values()
    }


class TestCountsToExpvals:
    """Spec: _counts_to_expvals converts shot counts to expvals as a post-processing step."""

    @pytest.mark.parametrize("obs_qubit, expected", [(0, -1.0), (1, -1.0), (2, 1.0)])
    def test_single_qubit_term_maps_to_correct_qubit(
        self, dummy_sampling_pipeline_env, obs_qubit, expected
    ):
        # Counts keyed with qubit 0 leftmost: "110" -> q0=1, q1=1, q2=0, so
        # <Z0>=<Z1>=-1 and <Z2>=+1. Three qubits (not two) so a partial
        # reversal is distinguishable from a full one: a 0<->2 swap would flip
        # <Z0> and <Z2> and be caught here.
        observable = SparsePauliOp.from_sparse_list(
            [("Z", [obs_qubit], 1.0)], num_qubits=3
        )
        trace, lineage_by_label, _ = _trace_measurement(
            dummy_sampling_pipeline_env, observable
        )
        raw: ChildResults = {bk: {"110": 100} for bk in lineage_by_label.values()}

        result = _counts_to_expvals(raw, trace.final_batch, _map_rows(trace))

        assert result
        for value in result.values():
            assert value == {0: pytest.approx(expected)}

    def test_a_result_key_no_circuit_was_compiled_for_is_refused(
        self, dummy_sampling_pipeline_env
    ):
        trace, _, _ = _trace_measurement(
            dummy_sampling_pipeline_env, SparsePauliOp("Z")
        )
        stray = (("spec", "elsewhere"), (OBS_GROUP_AXIS, 0))

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                f"No compiled circuit produced the result key {stray!r}; results "
                "must come back under the labels their circuits were compiled with."
            ),
        ):
            _counts_to_expvals({stray: {"0": 1}}, trace.final_batch, _map_rows(trace))

    def test_multi_obs_group_returns_dict_in_term_order(
        self, dummy_sampling_pipeline_env
    ):
        # Three wire-disjoint terms -> per-term <Z_q> keyed by term index.
        observable = SparsePauliOp.from_sparse_list(
            [("Z", [0], 0.5), ("Z", [1], 0.3), ("Z", [2], 0.2)], num_qubits=3
        )
        trace, lineage_by_label, _ = _trace_measurement(
            dummy_sampling_pipeline_env, observable
        )

        # Counts giving distinct <Z0>=0.4, <Z1>=0.6, <Z2>=0.8, so any qubit
        # permutation (not just a full reversal) is caught by an order-sensitive
        # (per-index) assertion.
        raw: ChildResults = {
            bk: {"000": 40, "100": 30, "010": 20, "001": 10}
            for bk in lineage_by_label.values()
        }

        result = _counts_to_expvals(raw, trace.final_batch, _map_rows(trace))

        assert result
        for d in result.values():
            assert len(d) == 3
            assert d[0] == pytest.approx(0.4)  # <Z0>
            assert d[1] == pytest.approx(0.6)  # <Z1>
            assert d[2] == pytest.approx(0.8)  # <Z2>


class TestCountsToCostVariance:
    """Spec: _counts_to_cost_variance estimates the cost's shot-noise variance
    Σ_g Var_g(Σ_i c_i λ_i)/M_g from raw counts, covariance included."""

    @pytest.fixture
    def single_z_trace(self, dummy_sampling_pipeline_env):
        """Forward pass for a single-qubit parametric ``<Z0>`` cost (one
        measurement group)."""
        trace, lineage, _ = _trace_measurement(
            dummy_sampling_pipeline_env, SparsePauliOp("Z"), parametric=True
        )
        return trace, lineage

    @pytest.mark.parametrize(
        ("observable", "n_qubits", "counts", "expected"),
        [
            (SparsePauliOp("Z"), 1, {"0": 75, "1": 25}, 0.0075),
            (SparsePauliOp("Z"), 1, {"0": 100}, 0.0),
            (
                SparsePauliOp.from_list([("Z", 0.5), ("Z", 0.5)]),
                1,
                {"0": 75, "1": 25},
                0.0075,
            ),
            (
                SparsePauliOp.from_list([("IZ", 0.0), ("ZI", 1.0)]),
                2,
                {"00": 75, "01": 25},
                0.0075,
            ),
            (SparsePauliOp("Z"), 2, {"00": 75, "10": 25}, 0.0075),
            (SparsePauliOp("Z"), 1, {"0": 1}, 0.0),
        ],
        ids=[
            "analytic-formula",
            "saturated-pauli",
            "duplicate-terms",
            "zero-coefficient-first",
            "narrow-observable",
            "one-shot",
        ],
    )
    def test_single_group_matches_analytic_formula(
        self, dummy_sampling_pipeline_env, observable, n_qubits, counts, expected
    ):
        trace, lineage, node = _trace_measurement(
            dummy_sampling_pipeline_env, observable, n_qubits
        )
        raw: ChildResults = {bk: counts for bk in lineage.values()}

        variances = list(
            _counts_to_cost_variance(raw, trace.final_batch, _map_rows(trace)).values()
        )

        assert sum(len(group) for group in node.measurement_groups) == len(
            set(observable.paulis.to_labels())
        )
        assert variances == [pytest.approx(expected)]
        assert variances[0] >= 0.0

    def test_sums_weighted_terms_within_and_across_groups(
        self, dummy_sampling_pipeline_env
    ):
        # <Z_q0>=0.4 and <Z_q1>=0.6 in the Z group, <XX>=0.4.
        observable = SparsePauliOp.from_list([("ZI", 2.0), ("IZ", 0.5), ("XX", 1.5)])
        trace, lineage, node = _trace_measurement(
            dummy_sampling_pipeline_env, observable
        )
        z_counts = {"00": 50, "10": 30, "01": 20}
        xx_counts = {"00": 70, "10": 30}
        raw: ChildResults = {
            bk: (
                xx_counts
                if "XX" in node.measurement_groups[dict(bk)[OBS_GROUP_AXIS]]
                else z_counts
            )
            for bk in lineage.values()
        }

        # <Z_q0 Z_q1> = 0, so the Z terms' covariance is -0.4 * 0.6.
        z_group = 4.0 * (1 - 0.6**2) + 0.25 * (1 - 0.4**2) + 2 * 2.0 * 0.5 * -0.24
        expected = (z_group + 2.25 * (1 - 0.4**2)) / 100
        assert list(
            _counts_to_cost_variance(raw, trace.final_batch, _map_rows(trace)).values()
        ) == [pytest.approx(expected)]

    def test_pools_a_term_across_the_weighted_groups_that_measure_it(self):
        # Shadow-style overlapping groups: ZZ bases cover both terms, ZX and ZY
        # only Z on qubit 0.
        spec_key = (("spec", "circ"),)
        batch = {
            spec_key: meta_from_circuit(
                QuantumCircuit(2),
                observable=SparsePauliOp.from_list([("IZ", 2.0), ("ZZ", 0.5)]),
            ).set_measurement_groups((("ZI", "ZZ"), ("ZI",)))
        }
        # Factors are scale × term weight: 0.4 × (2.0, 1.5) and 0.6 × 1.0.
        factors = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): np.array([0.8, 0.6]),
            (*spec_key, (OBS_GROUP_AXIS, 1)): 0.6,
        }
        # <Z_q0>=0.5 and <ZZ>=0 in the pair, <Z_q0>=-0.5 alone.
        raw: ChildResults = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): {"00": 15, "10": 5, "01": 15, "11": 5},
            (*spec_key, (OBS_GROUP_AXIS, 1)): {"00": 5, "10": 15},
        }

        (variance,) = _counts_to_cost_variance(
            raw, batch, _map_rows_to_spec_keys(raw), factors
        ).values()

        # Per-shot values: 1.6·z_q0 + 0.3·z_q0·z_q1 in the pair, 1.2·z_q0 alone;
        # each group's mean comes from the pooled <Z_q0> = 0.1 and <ZZ> = 0.
        z_estimate = 0.4 * 2.0 * 0.5 + 0.6 * 1.0 * -0.5
        pair_square = (20 * 1.9**2 + 20 * 1.3**2) / 40
        assert variance == pytest.approx(
            (pair_square - (1.6 * z_estimate) ** 2) / 40
            + (1.2**2 - (1.2 * z_estimate) ** 2) / 20
        )

    def test_multi_observable_cost_variance_is_their_covariance_for_every_key(
        self, dummy_sampling_pipeline_env
    ):
        observables = (SparsePauliOp("Z"), SparsePauliOp.from_list([("Z", 2.0)]))
        trace, _, _ = _trace_measurement(
            dummy_sampling_pipeline_env, observables, 1, parametric=True
        )
        counts = {"0": 75, "1": 25}
        raw = _list_rows_per_param_set(trace, [counts, counts])

        result = _counts_to_cost_variance(raw, trace.final_batch, _map_rows(trace, 2))

        assert len(result) == 2
        for covariance in result.values():
            np.testing.assert_allclose(
                covariance, 0.0075 * np.array([[1.0, 2.0], [2.0, 4.0]])
            )

    def test_zero_shot_key_leaves_other_keys_intact(self, single_z_trace):
        trace, _ = single_z_trace
        raw = _list_rows_per_param_set(trace, [{}, {"0": 75, "1": 25}])
        cost_key_of = {
            dict(bk)[PARAM_SET_AXIS]: tuple(ax for ax in bk if ax[0] != OBS_GROUP_AXIS)
            for bk in raw
        }

        result = _counts_to_cost_variance(raw, trace.final_batch, _map_rows(trace, 2))

        assert set(result) == set(cost_key_of.values())
        assert np.isnan(result[cost_key_of[0]])
        assert result[cost_key_of[1]] == pytest.approx(0.0075)

    def test_zero_shots_returns_nan(self, single_z_trace):
        trace, lineage_by_label = single_z_trace
        raw: ChildResults = {bk: {} for bk in lineage_by_label.values()}
        result = _counts_to_cost_variance(raw, trace.final_batch, _map_rows(trace))
        assert result
        assert all(np.isnan(v) for v in result.values())

    def test_variance_scales_inversely_with_shots(self, single_z_trace):
        trace, lineage_by_label = single_z_trace
        raw_low: ChildResults = {
            bk: {"0": 75, "1": 25} for bk in lineage_by_label.values()
        }
        raw_high: ChildResults = {
            bk: {"0": 750, "1": 250} for bk in lineage_by_label.values()
        }
        var_low = next(
            iter(
                _counts_to_cost_variance(
                    raw_low, trace.final_batch, _map_rows(trace)
                ).values()
            )
        )
        var_high = next(
            iter(
                _counts_to_cost_variance(
                    raw_high, trace.final_batch, _map_rows(trace)
                ).values()
            )
        )
        # Same <Z>=0.5, 10× shots → exactly 10× smaller variance.
        assert var_low == pytest.approx(10.0 * var_high)


class TestCountsToObservableCovariance:
    """Spec: _counts_to_observable_covariance estimates Σ_g Cov_g(y)/M_g over
    the per-shot values y_k of every observable in the tuple."""

    def test_one_observable_matches_the_cost_variance(
        self, dummy_sampling_pipeline_env
    ):
        observable = SparsePauliOp.from_list([("ZI", 2.0), ("IZ", 0.5), ("XX", 1.5)])
        trace, lineage, node = _trace_measurement(
            dummy_sampling_pipeline_env, observable
        )
        raw: ChildResults = {
            bk: (
                {"00": 70, "10": 30}
                if "XX" in node.measurement_groups[dict(bk)[OBS_GROUP_AXIS]]
                else {"00": 50, "10": 30, "01": 20}
            )
            for bk in lineage.values()
        }

        (covariance,) = _counts_to_observable_covariance(
            raw, trace.final_batch, _map_rows(trace)
        ).values()
        (variance,) = _counts_to_cost_variance(
            raw, trace.final_batch, _map_rows(trace)
        ).values()

        assert covariance.shape == (1, 1)
        assert covariance[0, 0] == pytest.approx(variance)

    def test_observables_sharing_a_group_covary(self, dummy_sampling_pipeline_env):
        # z_q0 and 2·z_q0 + z_q1 from one group of 100 shots.
        observables = (
            SparsePauliOp("IZ"),
            SparsePauliOp.from_list([("IZ", 2.0), ("ZI", 1.0)]),
        )
        trace, lineage, _ = _trace_measurement(
            dummy_sampling_pipeline_env, observables, 2
        )
        raw: ChildResults = {
            bk: {"00": 50, "10": 30, "01": 20} for bk in lineage.values()
        }

        (covariance,) = _counts_to_observable_covariance(
            raw, trace.final_batch, _map_rows(trace)
        ).values()

        np.testing.assert_allclose(
            covariance, [[0.0084, 0.0144], [0.0144, 0.0304]], atol=1e-12
        )

    @staticmethod
    def _pair_over_two_groups():
        """``A = z_q0 + 0.5 XX`` and ``B = 2 z_q1`` over groups (ZI, IZ) and (XX)."""
        spec_key = (("spec", "pair"),)
        observables = (
            SparsePauliOp.from_list([("IZ", 1.0), ("XX", 0.5)]),
            SparsePauliOp.from_list([("ZI", 2.0)]),
        )
        batch = {
            spec_key: meta_from_circuit(
                QuantumCircuit(2), observable=observables
            ).set_measurement_groups((("ZI", "IZ"), ("XX",)))
        }
        return spec_key, batch

    def test_sums_the_groups_and_skips_an_observable_absent_from_one(self):
        spec_key, batch = self._pair_over_two_groups()
        raw: ChildResults = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): {"00": 50, "10": 30, "01": 20},
            (*spec_key, (OBS_GROUP_AXIS, 1)): {"00": 70, "10": 30},
        }

        (covariance,) = _counts_to_observable_covariance(
            raw, batch, _map_rows_to_spec_keys(raw)
        ).values()

        # (ZI, IZ): y_A = z_q0, y_B = 2 z_q1; (XX): y_A = 0.5 xx, B absent.
        np.testing.assert_allclose(
            covariance,
            [[0.0084 + 0.0021, -0.0048], [-0.0048, 0.0256]],
            atol=1e-12,
        )

    def test_term_factors_scale_each_group_before_its_covariance(self):
        spec_key, batch = self._pair_over_two_groups()
        raw: ChildResults = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): {"00": 50, "10": 30, "01": 20},
            (*spec_key, (OBS_GROUP_AXIS, 1)): {"00": 70, "10": 30},
        }

        (covariance,) = _counts_to_observable_covariance(
            raw,
            batch,
            _map_rows_to_spec_keys(raw),
            {(*spec_key, (OBS_GROUP_AXIS, 0)): np.array([0.5, 0.5])},
        ).values()

        # Halving group (ZI, IZ) quarters its contribution; (XX) is unchanged.
        np.testing.assert_allclose(
            covariance,
            [[0.0084 / 4 + 0.0021, -0.0048 / 4], [-0.0048 / 4, 0.0256 / 4]],
            atol=1e-12,
        )

    def test_a_group_without_shots_leaves_a_nan_matrix(self):
        spec_key, batch = self._pair_over_two_groups()
        raw: ChildResults = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): {"00": 50, "10": 30, "01": 20},
            (*spec_key, (OBS_GROUP_AXIS, 1)): {},
        }

        (covariance,) = _counts_to_observable_covariance(
            raw, batch, _map_rows_to_spec_keys(raw)
        ).values()

        assert covariance.shape == (2, 2)
        assert np.isnan(covariance).all()

    def test_a_mixed_batch_gives_a_scalar_and_a_matrix(self):
        pair_key, batch = self._pair_over_two_groups()
        single_key = (("spec", "single"),)
        batch[single_key] = meta_from_circuit(
            QuantumCircuit(1), observable=SparsePauliOp("Z")
        ).set_measurement_groups((("Z",),))
        raw: ChildResults = {
            (*pair_key, (OBS_GROUP_AXIS, 0)): {"00": 50, "10": 30, "01": 20},
            (*pair_key, (OBS_GROUP_AXIS, 1)): {"00": 70, "10": 30},
            (*single_key, (OBS_GROUP_AXIS, 0)): {"0": 75, "1": 25},
        }

        variances = _counts_to_cost_variance(raw, batch, _map_rows_to_spec_keys(raw))

        assert variances[single_key] == pytest.approx(0.0075)
        assert variances[pair_key].shape == (2, 2)


def _build_draw_key(body, group):
    """The branch key of one body's group under one shared draw."""
    return (("spec", 0), ("twirl", body), (OBS_GROUP_AXIS, group))


#: Two bodies under one draw. Body 0 reads 2 three times and -2 once in group 0
#: and 4 twice in group 1; body 1 reads ±1 twice each and -2 twice.
_SHARED_DRAW_READS = {
    _build_draw_key(0, 0): (np.array([2.0, -2.0]), np.array([3.0, 1.0])),
    _build_draw_key(0, 1): (np.array([4.0]), np.array([2.0])),
    _build_draw_key(1, 0): (np.array([1.0, -1.0]), np.array([2.0, 2.0])),
    _build_draw_key(1, 1): (np.array([-2.0]), np.array([2.0])),
}


class TestCountsToWRSCostVariance:
    @pytest.fixture
    def wrs_trace(self, dummy_sampling_pipeline_env):
        return _trace_weighted_random(
            dummy_sampling_pipeline_env,
            SparsePauliOp.from_list([("Z", 2.0), ("X", 1.0)]),
        )

    @pytest.fixture
    def zz_trace_weighted_random(self, dummy_sampling_pipeline_env):
        """One commuting group whose per-shot value is ``z_q0 + z_q1``."""
        return _trace_weighted_random(
            dummy_sampling_pipeline_env,
            SparsePauliOp.from_list([("ZI", 1.0), ("IZ", 1.0)]),
        )

    def test_single_shot_keys_are_each_undefined(self, dummy_sampling_pipeline_env):
        trace, _, plan = _trace_weighted_random(
            dummy_sampling_pipeline_env,
            SparsePauliOp.from_list([("Z", 2.0), ("X", 1.0)]),
            parametric=True,
        )
        raw = {
            bk: counts
            for bk, counts in _list_rows_per_param_set(
                trace, [{"0": 1}, {"1": 1}]
            ).items()
            if dict(bk)[OBS_GROUP_AXIS] == 0
        }
        weights, empty_draws = _read_plan_rows(plan, raw)

        result = _counts_to_wrs_cost_variance(
            _read_wrs_values(raw, trace.final_batch, _map_rows(trace, 2), weights),
            empty_draws,
            {bk: dict(bk)[PARAM_SET_AXIS] for bk in raw},
        )

        assert len(result) == 2
        assert all(np.isnan(v) for v in result.values())

    @pytest.mark.parametrize(
        ("term_weights", "counts", "expected"),
        [
            ([1.0, 1.0], {"00": 1, "11": 1}, 4.0),
            (
                [1.0, 1.0],
                {"00": 4, "01": 3, "10": 2, "11": 1},
                np.repeat([2.0, 0.0, 0.0, -2.0], [4, 3, 2, 1]).var(ddof=1) / 10,
            ),
            ([1.0, 3.0], {"00": 1, "11": 1}, 16.0),
            # "10" flips only qubit 0, whose Z term carries weight 3.
            ([1.0, 3.0], {"00": 1, "10": 1}, np.var([4.0, -2.0], ddof=1) / 2),
        ],
        ids=[
            "covariance-within-group",
            "several-bins",
            "per-term-weights",
            "qubit-zero-leftmost",
        ],
    )
    def test_matches_sample_variance_of_the_weighted_shots(
        self, zz_trace_weighted_random, term_weights, counts, expected
    ):
        # Per-shot values are w_0·z_q0 + w_1·z_q1; counting the two Z terms
        # independently would halve the covariance case's variance.
        trace, lineage, plan = zz_trace_weighted_random
        branch_key = next(iter(lineage.values()))
        raw = {branch_key: counts}
        _, empty_draws = _read_plan_rows(plan, raw)

        result = _counts_to_wrs_cost_variance(
            _read_wrs_values(
                raw,
                trace.final_batch,
                _map_rows(trace),
                {branch_key: np.array(term_weights)},
            ),
            empty_draws,
            dict.fromkeys(raw, "draw"),
        )

        assert next(iter(result.values())) == pytest.approx(expected)

    def test_empty_draws_count_as_zero_samples(self, zz_trace_weighted_random):
        trace, lineage, plan = zz_trace_weighted_random
        branch_key = next(iter(lineage.values()))

        raw = {branch_key: {"00": 1, "11": 1}}
        weights, _ = _read_plan_rows(plan, raw)

        result = _counts_to_wrs_cost_variance(
            _read_wrs_values(raw, trace.final_batch, _map_rows(trace), weights),
            dict.fromkeys(raw, 2),
            dict.fromkeys(raw, "draw"),
        )

        expected = np.var([2.0, -2.0, 0.0, 0.0], ddof=1) / 4
        assert next(iter(result.values())) == pytest.approx(expected)

    def test_a_group_without_shots_invalidates_its_cost(self, wrs_trace):
        trace, lineage, plan = wrs_trace
        raw: ChildResults = {
            bk: {} if dict(bk)[OBS_GROUP_AXIS] == 0 else {"0": 3, "1": 2}
            for bk in sorted(lineage.values(), key=lambda bk: dict(bk)[OBS_GROUP_AXIS])
        }
        weights, empty_draws = _read_plan_rows(plan, raw)

        result = _counts_to_wrs_cost_variance(
            _read_wrs_values(raw, trace.final_batch, _map_rows(trace), weights),
            empty_draws,
            dict.fromkeys(raw, "draw"),
        )

        assert len(result) == 1
        assert np.isnan(next(iter(result.values())))

    @pytest.mark.parametrize(
        ("empty_draws", "covariance"),
        [
            # Group means 1, 4 and 0, -2 over 4 and 2 of N = 6 samples.
            (0, (4 * (1 - 2) * (0 + 2 / 3) + 2 * (4 - 2) * (-2 + 2 / 3)) / 30),
            # Two empty draws add a group of value zero, so N = 8.
            (
                2,
                (
                    4 * (1 - 1.5) * (0 + 0.5)
                    + 2 * (4 - 1.5) * (-2 + 0.5)
                    + 2 * (0 - 1.5) * (0 + 0.5)
                )
                / 56,
            ),
        ],
        ids=["no-empty-draws", "empty-draws"],
    )
    def test_bodies_of_one_draw_covary_by_their_group_means(
        self, empty_draws, covariance
    ):
        samples = [
            np.repeat([2.0, -2.0, 4.0, 0.0], [3, 1, 2, empty_draws]),
            np.repeat([1.0, -1.0, -2.0, 0.0], [2, 2, 2, empty_draws]),
        ]
        variances = [np.var(body, ddof=1) / len(body) for body in samples]

        (block,) = _counts_to_wrs_cost_variance(
            _SHARED_DRAW_READS,
            dict.fromkeys(_SHARED_DRAW_READS, empty_draws),
            dict.fromkeys(_SHARED_DRAW_READS, "draw"),
        ).values()

        np.testing.assert_allclose(
            block, [[variances[0], covariance], [covariance, variances[1]]]
        )

    def test_a_cost_value_without_shots_leaves_its_row_and_column_undefined(self):
        reads = {**_SHARED_DRAW_READS, _build_draw_key(0, 1): None}

        (block,) = _counts_to_wrs_cost_variance(
            reads, dict.fromkeys(reads, 0), dict.fromkeys(reads, "draw")
        ).values()

        assert np.isnan(block[0]).all() and np.isnan(block[:, 0]).all()
        assert np.isfinite(block[1, 1])

    def test_a_single_sample_draw_is_undefined(self):
        reads = {
            _build_draw_key(body, 0): (np.array([1.0]), np.array([1.0]))
            for body in (0, 1)
        }

        (block,) = _counts_to_wrs_cost_variance(
            reads, dict.fromkeys(reads, 0), dict.fromkeys(reads, "draw")
        ).values()

        assert np.isnan(block).all()

    def test_bodies_of_separate_draws_are_independent(self):
        draws = {key: dict(key)["twirl"] for key in _SHARED_DRAW_READS}

        blocks = _counts_to_wrs_cost_variance(
            _SHARED_DRAW_READS, dict.fromkeys(_SHARED_DRAW_READS, 0), draws
        )

        assert sorted(map(len, blocks)) == [1, 1]


@pytest.mark.parametrize(
    "payload,found",
    [
        (0.5, "float"),
        ([0.5], "list"),
        ({0: 0.5}, "a dict not keyed by bitstrings"),
    ],
    ids=["scalar", "list", "expval-dict"],
)
@pytest.mark.parametrize(
    "consume",
    [
        lambda raw, trace, *_: _counts_to_expvals(
            raw, trace.final_batch, _map_rows(trace)
        ),
        lambda raw, trace, *_: _counts_to_cost_variance(
            raw, trace.final_batch, _map_rows(trace)
        ),
        lambda raw, trace, weights, empty_draws: _read_wrs_values(
            raw, trace.final_batch, _map_rows(trace), weights
        ),
    ],
    ids=["expvals", "cost-variance", "wrs-cost-variance"],
)
def test_counts_consumers_reject_non_histogram_results(
    dummy_sampling_pipeline_env, consume, payload, found
):
    trace, lineage, plan = _trace_weighted_random(
        dummy_sampling_pipeline_env, SparsePauliOp.from_list([("Z", 2.0), ("X", 1.0)])
    )
    raw: ChildResults = {bk: payload for bk in lineage.values()}
    weights, empty_draws = _read_plan_rows(plan, raw)
    first_key = next(iter(raw))
    message = (
        "Expected a bitstring→count histogram from the backend for branch "
        f"{first_key!r}, got {found}."
    )
    with pytest.raises(TypeError, match=exact_match(message)):
        consume(raw, trace, weights, empty_draws)


def _compute_expectations(histograms, labels, n_qubits):
    """Each label's expectation in each histogram, ``(n_labels, n_histograms)``."""
    members = [((), (), histogram) for histogram in histograms]
    return _build_basis(tuple(labels), n_qubits, 1, members).compute_expectations().T


class TestComputeExpectations:
    """Tests for the basis expectation values, whose labels and keys share one bit
    order."""

    @pytest.mark.parametrize(
        ("histogram", "label", "expected"),
        [
            ({"000": 70, "100": 30}, "ZII", 0.4),
            ({"000": 100}, "ZIZ", 1.0),
            ({"001": 100}, "ZIZ", -1.0),
            ({"0000": 1}, "IXYZ", 1.0),
        ],
        ids=["z-on-qubit-0", "product-even", "product-odd", "every-pauli"],
    )
    def test_single_label_expectation(self, histogram, label, expected):
        """Label position ``i`` reads key position ``i``; ``ZIZ`` acts on
        positions 0 and 2 so a reversal that swaps them is distinguishable."""
        result = _compute_expectations([histogram], [label], n_qubits=len(label))
        assert result[0, 0] == pytest.approx(expected)

    def test_narrowed_bitstrings_raise(self):
        """A backend that returns keys narrower than n_qubits (only measured
        clbits) would misalign positional decoding — must fail loudly."""
        histogram = {"01": 100}  # 2-bit keys for a 3-qubit circuit
        with pytest.raises(ValueError, match="full-width keys"):
            _compute_expectations([histogram], ["ZII"], n_qubits=3)

    @pytest.mark.parametrize("n_qubits", [3, 70])
    def test_ragged_bitstrings_raise(self, n_qubits):
        """One wrong-width key among correct ones must be caught, not regrouped.

        Widths that happen to sum to the right total would otherwise reshape
        into a matrix whose rows straddle two keys.
        """
        good = "1" + "0" * (n_qubits - 1)
        histogram = {good: 50, good[:-1]: 30, good + "0": 20}
        with pytest.raises(ValueError, match="full-width keys"):
            _compute_expectations([histogram], ["Z" * n_qubits], n_qubits=n_qubits)

    @pytest.mark.parametrize(
        ("malformed", "n_qubits"),
        [("0_1", 3), (" 1", 2), ("+1", 2), ("2" + "0" * 64, 65)],
    )
    def test_non_binary_bitstring_raises(self, malformed, n_qubits):
        """Both integer and packed paths accept only literal zero and one."""
        with pytest.raises(ValueError, match="non-binary"):
            _compute_expectations(
                [{malformed: 1}],
                ["Z" + "I" * (n_qubits - 1)],
                n_qubits=n_qubits,
            )

    def test_non_pauli_label_character_raises(self):
        """Only IXYZ have the ±1 spectrum the parity form assumes."""
        with pytest.raises(ValueError, match="outside IXYZ"):
            _compute_expectations([{"010": 5, "111": 5}], ["ZAZ"], n_qubits=3)

    @pytest.mark.parametrize("label", ["Z", "IIZ"])
    def test_pauli_label_width_must_match_register(self, label):
        """Every observable label must address exactly the declared register."""
        with pytest.raises(ValueError, match="2-character"):
            _compute_expectations([{"00": 1}], [label], n_qubits=2)

    def test_multiple_histograms(self):
        hist_1 = {"000": 100}
        hist_2 = {"101": 50}  # qubit 0 = 1, qubit 2 = 1
        hist_3 = {"001": 25, "100": 75}  # qubit 2 = 1 (25%); qubit 0 = 1 (75%)
        labels = ["ZII", "IIZ", "ZIZ"]  # <Z0>, <Z2>, <Z0 Z2>

        result = _compute_expectations([hist_1, hist_2, hist_3], labels, n_qubits=3)

        assert result.shape == (3, 3)
        # hist_1 "000": all eigenvalues +1
        np.testing.assert_allclose(result[:, 0], [1.0, 1.0, 1.0])
        # hist_2 "101": Z0→-1, Z2→-1, Z0Z2→+1
        np.testing.assert_allclose(result[:, 1], [-1.0, -1.0, 1.0])
        # hist_3:
        #   Z0: q0=0→+1(25%), q0=1→-1(75%) = -0.5
        #   Z2: q2=1→-1(25%), q2=0→+1(75%) = +0.5
        #   Z0Z2: (+1)(-1)(25%), (-1)(+1)(75%) = -1.0
        np.testing.assert_allclose(result[:, 2], [-0.5, 0.5, -1.0])

    @pytest.mark.parametrize(
        "n_qubits",
        [1, 10, 32, 64, 65, 100, 200, 500, 1000],
        ids=lambda n: f"{n}q",
    )
    def test_qubit_counts_no_overflow(self, n_qubits):
        """Works across qubit counts including the 64-bit boundary."""
        bitstrings = [
            "0" * n_qubits,
            "1" * n_qubits,
            "1" + "0" * (n_qubits - 1),
            "0" * (n_qubits - 1) + "1",
        ]
        histogram = {bs: 100 for bs in bitstrings}

        # Z on first qubit (big-endian position 0)
        label = "Z" + "I" * (n_qubits - 1)
        result = _compute_expectations([histogram], [label], n_qubits=n_qubits)

        assert result.shape == (1, 1)
        assert not np.isnan(result).any()
        assert not np.isinf(result).any()
        assert -1.0 <= result[0, 0] <= 1.0

    def test_boundary_64_vs_65(self):
        """Both integer (<=64) and char-array (>64) paths produce same results."""
        for nq in (64, 65):
            histogram = {"0" * nq: 100, "1" * nq: 100}
            label = "Z" + "I" * (nq - 1)
            result = _compute_expectations([histogram], [label], n_qubits=nq)
            # Half +1, half -1 → 0
            assert result[0, 0] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("n_qubits", "n_active"),
        [(4, 1), (32, 2), (64, 3), (65, 2), (100, 3), (150, 2), (500, 3), (1000, 2)],
        ids=lambda x: f"{x[0]}q_{x[1]}w" if isinstance(x, tuple) else str(x),
    )
    def test_product_observables_large_qubit_counts(self, n_qubits, n_active):
        """Product observables (ZZ, ZZZ) work at large qubit counts."""
        histogram = {"0" * n_qubits: 100}
        label_chars = ["I"] * n_qubits
        for i in range(n_active):
            label_chars[i * (n_qubits // n_active)] = "Z"
        label = "".join(label_chars)

        result = _compute_expectations([histogram], [label], n_qubits=n_qubits)
        # All-zero bitstring → all Z eigenvalues +1 → product = +1
        assert result[0, 0] == pytest.approx(1.0)

    def test_identity_label_does_not_stop_later_labels(self):
        result = _compute_expectations([{"10": 100}], ["II", "ZI"], n_qubits=2)

        np.testing.assert_allclose(result[:, 0], [1.0, -1.0])

    def test_identity_expectation_is_exact(self):
        """Integer counts are contracted before division, so identity stays exact."""
        result = _compute_expectations(
            [{"00": 1, "01": 2, "10": 3}], ["II"], n_qubits=2
        )

        assert result[0, 0] == 1.0

    def test_empty_histogram_stays_zero(self):
        """An empty histogram is a finite zero row rather than ``nan``."""
        histograms = [{format(i, "065b"): 1} for i in range(1001)] + [{}]
        result = _compute_expectations(histograms, ["I" * 65], n_qubits=65)

        assert result.shape == (1, 1002)
        assert np.all(result[0, :-1] == 1.0)
        assert np.isfinite(result[0, -1])
        assert result[0, -1] == 0.0

    @pytest.mark.parametrize("n_qubits", [64, 65])
    def test_dense_label_is_a_parity_not_a_lookup_table(self, n_qubits):
        """A label active on every qubit must stay cheap and give ±1 by parity.

        Eigenvalues of X, Y and Z are ±1, so the observable's value is the
        parity of the measured ones — enumerating 2**n_active eigenvalues would
        exhaust memory here.
        """
        label = "Z" * (n_qubits - 1) + "X"
        odd_parity = "1" + "0" * (n_qubits - 1)
        even_parity = "11" + "0" * (n_qubits - 2)

        result = _compute_expectations(
            [{odd_parity: 40, even_parity: 60}], [label], n_qubits=n_qubits
        )
        assert result[0, 0] == pytest.approx((60 - 40) / 100)


class TestCountsToProbs:
    """Tests for _counts_to_probs."""

    def test_keeps_bitstrings_and_normalises(self):
        raw = {("obs",): {"100": 30, "010": 70}}
        result = _counts_to_probs(raw, shots=100)
        assert result[("obs",)] == {"100": 0.3, "010": 0.7}

    def test_non_dict_values_pass_through(self):
        raw = {("a",): 0.42, ("b",): {"110": 5, "001": 5}}
        result = _counts_to_probs(raw, shots=10)
        assert result[("a",)] == 0.42
        assert result[("b",)] == {"110": 0.5, "001": 0.5}

    def test_normalises_any_mapping(self):
        raw = {("obs",): MappingProxyType({"100": 30, "010": 70})}
        result = _counts_to_probs(raw, shots=100)
        assert result[("obs",)] == {"100": 0.3, "010": 0.7}

    def test_empty_input(self):
        assert _counts_to_probs({}, shots=100) == {}

    def test_multiple_branch_keys(self):
        raw = {
            ("x",): {"100": 4, "001": 6},
            ("y",): {"110": 2, "001": 8},
        }
        result = _counts_to_probs(raw, shots=10)
        assert result[("x",)] == {"100": 0.4, "001": 0.6}
        assert result[("y",)] == {"110": 0.2, "001": 0.8}


class TestExpvalDictsToIndexed:
    """Tests for _expval_dicts_to_indexed."""

    @pytest.mark.parametrize(
        "expvals",
        [
            pytest.param({"XII": 0.5, "IZI": -0.3, "IIX": 0.2}, id="matching_order"),
            pytest.param({"IZI": -0.3, "IIX": 0.2, "XII": 0.5}, id="shuffled_order"),
        ],
    )
    def test_multi_op_indexed_in_ham_ops_order(self, expvals):
        result = _expval_dicts_to_indexed({("k",): expvals}, "XII;IZI;IIX")
        assert result[("k",)] == {0: 0.5, 1: -0.3, 2: 0.2}

    def test_single_op_returns_position_dict(self):
        raw = {("k",): {"ZII": 0.7}}
        result = _expval_dicts_to_indexed(raw, "ZII")
        assert result[("k",)] == {0: pytest.approx(0.7)}

    def test_empty_results_stay_empty(self):
        assert _expval_dicts_to_indexed({}, "XII;IZI") == {}

    def test_non_mapping_result_raises(self):
        with pytest.raises(
            TypeError,
            match=exact_match(
                "Expected a Pauli-term→expectation-value mapping from the backend "
                "for branch ('k',), got float."
            ),
        ):
            _expval_dicts_to_indexed({("k",): 1.5}, "XII;IZI")

    @pytest.mark.parametrize(
        ("result", "held"),
        [({"00": 40, "11": 60}, "['00', '11']"), ({0: 0.5, 1: -0.3}, "[0, 1]")],
        ids=["bitstring-keyed", "position-keyed"],
    )
    def test_dict_keyed_by_other_labels_is_reported_missing(self, result, held):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Backend results for ('k',) lack the requested observables "
                f"['XII', 'IZI']; they hold {held}."
            ),
        ):
            _expval_dicts_to_indexed({("k",): result}, "XII;IZI")

    def test_results_missing_a_requested_observable_raises(self):
        raw = {("a",): {"XII": 0.5, "IZI": 0.1}, ("b",): {"XII": 0.5, "ZZZ": 0.1}}

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Backend results for ('b',) lack the requested observables "
                "['IZI']; they hold ['XII', 'ZZZ']."
            ),
        ):
            _expval_dicts_to_indexed(raw, "XII;IZI")
