# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from types import MappingProxyType

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.pipeline._compilation import batch_lineage
from divi.pipeline._postprocessing import (
    _batched_expectation,
    _counts_to_cost_variance,
    _counts_to_expvals,
    _counts_to_observable_covariance,
    _counts_to_probs,
    _counts_to_wrs_cost_variance,
    _expval_dicts_to_indexed,
    _project_counts_batch,
    _project_histogram,
)
from divi.pipeline._result_keys_operations import OBS_GROUP_AXIS
from divi.pipeline.abc import ChildResults
from tests._helpers import exact_match
from tests.pipeline._helpers import (
    build_measurement_pipeline,
    get_first_node,
    meta_from_circuit,
)


def _trace_measurement(
    env, observable, n_qubits=None, grouping_strategy="wires", **stage_kw
):
    """Forward pass of one counts-measured observable, with its lineage and node.

    ``env`` must sample: a backend that computes expectation values itself takes
    the analytic path under every grouping, which carries no counts.
    """
    if n_qubits is None:
        n_qubits = observable.num_qubits
    pipeline = build_measurement_pipeline(
        meta_from_circuit(QuantumCircuit(n_qubits), observable=observable),
        grouping_strategy=grouping_strategy,
        **stage_kw,
    )
    trace = pipeline.run_forward_pass("x", env)
    return (
        trace,
        batch_lineage(trace.final_batch),
        get_first_node(trace),
    )


def _trace_weighted_random(env, observable):
    """``_trace_measurement`` under weighted-random sampling, with the plans' group
    term weights and empty-draw counts."""
    trace, lineage, _ = _trace_measurement(
        env, observable, shot_distribution="weighted_random"
    )
    plans = trace.stage_tokens[1].group_shot_plans_by_spec
    weights = {key: plan.term_weights_by_group for key, plan in plans.items()}
    empty_draws = {key: plan.empty_draws for key, plan in plans.items()}
    return trace, lineage, weights, empty_draws


def _repeat_per_param_set(lineage, counts_by_param_set) -> ChildResults:
    """Raw results with every branch repeated once per parameter set."""
    return {
        (*bk, ("param_set", idx)): counts
        for idx, counts in enumerate(counts_by_param_set)
        for bk in lineage.values()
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

        result = _counts_to_expvals(raw, trace.final_batch)

        assert result
        for value in result.values():
            assert value == {0: pytest.approx(expected)}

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

        result = _counts_to_expvals(raw, trace.final_batch)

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
        """Forward pass for a single-qubit ``<Z0>`` cost (one measurement group)."""
        trace, lineage, _ = _trace_measurement(
            dummy_sampling_pipeline_env, SparsePauliOp("Z")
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

        variances = list(_counts_to_cost_variance(raw, trace.final_batch).values())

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
        assert list(_counts_to_cost_variance(raw, trace.final_batch).values()) == [
            pytest.approx(expected)
        ]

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
        factors = {spec_key: {0: np.array([0.8, 0.6]), 1: 0.6}}
        # <Z_q0>=0.5 and <ZZ>=0 in the pair, <Z_q0>=-0.5 alone.
        raw: ChildResults = {
            (*spec_key, (OBS_GROUP_AXIS, 0)): {"00": 15, "10": 5, "01": 15, "11": 5},
            (*spec_key, (OBS_GROUP_AXIS, 1)): {"00": 5, "10": 15},
        }

        (variance,) = _counts_to_cost_variance(raw, batch, factors).values()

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
        trace, lineage, _ = _trace_measurement(
            dummy_sampling_pipeline_env, observables, 1
        )
        counts = {"0": 75, "1": 25}
        raw = _repeat_per_param_set(lineage, [counts, counts])

        result = _counts_to_cost_variance(raw, trace.final_batch)

        assert len(result) == 2
        for covariance in result.values():
            np.testing.assert_allclose(
                covariance, 0.0075 * np.array([[1.0, 2.0], [2.0, 4.0]])
            )

    def test_zero_shot_key_leaves_other_keys_intact(self, single_z_trace):
        trace, lineage = single_z_trace
        raw = _repeat_per_param_set(lineage, [{}, {"0": 75, "1": 25}])
        (base_key,) = {
            tuple(ax for ax in bk if ax[0] != "obs_group") for bk in lineage.values()
        }

        result = _counts_to_cost_variance(raw, trace.final_batch)

        assert set(result) == {
            (*base_key, ("param_set", 0)),
            (*base_key, ("param_set", 1)),
        }
        assert np.isnan(result[(*base_key, ("param_set", 0))])
        assert result[(*base_key, ("param_set", 1))] == pytest.approx(0.0075)

    def test_zero_shots_returns_nan(self, single_z_trace):
        trace, lineage_by_label = single_z_trace
        raw: ChildResults = {bk: {} for bk in lineage_by_label.values()}
        result = _counts_to_cost_variance(raw, trace.final_batch)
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
            iter(_counts_to_cost_variance(raw_low, trace.final_batch).values())
        )
        var_high = next(
            iter(_counts_to_cost_variance(raw_high, trace.final_batch).values())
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
            raw, trace.final_batch
        ).values()
        (variance,) = _counts_to_cost_variance(raw, trace.final_batch).values()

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
            raw, trace.final_batch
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

        (covariance,) = _counts_to_observable_covariance(raw, batch).values()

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
            raw, batch, {spec_key: {0: np.array([0.5, 0.5])}}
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

        (covariance,) = _counts_to_observable_covariance(raw, batch).values()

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

        variances = _counts_to_cost_variance(raw, batch)

        assert variances[single_key] == pytest.approx(0.0075)
        assert variances[pair_key].shape == (2, 2)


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

    def test_single_shot_keys_are_each_undefined(self, wrs_trace):
        trace, lineage, weights, empty_draws = wrs_trace
        raw = _repeat_per_param_set(
            dict(list(lineage.items())[:1]), [{"0": 1}, {"1": 1}]
        )

        result = _counts_to_wrs_cost_variance(
            raw, trace.final_batch, weights, empty_draws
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
        trace, lineage, weights, empty_draws = zz_trace_weighted_random
        branch_key = next(iter(lineage.values()))
        given_weights = {key: {0: np.array(term_weights)} for key in weights}

        result = _counts_to_wrs_cost_variance(
            {branch_key: counts}, trace.final_batch, given_weights, empty_draws
        )

        assert next(iter(result.values())) == pytest.approx(expected)

    def test_empty_draws_count_as_zero_samples(self, zz_trace_weighted_random):
        trace, lineage, weights, _ = zz_trace_weighted_random
        branch_key = next(iter(lineage.values()))

        result = _counts_to_wrs_cost_variance(
            {branch_key: {"00": 1, "11": 1}},
            trace.final_batch,
            weights,
            dict.fromkeys(weights, 2),
        )

        expected = np.var([2.0, -2.0, 0.0, 0.0], ddof=1) / 4
        assert next(iter(result.values())) == pytest.approx(expected)

    def test_a_group_without_shots_invalidates_its_cost(self, wrs_trace):
        trace, lineage, weights, empty_draws = wrs_trace
        raw: ChildResults = {
            bk: {} if dict(bk)[OBS_GROUP_AXIS] == 0 else {"0": 3, "1": 2}
            for bk in sorted(lineage.values(), key=lambda bk: dict(bk)[OBS_GROUP_AXIS])
        }

        result = _counts_to_wrs_cost_variance(
            raw, trace.final_batch, weights, empty_draws
        )

        assert len(result) == 1
        assert np.isnan(next(iter(result.values())))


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
        lambda raw, trace, *_: _counts_to_expvals(raw, trace.final_batch),
        lambda raw, trace, *_: _counts_to_cost_variance(raw, trace.final_batch),
        lambda raw, trace, weights, empty_draws: _counts_to_wrs_cost_variance(
            raw, trace.final_batch, weights, empty_draws
        ),
    ],
    ids=["expvals", "cost-variance", "wrs-cost-variance"],
)
def test_counts_consumers_reject_non_histogram_results(
    dummy_sampling_pipeline_env, consume, payload, found
):
    trace, lineage, weights, empty_draws = _trace_weighted_random(
        dummy_sampling_pipeline_env, SparsePauliOp.from_list([("Z", 2.0), ("X", 1.0)])
    )
    raw: ChildResults = {bk: payload for bk in lineage.values()}
    first_key = next(iter(raw))
    message = (
        "Expected a bitstring→count histogram from the backend for branch "
        f"{first_key!r}, got {found}."
    )
    with pytest.raises(TypeError, match=exact_match(message)):
        consume(raw, trace, weights, empty_draws)


class TestBatchedExpectation:
    """Tests for _batched_expectation, whose labels and keys share one bit order."""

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
        result = _batched_expectation([histogram], [label], n_qubits=len(label))
        assert result[0, 0] == pytest.approx(expected)

    def test_narrowed_bitstrings_raise(self):
        """A backend that returns keys narrower than n_qubits (only measured
        clbits) would misalign positional decoding — must fail loudly."""
        histogram = {"01": 100}  # 2-bit keys for a 3-qubit circuit
        with pytest.raises(ValueError, match="full-width keys"):
            _batched_expectation([histogram], ["ZII"], n_qubits=3)

    @pytest.mark.parametrize("n_qubits", [3, 70])
    def test_ragged_bitstrings_raise(self, n_qubits):
        """One wrong-width key among correct ones must be caught, not regrouped.

        Widths that happen to sum to the right total would otherwise reshape
        into a matrix whose rows straddle two keys.
        """
        good = "1" + "0" * (n_qubits - 1)
        histogram = {good: 50, good[:-1]: 30, good + "0": 20}
        with pytest.raises(ValueError, match="full-width keys"):
            _batched_expectation([histogram], ["Z" * n_qubits], n_qubits=n_qubits)

    @pytest.mark.parametrize(
        ("malformed", "n_qubits"),
        [("0_1", 3), (" 1", 2), ("+1", 2), ("2" + "0" * 64, 65)],
    )
    def test_non_binary_bitstring_raises(self, malformed, n_qubits):
        """Both integer and packed paths accept only literal zero and one."""
        with pytest.raises(ValueError, match="non-binary"):
            _batched_expectation(
                [{malformed: 1}],
                ["Z" + "I" * (n_qubits - 1)],
                n_qubits=n_qubits,
            )

    def test_non_pauli_label_character_raises(self):
        """Only IXYZ have the ±1 spectrum the parity form assumes."""
        with pytest.raises(ValueError, match="outside IXYZ"):
            _batched_expectation([{"010": 5, "111": 5}], ["ZAZ"], n_qubits=3)

    @pytest.mark.parametrize("label", ["Z", "IIZ"])
    def test_pauli_label_width_must_match_register(self, label):
        """Every observable label must address exactly the declared register."""
        with pytest.raises(ValueError, match="2-character"):
            _batched_expectation([{"00": 1}], [label], n_qubits=2)

    def test_multiple_histograms(self):
        hist_1 = {"000": 100}
        hist_2 = {"101": 50}  # qubit 0 = 1, qubit 2 = 1
        hist_3 = {"001": 25, "100": 75}  # qubit 2 = 1 (25%); qubit 0 = 1 (75%)
        labels = ["ZII", "IIZ", "ZIZ"]  # <Z0>, <Z2>, <Z0 Z2>

        result = _batched_expectation([hist_1, hist_2, hist_3], labels, n_qubits=3)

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
        result = _batched_expectation([histogram], [label], n_qubits=n_qubits)

        assert result.shape == (1, 1)
        assert not np.isnan(result).any()
        assert not np.isinf(result).any()
        assert -1.0 <= result[0, 0] <= 1.0

    def test_boundary_64_vs_65(self):
        """Both integer (<=64) and char-array (>64) paths produce same results."""
        for nq in (64, 65):
            histogram = {"0" * nq: 100, "1" * nq: 100}
            label = "Z" + "I" * (nq - 1)
            result = _batched_expectation([histogram], [label], n_qubits=nq)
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

        result = _batched_expectation([histogram], [label], n_qubits=n_qubits)
        # All-zero bitstring → all Z eigenvalues +1 → product = +1
        assert result[0, 0] == pytest.approx(1.0)

    def test_identity_label_does_not_stop_later_labels(self):
        result = _batched_expectation([{"10": 100}], ["II", "ZI"], n_qubits=2)

        np.testing.assert_allclose(result[:, 0], [1.0, -1.0])

    def test_identity_expectation_is_exact(self):
        """Integer counts are contracted before division, so identity stays exact."""
        result = _batched_expectation([{"00": 1, "01": 2, "10": 3}], ["II"], n_qubits=2)

        assert result[0, 0] == 1.0

    def test_empty_histogram_stays_zero(self):
        """An empty histogram is a finite zero row rather than ``nan``."""
        histograms = [{format(i, "065b"): 1} for i in range(1001)] + [{}]
        result = _batched_expectation(histograms, ["I" * 65], n_qubits=65)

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

        result = _batched_expectation(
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

    def test_projects_probs_onto_wire_map_when_batch_provided(self):
        routed_key = (("circuit", 0),)
        plain_key = (("circuit", 1),)
        batch = {
            routed_key: meta_from_circuit(
                QuantumCircuit(4), measured_wires=(0, 1, 2, 3), wire_map=(2, 0)
            ),
            plain_key: meta_from_circuit(QuantumCircuit(3), measured_wires=(0, 1, 2)),
        }
        raw: ChildResults = {
            (*routed_key, ("meas", 0)): {"0010": 30, "0111": 20, "1000": 50},
            (*plain_key, ("meas", 0)): {"100": 40, "001": 60},
        }

        result = _counts_to_probs(raw, shots=100, batch=batch)

        assert result[(*routed_key, ("meas", 0))] == {
            "10": pytest.approx(0.5),
            "01": pytest.approx(0.5),
        }
        assert result[(*plain_key, ("meas", 0))] == {"100": 0.4, "001": 0.6}

    def test_batch_without_wire_map_does_not_match_results_to_nodes(self):
        """A result whose key names no batch node is still normalised when no
        node carries a ``wire_map``."""
        batch = {
            (("circuit", 0),): meta_from_circuit(
                QuantumCircuit(3), measured_wires=(0, 1, 2)
            )
        }
        raw: ChildResults = {("x",): {"100": 4, "001": 6}}

        result = _counts_to_probs(raw, shots=10, batch=batch)

        assert result == {("x",): {"100": 0.4, "001": 0.6}}


class TestProjectHistogramAndCountsBatch:
    """Tests for _project_histogram and _project_counts_batch."""

    def test_empty_histogram_returns_empty_dict(self):
        assert _project_histogram({}, (2, 0)) == {}

    def test_identity_wire_map_returns_copy(self):
        src = MappingProxyType({"01": 0.3, "10": 0.7})
        projected = _project_histogram(src, (0, 1))
        assert projected == {"01": 0.3, "10": 0.7}
        assert isinstance(projected, dict)

    def test_permutes_wires_and_sums_ancillas_for_probs(self):
        # 4-qubit bitstrings (q0 q1 q2 q3) projected onto wire_map=(2, 0) -> (q2, q0):
        # "0010" -> "10" (0.3), "0110" -> "10" (0.2), "1001" -> "01" (0.5).
        hist = {"0010": 0.3, "0110": 0.2, "1001": 0.5}
        projected = _project_histogram(hist, (2, 0), as_int=False)
        assert projected == {"10": pytest.approx(0.5), "01": pytest.approx(0.5)}
        assert all(isinstance(v, float) for v in projected.values())

    def test_permutes_wires_and_sums_ancillas_for_int_counts(self):
        hist = {"0010": 30, "0110": 20, "1001": 50}
        projected = _project_histogram(hist, (2, 0), as_int=True)
        assert projected == {"10": 50, "01": 50}
        assert all(type(v) is int for v in projected.values())

    @pytest.mark.parametrize(
        "bad_hist",
        [
            {"01": 10},
            {"0010": 10, "010": 5},
            {"0210": 10},
        ],
        ids=["narrow", "ragged", "non-binary"],
    )
    def test_rejects_malformed_bitstrings(self, bad_hist):
        with pytest.raises(ValueError):
            _project_histogram(bad_hist, (2, 0), as_int=True)

    def test_project_counts_batch_projects_wired_and_preserves_plain(self):
        routed_key = (("circuit", 0),)
        plain_key = (("circuit", 1),)
        batch = {
            routed_key: meta_from_circuit(
                QuantumCircuit(4), measured_wires=(0, 1, 2, 3), wire_map=(2, 0)
            ),
            plain_key: meta_from_circuit(QuantumCircuit(3), measured_wires=(0, 1, 2)),
        }
        raw: ChildResults = {
            (*routed_key, ("meas", 0)): {"0010": 30, "0110": 20, "1001": 50},
            (*plain_key, ("meas", 0)): {"100": 40, "001": 60},
        }

        result = _project_counts_batch(raw, batch)

        assert result[(*routed_key, ("meas", 0))] == {"10": 50, "01": 50}
        assert all(type(v) is int for v in result[(*routed_key, ("meas", 0))].values())
        assert result[(*plain_key, ("meas", 0))] == {"100": 40, "001": 60}

    def test_project_counts_batch_without_wire_map_returns_histograms_unchanged(
        self,
    ):
        """With no ``wire_map`` in the batch, each histogram comes back as the
        backend returned it, without being matched to a batch node."""
        batch = {
            (("circuit", 0),): meta_from_circuit(
                QuantumCircuit(3), measured_wires=(0, 1, 2)
            )
        }
        counts = {"100": 4, "001": 6}

        result = _project_counts_batch({("x",): counts}, batch)

        assert result[("x",)] is counts

    def test_project_counts_batch_rejects_non_histogram(self):
        spec_key = (("circuit", 0),)
        batch = {spec_key: meta_from_circuit(QuantumCircuit(2), measured_wires=(0, 1))}
        with pytest.raises(TypeError, match="Expected a bitstring→count histogram"):
            _project_counts_batch({(*spec_key, ("meas", 0)): 0.5}, batch)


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
