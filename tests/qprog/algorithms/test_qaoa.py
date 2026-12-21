# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0


import re
import warnings

import networkx as nx
import numpy as np
import pytest
from qiskit.circuit import ParameterExpression
from qiskit.quantum_info import SparsePauliOp

from divi.circuits.zne import ZNE, LinearExtrapolator
from divi.hamiltonians import compute_cost_scale
from divi.hamiltonians._term_ops import _split_identity_terms
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    QDrift,
)
from divi.pipeline import ContractViolation
from divi.pipeline.stages import TrotterSpecStage, _trotter_spec_stage
from divi.qprog.algorithms import QAOA
from divi.qprog.algorithms import _qaoa as _qaoa_module
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.initial_states import SuperpositionState, ZerosState
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    LinearConstraint,
    MaxCliqueProblem,
    MaxCutProblem,
    MinVertexCoverProblem,
    QAOAProblem,
)
from divi.reporting._events import AdvanceEvent, FinishEvent, TerminalStatus
from tests._helpers import bind_test_run_scope, exact_match
from tests.qprog._helpers import _evaluate_losses, build_unknown_frequencies_message
from tests.qprog._program_contracts import (
    ObservableMeasuringContractsBase,
    edit_checkpointed_subclass_state,
    verify_correct_circuit_count,
    verify_load_state_rejects_missing_state_key,
)
from tests.qprog.algorithms._helpers import (
    TWO_LAYER_REPORT,
    make_characterization,
    seed_best_probs,
)
from tests.qprog.problems._helpers import QUBO_MATRIX, make_bull_graph

_UNKNOWN_COST_FREQUENCY = exact_match(build_unknown_frequencies_message([0]))


class TestGeneralQAOA:
    def test_qaoa_optimization_runs_cost_pipeline(
        self, mocker, gradient_free_optimizer, default_test_simulator
    ):
        """The cost pipeline is invoked during the optimization loop.

        Note: this is an implementation-coupling test that spies on an internal
        pipeline. The behavioral outcomes (losses, circuit counts) are verified
        by dedicated end-to-end tests.
        """
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            n_layers=1,
            optimizer=gradient_free_optimizer,
            max_iterations=1,
            backend=default_test_simulator,
        )

        # Spy on the program's one entry point; isolate the optimization phase.
        spy = mocker.spy(qaoa_problem, "evaluate")
        mocker.patch.object(qaoa_problem, "sample_solution")

        qaoa_problem.run()

        # The cost protocol is evaluated at least once per iteration.
        assert spy.call_count >= 1
        assert any(call.args[1].name == "cost" for call in spy.call_args_list)

    def test_qaoa_cost_seed_is_the_cost_hamiltonian(
        self, mocker, default_test_simulator
    ):
        """QAOA prepares its state by trotterizing the cost Hamiltonian."""
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=default_test_simulator,
        )

        assert qaoa_problem._initial_spec().hamiltonian == qaoa_problem.cost_hamiltonian

    @pytest.mark.parametrize(
        "initial_state, expected",
        [(ZerosState(), 1.25), (SuperpositionState(), 0.75)],
        ids=["energy-of-all-zeros", "mean-energy"],
    )
    @pytest.mark.parametrize("scale", [1.0, 1e-9], ids=["unit-scale", "tiny-scale"])
    def test_loss_at_known_params_includes_the_qubo_constant(
        self, default_test_simulator, default_optimizer, initial_state, expected, scale
    ):
        qubo = {
            (0,): -scale,
            (1,): -scale,
            (0, 1): 2.0 * scale,
            (): 1.25 * scale,
        }
        qaoa = QAOA(
            BinaryOptimizationProblem(qubo),
            initial_state=initial_state,
            optimizer=default_optimizer,
            backend=default_test_simulator,
        )

        (loss,) = qaoa.evaluate(np.zeros((1, 2)), qaoa.cost_preprocessor()).values()

        assert loss[0] == pytest.approx(expected * scale, rel=1e-9, abs=0)

    def test_qaoa_final_computation_runs_sample_preprocessor(
        self, mocker, optimizer, default_test_simulator
    ):
        """Final computation evaluates the sample protocol exactly once.

        Note: implementation-coupling test; the behavioral outcomes (solution
        extraction) are verified by dedicated end-to-end tests.
        """
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            n_layers=1,
            optimizer=optimizer,
            max_iterations=1,
            backend=default_test_simulator,
        )
        # Set preconditions
        qaoa_problem._final_params = np.array([[0.1, 0.2]])
        qaoa_problem._best_params = np.array([[0.1, 0.2]])

        spy = mocker.spy(qaoa_problem, "evaluate")

        qaoa_problem.sample_solution()

        assert spy.call_count == 1
        assert spy.call_args.args[1].name == "sample"

    def test_graph_correct_circuits_count_and_energies(
        self, gradient_free_optimizer, dummy_simulator
    ):
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            n_layers=1,
            optimizer=gradient_free_optimizer,
            max_iterations=1,
            backend=dummy_simulator,
        )

        qaoa_problem.run()

        verify_correct_circuit_count(qaoa_problem)

    def test_parameter_space_follows_the_hamiltonian_frequency_content(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=2,
            optimizer=default_optimizer,
            max_iterations=1,
            backend=dummy_simulator,
        )

        assert qaoa.parameter_space.frequencies == ((1.0, 5), (2.0, 5)) * 2

    def test_incommensurate_cost_refuses_only_the_shift_rule(
        self, gradient_free_optimizer, dummy_simulator
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(2)),
            optimizer=gradient_free_optimizer,
            backend=dummy_simulator,
        )
        qaoa.cost_hamiltonian = SparsePauliOp(["ZI", "IZ"], coeffs=[0.5, np.sqrt(2)])

        assert qaoa.parameter_space.frequencies[0] is None
        with pytest.raises(ContractViolation, match=_UNKNOWN_COST_FREQUENCY):
            qaoa._grad_shift_rule

    def test_parameter_space_follows_the_layer_count(
        self, gradient_free_optimizer, dummy_simulator
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(3)),
            optimizer=gradient_free_optimizer,
            backend=dummy_simulator,
        )
        assert len(qaoa.parameter_space.frequencies) == 2

        qaoa.n_layers = 3

        assert qaoa.parameter_space.frequencies == ((1.0, 2), (2.0, 3)) * 3

    @pytest.mark.parametrize(
        "hamiltonian, expected",
        [
            (SparsePauliOp(["ZI", "II"], coeffs=[1.0, 0.3]), (2.0, 1)),
            (SparsePauliOp("II"), (1.0, 1)),
            (SparsePauliOp("ZI", 5e-13), (1.0, 1)),
            (SparsePauliOp(["ZI", "IZ"], coeffs=[0.25, 0.5]), (0.5, 3)),
            (
                SparsePauliOp(["ZI", "IZ", "ZZ"], coeffs=[0.37, 0.42, 0.58]),
                (0.02, 137),
            ),
        ],
        ids=[
            "identity-ignored",
            "identity-only",
            "below-threshold",
            "commensurate-weights",
            "large-shift-rule",
        ],
    )
    def test_cost_frequencies_follow_the_hamiltonian(
        self, gradient_free_optimizer, dummy_simulator, hamiltonian, expected
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(2)),
            optimizer=gradient_free_optimizer,
            backend=dummy_simulator,
        )
        qaoa.cost_hamiltonian = hamiltonian

        assert qaoa.parameter_space.frequencies[0] == pytest.approx(expected)

    def test_qdrift_has_no_parameter_shift_rule(
        self, gradient_free_optimizer, dummy_simulator
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(3)),
            trotterization_strategy=QDrift(sampling_budget=2, seed=42),
            optimizer=gradient_free_optimizer,
            backend=dummy_simulator,
        )

        assert qaoa.parameter_space.frequencies[0] is None
        with pytest.raises(ContractViolation, match=_UNKNOWN_COST_FREQUENCY):
            qaoa._grad_shift_rule

    @pytest.mark.parametrize("attribute", ["cost_hamiltonian", "mixer_hamiltonian"])
    def test_assigning_a_non_hermitian_hamiltonian_raises(
        self, gradient_free_optimizer, dummy_simulator, attribute
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(2)),
            optimizer=gradient_free_optimizer,
            backend=dummy_simulator,
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                "SparsePauliOp observables must be Hermitian; Pauli coefficients "
                "must be real."
            ),
        ):
            setattr(qaoa, attribute, SparsePauliOp.from_list([("XI", 1.0j)]))

    def test_a_gradient_free_run_never_builds_a_shift_rule(
        self, gradient_free_optimizer, dummy_simulator
    ):
        """The refusal above must not break QAOA's supported optimizers."""
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=1,
            optimizer=gradient_free_optimizer,
            max_iterations=1,
            backend=dummy_simulator,
        )

        qaoa.run()

        assert qaoa.current_iteration == 1


_SMALL_QUBO = np.array([[-1e-3, 2e-3, 1e-3], [0.0, -2e-3, 1.5e-3], [0.0, 0.0, -1e-3]])
_LARGE_QUBO = np.array([[-1.0, np.sqrt(2.0)], [0.0, -np.pi]]) * 1e3
_UNSCALED_HINT = (
    "pass cost_scale_fn=compute_cost_scale (from divi.hamiltonians) "
    "to scale it to order one"
)


def _build_constant_scale_fn(scale):
    """A ``cost_scale_fn`` that returns ``scale`` for any Hamiltonian."""
    return lambda hamiltonian: scale


def _build_small_qubo_qaoa(backend, optimizer, **kwargs):
    return _path_qaoa(
        backend, optimizer, problem=BinaryOptimizationProblem(_SMALL_QUBO), **kwargs
    )


def _extract_cost_gate_angles(qaoa):
    """The cost layer's rotation angles with every parameter bound to one."""
    circuit = qaoa._build_qaoa_qiskit_circuit(qaoa.cost_hamiltonian)
    bound = circuit.assign_parameters({p: 1.0 for p in circuit.parameters})
    return [
        float(instruction.operation.params[0])
        for instruction in bound.data
        if instruction.operation.name in ("rz", "rzz")
    ]


def _run_once(qaoa, **kwargs):
    qaoa.run(max_iterations=1, perform_final_computation=False, **kwargs)


def _run_once_without_out_of_reach_warning(qaoa, **kwargs):
    """Run one iteration with the out-of-reach warning turned into an error."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="QAOA's optimal cost angle")
        _run_once(qaoa, **kwargs)


class TestCostScale:
    """``cost_scale_fn`` divides the cost angle in the circuit; losses stay in the problem's units."""

    def test_the_scale_is_one_without_a_function(
        self, dummy_simulator, default_optimizer
    ):
        assert (
            _build_small_qubo_qaoa(dummy_simulator, default_optimizer).cost_scale == 1.0
        )

    def test_the_cost_layer_applies_gamma_over_the_cost_scale(
        self, dummy_simulator, default_optimizer
    ):
        unscaled = _build_small_qubo_qaoa(dummy_simulator, default_optimizer)
        scaled = _build_small_qubo_qaoa(
            dummy_simulator,
            default_optimizer,
            cost_scale_fn=_build_constant_scale_fn(4.0),
        )

        np.testing.assert_allclose(
            _extract_cost_gate_angles(scaled),
            np.array(_extract_cost_gate_angles(unscaled)) / 4.0,
        )

    def test_cost_frequencies_scale_with_the_cost_scale(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=2,
            cost_scale_fn=_build_constant_scale_fn(4.0),
            optimizer=default_optimizer,
            backend=dummy_simulator,
        )

        frequencies = qaoa.parameter_space.frequencies
        assert frequencies[0] == pytest.approx((0.25, 5))
        assert frequencies[2] == pytest.approx((0.25, 5))
        assert frequencies[1] == pytest.approx((2.0, 5))

    def test_losses_agree_when_the_angles_move_with_the_cost_scale(
        self, default_test_simulator, default_optimizer
    ):
        unscaled = _build_small_qubo_qaoa(default_test_simulator, default_optimizer)
        scaled = _build_small_qubo_qaoa(
            default_test_simulator,
            default_optimizer,
            cost_scale_fn=_build_constant_scale_fn(4.0),
        )

        loss, unmoved = _evaluate_losses(unscaled, np.array([[0.3, 0.7], [1.2, 0.7]]))
        (rescaled,) = _evaluate_losses(scaled, np.array([[1.2, 0.7]]))

        np.testing.assert_allclose(rescaled, loss, rtol=1e-9)
        assert not np.allclose(unmoved, loss, rtol=1e-6, atol=0)

    def test_the_function_is_called_on_the_programs_cost_hamiltonian(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(
            dummy_simulator, default_optimizer, cost_scale_fn=compute_cost_scale
        )

        assert qaoa.cost_scale == pytest.approx(
            compute_cost_scale(qaoa.cost_hamiltonian)
        )
        assert qaoa.cost_scale != 1.0

    def test_assigning_the_cost_hamiltonian_recomputes_the_scale(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(
            dummy_simulator, default_optimizer, cost_scale_fn=compute_cost_scale
        )
        before = qaoa.cost_scale

        qaoa.cost_hamiltonian = qaoa.cost_hamiltonian * 10.0

        assert qaoa.cost_scale == pytest.approx(10.0 * before)

    def test_exact_trotterization_scales_on_the_truncated_hamiltonian(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(
            dummy_simulator,
            default_optimizer,
            cost_scale_fn=compute_cost_scale,
            trotterization_strategy=ExactTrotterization(keep_top_n=1),
        )
        terms, _ = _split_identity_terms(qaoa.cost_hamiltonian)

        assert qaoa.cost_scale == pytest.approx(np.abs(terms.coeffs).max())

        qaoa.trotterization_strategy = None

        assert qaoa.cost_scale == pytest.approx(
            compute_cost_scale(qaoa.cost_hamiltonian)
        )

    def test_sampled_trotterization_scales_on_the_full_hamiltonian(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(
            dummy_simulator,
            default_optimizer,
            cost_scale_fn=compute_cost_scale,
            trotterization_strategy=QDrift(
                keep_fraction=0.3, sampling_budget=5, seed=42
            ),
        )

        assert qaoa.cost_scale == pytest.approx(
            compute_cost_scale(qaoa.cost_hamiltonian)
        )

    @pytest.mark.parametrize("value", [0.0, -1.0, np.inf, np.nan])
    def test_a_function_returning_a_non_positive_or_non_finite_scale_is_rejected(
        self, dummy_simulator, default_optimizer, value
    ):
        with pytest.raises(
            ValueError,
            match=exact_match(f"cost_scale must be positive and finite, got {value}."),
        ):
            _build_small_qubo_qaoa(
                dummy_simulator,
                default_optimizer,
                cost_scale_fn=_build_constant_scale_fn(value),
            )

    def test_a_non_callable_scale_function_is_rejected(
        self, dummy_simulator, default_optimizer
    ):
        with pytest.raises(
            TypeError, match=exact_match("cost_scale_fn must be callable, got float.")
        ):
            _build_small_qubo_qaoa(
                dummy_simulator, default_optimizer, cost_scale_fn=1e-3
            )

    def test_a_unit_scale_resumes_a_checkpoint_written_without_a_function(
        self, dummy_simulator, default_optimizer, tmp_path
    ):
        _checkpointed_path_qaoa(dummy_simulator, default_optimizer, tmp_path)

        restored = QAOA.load_state(
            tmp_path,
            backend=dummy_simulator,
            problem=MaxCutProblem(nx.path_graph(3)),
            cost_scale_fn=_build_constant_scale_fn(1.0),
        )

        assert restored.cost_scale == 1.0

    def test_a_checkpoint_resumes_only_under_the_scale_that_wrote_it(
        self, dummy_simulator, default_optimizer, tmp_path
    ):
        problem = BinaryOptimizationProblem(_SMALL_QUBO)
        written = _checkpointed_path_qaoa(
            dummy_simulator,
            default_optimizer,
            tmp_path,
            problem=problem,
            cost_scale_fn=compute_cost_scale,
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                f"The checkpoint was written with cost_scale {written.cost_scale:.6g}, "
                "but this program's is 1; pass the checkpointed run's "
                "cost_scale_fn."
            ),
        ):
            QAOA.load_state(tmp_path, backend=dummy_simulator, problem=problem)

        restored = QAOA.load_state(
            tmp_path,
            backend=dummy_simulator,
            problem=problem,
            cost_scale_fn=compute_cost_scale,
        )
        assert restored.cost_scale == written.cost_scale

    @pytest.mark.parametrize(
        "qubo, kwargs, where, reach, hint",
        [
            (_SMALL_QUBO, {}, "beyond", "6.28", _UNSCALED_HINT),
            (_LARGE_QUBO, {}, "far below", "6.28", _UNSCALED_HINT),
            (
                _SMALL_QUBO,
                {"cost_scale_fn": _build_constant_scale_fn(1.0)},
                "beyond",
                "2",
                "change cost_scale_fn to scale it to order one",
            ),
        ],
        ids=["small-coefficients", "large-coefficients", "function-out-of-reach"],
    )
    def test_a_run_warns_when_the_starting_angles_miss_the_optimal_angle(
        self, dummy_simulator, default_optimizer, qubo, kwargs, where, reach, hint
    ):
        qaoa = _path_qaoa(
            dummy_simulator,
            default_optimizer,
            problem=BinaryOptimizationProblem(qubo),
            **kwargs,
        )

        with pytest.warns(
            UserWarning,
            match=rf"^QAOA's optimal cost angle is expected near \S+, {where} the "
            rf"random starting angles, which span 0 to {reach}; "
            rf"{re.escape(hint)}\.$",
        ) as record:
            _run_once(qaoa)

        assert record[0].filename == __file__

    def test_a_scaled_program_draws_its_cost_angles_near_the_optimum(
        self, mocker, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(
            dummy_simulator,
            default_optimizer,
            n_layers=2,
            cost_scale_fn=compute_cost_scale,
        )
        optimize = mocker.spy(qaoa.optimizer, "optimize")

        _run_once(qaoa)

        gammas = optimize.call_args.kwargs["initial_params"][:, 0::2]
        assert gammas.min() >= 0.0
        assert gammas.max() <= 2.0

    @pytest.mark.parametrize(
        "problem, kwargs",
        [
            (
                BinaryOptimizationProblem(_SMALL_QUBO),
                {"cost_scale_fn": compute_cost_scale},
            ),
            (
                MaxCutProblem(nx.bull_graph()),
                {"cost_scale_fn": compute_cost_scale},
            ),
            (MaxCutProblem(nx.path_graph(3)), {}),
        ],
        ids=["scaled-unknown-period", "scaled-known-period", "unscaled-known-period"],
    )
    def test_a_run_does_not_warn_when_the_optimal_angle_is_within_the_draw(
        self, dummy_simulator, default_optimizer, problem, kwargs
    ):
        qaoa = _path_qaoa(dummy_simulator, default_optimizer, problem=problem, **kwargs)

        _run_once_without_out_of_reach_warning(qaoa)

    def test_a_run_from_given_angles_does_not_warn(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = _build_small_qubo_qaoa(dummy_simulator, default_optimizer)

        _run_once_without_out_of_reach_warning(
            qaoa, initial_params=np.array([0.1, 0.2])
        )


class TestQAOAQDriftMultiSample:
    """Tests for QAOA with multi-sample QDrift (n_hamiltonians_per_iteration > 1).

    Several tests locate the ``TrotterSpecStage`` inside the cost pipeline via
    ``_cost_pipeline._stages``. This couples to the pipeline's internal structure,
    but there is no public API to observe the number of Hamiltonian samples
    produced — the stage's ``expand`` output is the only observable.
    """

    @staticmethod
    def _find_trotter_stage(qaoa):
        """Locate the TrotterSpecStage in the (memoized) cost-protocol pipeline."""
        pipeline = qaoa._build_preprocessor_pipeline(qaoa.cost_preprocessor())
        for stage in pipeline.stages:
            if isinstance(stage, TrotterSpecStage):
                return stage
        raise AssertionError("TrotterSpecStage not found in cost pipeline")

    def test_exact_trotterization_uses_single_hamiltonian_sample(
        self, mocker, default_test_simulator
    ):
        """With ExactTrotterization, TrotterSpecStage.expand produces a single ham sample."""
        strategy = ExactTrotterization(keep_top_n=3)
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=1,
            trotterization_strategy=strategy,
            max_iterations=1,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        )

        trotter_stage = self._find_trotter_stage(qaoa)

        # Spy on the TrotterSpecStage.expand to inspect how many ham samples are produced
        spy = mocker.spy(trotter_stage, "expand")
        mocker.patch.object(qaoa, "sample_solution")
        qaoa.run()

        # Check that expand produced only 1 ham sample (ham_id=0)
        batch, _token = spy.spy_return
        ham_ids = {
            key[0][1] for key in batch
        }  # Extract ham_id from (("ham", id),) keys
        assert ham_ids == {0}

    def test_multi_sample_generates_circuits_with_hamiltonian_id(
        self, mocker, default_test_simulator
    ):
        """TrotterSpecStage.expand with multi-sample QDrift produces multiple ham IDs."""
        strategy = QDrift(
            keep_fraction=0.3,
            sampling_budget=5,
            n_hamiltonians_per_iteration=3,
            seed=42,
        )
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=1,
            trotterization_strategy=strategy,
            max_iterations=1,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        )

        trotter_stage = self._find_trotter_stage(qaoa)

        spy = mocker.spy(trotter_stage, "expand")
        mocker.patch.object(qaoa, "sample_solution")
        qaoa.run()

        # Check that expand produced 3 ham samples
        batch, _token = spy.spy_return
        ham_ids = {key[0][1] for key in batch}
        assert ham_ids == {0, 1, 2}

    @pytest.mark.e2e
    def test_multi_sample_qaoa_e2e_solution(self, default_test_simulator):
        """QAOA with multi-sample QDrift runs to completion and finds correct MAXCUT."""
        G = make_bull_graph()
        default_test_simulator.set_seed(1997)

        # p=2 + COBYLA so the optimal cut tops the distribution despite unseeded shots.
        strategy = QDrift(
            keep_fraction=0.5,
            sampling_budget=6,
            n_hamiltonians_per_iteration=5,
            seed=123,
        )
        qaoa = QAOA(
            MaxCutProblem(G),
            n_layers=2,
            trotterization_strategy=strategy,
            max_iterations=20,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            seed=1997,
        )

        emitted = []
        with bind_test_run_scope(emitted.append):
            qaoa.run()

        assert qaoa.total_circuit_count > 0
        assert qaoa.total_run_time >= 0
        iteration_events = [
            event for event in emitted if isinstance(event, AdvanceEvent)
        ]
        assert len(qaoa.losses_history) == len(iteration_events)
        assert qaoa.best_loss < float("inf")

        # At least one of the top solutions achieves the optimal cut (more stable
        # than single best). Seed one_exchange: unseeded it falls back to the
        # global RNG, making max_cut_val depend on test ordering under -n auto.
        max_cut_val, _ = nx.algorithms.approximation.maxcut.one_exchange(G, seed=1997)

        def cut_value(partition1):
            partition0 = set(G.nodes()) - set(partition1)
            return sum(
                1 for u, v in G.edges() if (u in partition0) != (v in partition0)
            )

        top_solutions = qaoa.get_top_solutions(n=5, include_decoded=True)
        optimal_solutions = [
            sol
            for sol in top_solutions
            if sol.decoded is not None and cut_value(sol.decoded) == max_cut_val
        ]
        assert len(optimal_solutions) >= 1

        # Verify nodes in the optimal cut are valid graph nodes
        for sol in optimal_solutions:
            assert all(node in G.nodes() for node in sol.decoded)

    def test_multi_sample_trotter_stage_is_evaluation_scoped_for_qdrift(
        self, default_test_simulator
    ):
        """QDrift samples are reused within, but not across, evaluations."""
        strategy = QDrift(
            keep_fraction=0.5,
            sampling_budget=4,
            n_hamiltonians_per_iteration=3,
            seed=42,
        )
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=1,
            trotterization_strategy=strategy,
            max_iterations=1,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        )

        trotter_stage = self._find_trotter_stage(qaoa)
        env = qaoa._build_pipeline_env()
        assert trotter_stage.cache_key_extras(env) == (env.evaluation_counter,)

    def test_state_drift_is_rejected(self, dummy_simulator):
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            trotterization_strategy=QDrift(
                sampling_budget=2, sampling_strategy="state_drift"
            ),
            max_iterations=1,
            backend=dummy_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        )
        with pytest.raises(
            ValueError,
            match=exact_match(
                "sampling_strategy='state_drift' needs the initial state and "
                "time of a time evolution; only TimeEvolution supplies them."
            ),
        ):
            qaoa.run()

    def test_multi_sample_final_computation_merges_histograms(
        self, mocker, default_test_simulator
    ):
        """Every sampled Hamiltonian's histogram reaches the merge, not just one."""
        n_hamiltonians = 3
        strategy = QDrift(
            keep_fraction=0.5,
            sampling_budget=4,
            n_hamiltonians_per_iteration=n_hamiltonians,
            seed=456,
        )
        qaoa = QAOA(
            MaxCutProblem(nx.bull_graph()),
            n_layers=1,
            trotterization_strategy=strategy,
            max_iterations=2,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        )
        spy = mocker.spy(_trotter_spec_stage, "average_values")

        qaoa.run()

        assert any(
            isinstance(value, dict)
            for call in spy.call_args_list
            for value in call.args[0]
        )
        assert all(len(call.args[0]) == n_hamiltonians for call in spy.call_args_list)

        probs = next(iter(qaoa.best_probs.values()))
        assert np.isclose(sum(probs.values()), 1.0)

    @pytest.mark.e2e
    def test_qdrift_zne_with_shot_based_backend(self, default_test_simulator):
        """ZNE works with shot-based backends via per-observable postprocessing."""
        G = make_bull_graph()
        default_test_simulator.set_seed(1997)

        scale_factors = [1.0, 3.0]
        zne_protocol = ZNE(
            scale_factors=scale_factors,
            extrapolator=LinearExtrapolator(),
        )
        strategy = QDrift(
            keep_fraction=0.5,
            sampling_budget=4,
            n_hamiltonians_per_iteration=2,
            seed=123,
        )
        qaoa = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            trotterization_strategy=strategy,
            qem_protocol=zne_protocol,
            max_iterations=5,
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            seed=1997,
        )

        qaoa.run()

        assert qaoa.total_circuit_count > 0
        assert qaoa.total_run_time >= 0
        assert len(qaoa.losses_history) == 5
        assert qaoa.best_loss < float("inf")


def test_loaded_state_keeps_the_constructed_trotterization_strategy(
    dummy_simulator, default_optimizer
):
    def make_qaoa(strategy):
        return QAOA(
            MaxCutProblem(nx.bull_graph()),
            trotterization_strategy=strategy,
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

    source = make_qaoa(ExactTrotterization(keep_top_n=3))
    strategy = ExactTrotterization(keep_top_n=2)
    target = make_qaoa(strategy)

    target._load_subclass_state(source._save_subclass_state())

    assert target.trotterization_strategy is strategy


def test_loaded_solution_is_decoded_by_the_constructed_problem(
    dummy_simulator, default_optimizer
):
    """A checkpoint restored onto a relabelled graph reports the new labels."""
    graph = nx.bull_graph()

    def make_qaoa(g):
        return QAOA(
            MaxCutProblem(g), backend=dummy_simulator, optimizer=default_optimizer
        )

    source = make_qaoa(graph)
    seed_best_probs(source, {"10100": 1.0})
    target = make_qaoa(nx.relabel_nodes(graph, {node: f"n{node}" for node in graph}))

    target._load_subclass_state(source._save_subclass_state())

    top = target.get_top_solutions(n=1, include_decoded=True)[0]
    assert top.bitstring == "10100"
    assert top.decoded == target._decode_solution_fn("10100")
    assert top.decoded != source._decode_solution_fn("10100")


def _path_qaoa(dummy_simulator, default_optimizer, problem=None, **kwargs):
    return QAOA(
        MaxCutProblem(nx.path_graph(3)) if problem is None else problem,
        backend=dummy_simulator,
        optimizer=default_optimizer,
        **kwargs,
    )


def _checkpointed_path_qaoa(backend, optimizer, checkpoint_dir, **kwargs):
    """Run a path-graph QAOA for one iteration, checkpointing into ``checkpoint_dir``."""
    qaoa = _path_qaoa(backend, optimizer, **kwargs)
    qaoa.run(
        max_iterations=1,
        perform_final_computation=False,
        checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir),
    )
    return qaoa


def test_checkpoint_restores_numpy_problem_metadata_as_plain_python(
    dummy_simulator, default_optimizer, tmp_path
):
    source = _path_qaoa(dummy_simulator, default_optimizer)
    source.problem_metadata = {
        "weights": np.array([1.5, 2.0]),
        "nested": {"size": np.int64(3)},
        "pairs": [(0, np.float64(0.5))],
    }
    source.run(
        max_iterations=1,
        perform_final_computation=False,
        checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
    )

    target = QAOA.load_state(
        tmp_path, backend=dummy_simulator, problem=MaxCutProblem(nx.path_graph(3))
    )

    assert target.problem_metadata == {
        "weights": [1.5, 2.0],
        "nested": {"size": 3},
        "pairs": [[0, 0.5]],
    }


@pytest.mark.parametrize("key", ["problem_metadata", "cost_scale"])
def test_load_rejects_a_state_missing_required_keys(
    dummy_simulator, default_optimizer, tmp_path, key
):
    _checkpointed_path_qaoa(dummy_simulator, default_optimizer, tmp_path)

    verify_load_state_rejects_missing_state_key(
        tmp_path,
        key,
        lambda: QAOA.load_state(
            tmp_path, backend=dummy_simulator, problem=MaxCutProblem(nx.path_graph(3))
        ),
    )


def test_load_ignores_a_loss_constant_saved_by_an_earlier_version(
    dummy_simulator, default_optimizer, tmp_path
):
    source = _checkpointed_path_qaoa(dummy_simulator, default_optimizer, tmp_path)
    edit_checkpointed_subclass_state(
        tmp_path, lambda data: data.update(loss_constant=1.5)
    )

    target = QAOA.load_state(
        tmp_path, backend=dummy_simulator, problem=MaxCutProblem(nx.path_graph(3))
    )

    assert target.cost_hamiltonian == source.cost_hamiltonian


def test_qaoa_defaults(dummy_simulator, default_optimizer):
    qaoa = QAOA(
        _make_problem(
            cost=SparsePauliOp(["ZI", "IZ"]), mixer=SparsePauliOp(["XI", "IX"])
        ),
        backend=dummy_simulator,
        optimizer=default_optimizer,
    )

    assert qaoa.max_iterations == 10
    assert qaoa.problem_metadata == {}


def test_qaoa_rejects_a_non_initial_state(dummy_simulator, default_optimizer):
    with pytest.raises(
        TypeError,
        match=exact_match(
            "initial_state must be an InitialState instance or None, got str"
        ),
    ):
        _path_qaoa(dummy_simulator, default_optimizer, initial_state="zeros")


def test_cost_layers_use_gamma_and_mixer_layers_use_beta(
    dummy_simulator, default_optimizer
):
    qaoa = _path_qaoa(dummy_simulator, default_optimizer, n_layers=2)

    assert [param.name for param in qaoa._params.flatten()] == [
        "γ[0]",
        "β[0]",
        "γ[1]",
        "β[1]",
    ]

    circuit = qaoa._build_qaoa_qiskit_circuit(qaoa.cost_hamiltonian)
    driving_names: dict[str, set[str]] = {}
    for instruction in circuit.data:
        for angle in instruction.operation.params:
            if isinstance(angle, ParameterExpression):
                driving_names.setdefault(instruction.operation.name, set()).update(
                    parameter.name.split("[")[0] for parameter in angle.parameters
                )
    assert driving_names == {"rzz": {"γ"}, "rx": {"β"}}


def test_cost_pipeline_circuits_render_at_the_program_precision(
    dummy_simulator, default_optimizer
):
    qaoa = _path_qaoa(dummy_simulator, default_optimizer, precision=4)

    forward = qaoa._build_preprocessor_pipeline(
        qaoa.cost_preprocessor()
    ).run_forward_pass(qaoa._initial_spec(), qaoa._build_pipeline_env())

    assert {meta.precision for meta in forward.initial_batch.values()} == {4}


class _RepairToFullCover(MinVertexCoverProblem):
    """Repairs every infeasible cover to the all-selected one."""

    def repair_infeasible_bitstring(self, bitstring):
        return "1" * len(bitstring)


@pytest.fixture
def ramp_qaoa(dummy_simulator, default_optimizer):
    """Min vertex cover on a 4-node path, sampled with ``P(i) ∝ i + 1``.

    The covers of the path ``0-1-2-3`` are 1010, 0110, 0101, 1110, 1101, 1011,
    0111 and 1111; every other bitstring leaves an edge uncovered.
    """
    qaoa = QAOA(
        _RepairToFullCover(nx.path_graph(4)),
        backend=dummy_simulator,
        optimizer=default_optimizer,
    )
    seed_best_probs(qaoa, {format(i, "04b"): (i + 1) / 136 for i in range(16)}, "0")
    return qaoa


def test_get_top_solutions_defaults_to_ten_undecoded(ramp_qaoa):
    solutions = ramp_qaoa.get_top_solutions()

    assert len(solutions) == 10
    assert all(solution.decoded is None for solution in solutions)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {"min_prob": 10 / 136},
            ["1111", "1110", "1101", "1100", "1011", "1010", "1001"],
        ),
        (
            {"n": None, "feasibility": "filter"},
            ["1010", "0110", "0101", "1110", "1101", "1011", "0111", "1111"],
        ),
        (
            {"n": None, "feasibility": "filter", "min_prob": 10 / 136},
            ["1010", "1110", "1101", "1011", "1111"],
        ),
        ({"n": 0, "feasibility": "filter"}, []),
    ],
    ids=["ignore-min-prob", "filter-all", "filter-min-prob", "filter-none"],
)
def test_get_top_solutions_selection(ramp_qaoa, kwargs, expected):
    solutions = ramp_qaoa.get_top_solutions(**kwargs)

    assert [solution.bitstring for solution in solutions] == expected
    assert all(solution.decoded is None for solution in solutions)


def test_get_top_solutions_repair_merges_every_sample_into_a_minimal_cover(ramp_qaoa):
    """All 16 samples, eight of them infeasible, end in a two-node cover."""
    solutions = ramp_qaoa.get_top_solutions(n=None, feasibility="repair")

    assert {s.bitstring for s in solutions} == {"1010", "0110", "0101"}
    assert {s.energy for s in solutions} == {2.0}
    assert sum(s.prob for s in solutions) == pytest.approx(1.0)


def test_get_top_solutions_merges_samples_differing_only_in_slack(
    dummy_simulator, default_optimizer
):
    """Two 0.3/0.2 samples of 100 merge to 0.5 before min_prob=0.4 applies."""
    problem = BinaryOptimizationProblem(
        np.diag([-1.0, -2.0, -3.0]),
        constraints=[LinearConstraint([1, 1, 1], "<=", 1)],
    )
    n_slack = problem.cost_hamiltonian.num_qubits - 3
    qaoa = QAOA(problem, backend=dummy_simulator, optimizer=default_optimizer)
    seed_best_probs(
        qaoa,
        {
            "100" + "0" * n_slack: 0.3,
            "100" + "1" * n_slack: 0.2,
            "110" + "0" * n_slack: 0.5,
        },
    )

    ignored = qaoa.get_top_solutions(min_prob=0.4)
    filtered = qaoa.get_top_solutions(feasibility="filter", include_decoded=True)

    assert [(s.bitstring, s.prob) for s in ignored] == [("100", 0.5), ("110", 0.5)]
    assert [(s.bitstring, s.prob, s.energy) for s in filtered] == [("100", 0.5, -1.0)]
    np.testing.assert_array_equal(filtered[0].decoded, [1, 0, 0])


def test_top_solution_drops_slack(default_test_simulator, default_optimizer):
    problem = BinaryOptimizationProblem(
        np.diag([-1.0, -2.0, -3.0]),
        constraints=[LinearConstraint([1, 1, 1], "<=", 1)],
    )
    qaoa = QAOA(
        problem,
        n_layers=1,
        max_iterations=1,
        backend=default_test_simulator,
        optimizer=default_optimizer,
        seed=1997,
    )
    qaoa.run()

    measured = next(iter(qaoa.best_probs[0]))
    top = qaoa.get_top_solutions(n=1, include_decoded=True)[0]

    assert len(measured) == problem.cost_hamiltonian.num_qubits
    assert len(top.bitstring) == 3
    np.testing.assert_array_equal(top.decoded, problem.decode_fn(top.bitstring))


@pytest.mark.parametrize(
    "kwargs, match",
    [({"feasibility": "bogus"}, "feasibility"), ({"n": -1}, "non-negative")],
)
def test_get_top_solutions_rejects_bad_arguments(
    kwargs, match, dummy_simulator, default_optimizer
):
    qaoa = QAOA(
        BinaryOptimizationProblem(QUBO_MATRIX),
        n_layers=1,
        optimizer=default_optimizer,
        backend=dummy_simulator,
    )
    with pytest.raises(ValueError, match=match):
        qaoa.get_top_solutions(**kwargs)


class TestFinalComputationDecode:
    """Test that sample_solution handles arbitrary decode returns."""

    def test_decode_returns_none(self, default_test_simulator, default_optimizer):
        """When decode_fn returns None, solution is None."""
        problem = BinaryOptimizationProblem(QUBO_MATRIX)
        qaoa = QAOA(
            problem,
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        # Override the decode fn on the QAOA instance after construction
        qaoa._decode_solution_fn = lambda bs: None
        qaoa.run()
        assert qaoa.get_top_solutions(n=1, include_decoded=True)[0].decoded is None

    def test_decode_returns_custom_type(
        self, default_test_simulator, default_optimizer
    ):
        """When decode_fn returns a custom type, solution passes it through."""
        problem = BinaryOptimizationProblem(QUBO_MATRIX)
        qaoa = QAOA(
            problem,
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        qaoa._decode_solution_fn = lambda bs: [0, 2, 1, 0]
        qaoa.run()
        top = qaoa.get_top_solutions(n=1, include_decoded=True)[0]
        assert top.decoded == [0, 2, 1, 0]

    def test_default_decode(self, default_test_simulator, default_optimizer):
        """Default QUBO decode returns a binary int array."""
        qaoa = QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        qaoa.run()
        sol = qaoa.get_top_solutions(n=1, include_decoded=True)[0].decoded
        assert all(b in (0, 1) for b in sol)


class TestCharacterize:
    """``characterize`` adopts the report's depth and angles until trained."""

    def _make_qaoa(self, backend, optimizer, problem=None, **kwargs):
        return QAOA(
            problem or MaxCutProblem(nx.path_graph(3)),
            backend=backend,
            optimizer=optimizer,
            max_iterations=1,
            **kwargs,
        )

    @pytest.mark.parametrize(
        "report, layers, angles",
        [
            (TWO_LAYER_REPORT, 2, [0.1, 0.3, 0.2, 0.4]),
            (
                {
                    "recommended_layers": 3,
                    "curve": TWO_LAYER_REPORT["curve"],
                },
                3,
                [0.1, 0.4, 0.2, 0.5, 0.3, 0.6],
            ),
        ],
        ids=["sampling-recommendation", "energy-recommendation-fallback"],
    )
    def test_run_starts_from_the_recommended_depth_and_angles(
        self, mocker, default_test_simulator, default_optimizer, report, layers, angles
    ):
        characterize = mocker.patch.object(
            _qaoa_module,
            "characterize_and_validate",
            return_value=make_characterization(report),
        )
        qaoa = self._make_qaoa(
            default_test_simulator,
            default_optimizer,
            cost_scale_fn=_build_constant_scale_fn(2.0),
        )
        optimize = mocker.spy(qaoa.optimizer, "optimize")

        result = qaoa.characterize("service", ["010"])
        qaoa.run(perform_final_computation=False)

        assert characterize.call_args.args == (qaoa.problem, ["010"])
        assert qaoa.characterization is result
        expected = np.array(angles)
        expected[0::2] *= 2.0
        assert qaoa.n_layers == layers
        np.testing.assert_allclose(
            optimize.call_args.kwargs["initial_params"][0], expected
        )

    def test_a_characterised_start_does_not_warn_about_the_cost_angle(
        self, mocker, dummy_simulator, default_optimizer
    ):
        mocker.patch.object(
            _qaoa_module,
            "characterize_and_validate",
            return_value=make_characterization(TWO_LAYER_REPORT),
        )
        qaoa = self._make_qaoa(
            dummy_simulator,
            default_optimizer,
            problem=BinaryOptimizationProblem(_SMALL_QUBO),
        )
        qaoa.characterize("service", ["010"])

        _run_once_without_out_of_reach_warning(qaoa)

    @pytest.mark.parametrize(
        "report",
        [
            {},
            {
                "recommended_layers": 2,
                "curve": [{"layers": 2, "gammas": [], "betas": []}],
            },
        ],
        ids=["no-depth", "no-angles"],
    )
    def test_a_report_without_depth_or_angles_raises(
        self, mocker, default_test_simulator, default_optimizer, report
    ):
        mocker.patch.object(
            _qaoa_module,
            "characterize_and_validate",
            return_value=make_characterization(report),
        )
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "The characterisation report recommends no depth with angles."
            ),
        ):
            qaoa.characterize("service", ["010"])

        assert qaoa.characterization is None
        assert qaoa.n_layers == 1

    def test_refuses_a_mixer_other_than_x(
        self, mocker, default_test_simulator, default_optimizer
    ):
        characterize = mocker.patch.object(_qaoa_module, "characterize_and_validate")
        qaoa = self._make_qaoa(
            default_test_simulator,
            default_optimizer,
            problem=MaxCliqueProblem(nx.path_graph(3)),
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Characterisation models the X mixer; this program uses another."
            ),
        ):
            qaoa.characterize("service", ["010"])

        characterize.assert_not_called()

    def test_refuses_a_trained_program(
        self, mocker, default_test_simulator, default_optimizer
    ):
        characterize = mocker.patch.object(_qaoa_module, "characterize_and_validate")
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        qaoa.run(perform_final_computation=False)

        with pytest.raises(
            RuntimeError,
            match=exact_match("characterize() must run before the program is trained."),
        ):
            qaoa.characterize("service", ["010"])

        characterize.assert_not_called()

    def test_checkpoint_restores_the_characterisation_and_its_depth(
        self, mocker, dummy_simulator, default_optimizer, tmp_path
    ):
        mocker.patch.object(
            _qaoa_module,
            "characterize_and_validate",
            return_value=make_characterization(TWO_LAYER_REPORT),
        )
        source = self._make_qaoa(dummy_simulator, default_optimizer)
        source.characterize("service", ["010"])
        source.run(
            perform_final_computation=False,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
        )

        target = QAOA.load_state(
            tmp_path, backend=dummy_simulator, problem=MaxCutProblem(nx.path_graph(3))
        )

        assert target.characterization == source.characterization
        assert target.n_layers == 2


class TestSampleSolution:
    """Tests for ``sample_solution(params)`` — sampling without training."""

    def _make_qaoa(self, backend, optimizer, n_layers=1, **kwargs):
        return QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            n_layers=n_layers,
            backend=backend,
            max_iterations=1,
            optimizer=optimizer,
            **kwargs,
        )

    def test_a_configured_sampling_backend_runs_the_sampling(
        self, mocker, default_test_simulator, default_optimizer, make_maestro_simulator
    ):
        sampling_backend = make_maestro_simulator()
        primary_submit = mocker.spy(default_test_simulator, "submit_circuits")
        sampling_submit = mocker.spy(sampling_backend, "submit_circuits")
        qaoa = self._make_qaoa(
            default_test_simulator, default_optimizer, sampling_backend=sampling_backend
        )

        qaoa.sample_solution(np.array([0.1, 0.2]))

        primary_submit.assert_not_called()
        sampling_submit.assert_called_once()

    def test_a_backend_override_wins_over_the_configured_sampling_backend(
        self, mocker, default_test_simulator, default_optimizer, make_maestro_simulator
    ):
        sampling_backend = make_maestro_simulator()
        override_backend = make_maestro_simulator()
        configured_submit = mocker.spy(sampling_backend, "submit_circuits")
        override_submit = mocker.spy(override_backend, "submit_circuits")
        qaoa = self._make_qaoa(
            default_test_simulator, default_optimizer, sampling_backend=sampling_backend
        )

        qaoa.sample_solution(np.array([0.1, 0.2]), backend=override_backend)

        configured_submit.assert_not_called()
        override_submit.assert_called_once()
        assert qaoa.sampling_backend is sampling_backend

    def test_populates_best_probs(self, default_test_simulator, default_optimizer):
        """``sample_solution`` produces the same kind of outputs as ``run()``'s final step."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        params = np.array([0.1, 0.2])

        qaoa.sample_solution(params)

        top = qaoa.get_top_solutions(n=1)[0]
        assert len(top.bitstring) == qaoa.n_qubits
        assert qaoa.best_probs  # measurement probs were populated
        assert qaoa.total_circuit_count > 0

    def test_a_sampled_untrained_program_has_results(
        self, default_test_simulator, default_optimizer
    ):
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        assert qaoa.has_results() is False

        qaoa.sample_solution(np.array([0.1, 0.2]))

        assert qaoa.has_results() is True

    def test_standalone_sampling_uses_one_direct_progress_session(
        self, default_test_simulator, default_optimizer, recording_direct_sessions
    ):
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)

        qaoa.sample_solution(np.array([0.1, 0.2]))

        assert len(recording_direct_sessions) == 1
        session = recording_direct_sessions[0]
        terminal_events = [
            event for event in session.emitted if isinstance(event, FinishEvent)
        ]
        assert len(terminal_events) == 1
        assert terminal_events[0].status is TerminalStatus.SUCCESS
        assert session.state.get(qaoa._progress_key).terminal_status is (
            TerminalStatus.SUCCESS
        )

    def test_skips_cost_pipeline(
        self, mocker, default_test_simulator, default_optimizer
    ):
        """``sample_solution`` must not dispatch any EXPECTATION job."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        spy = mocker.spy(qaoa, "evaluate")

        qaoa.sample_solution(np.array([0.1, 0.2]))

        # Only the sample protocol runs — the cost protocol is never evaluated.
        assert [call.args[1].name for call in spy.call_args_list] == ["sample"]

    def test_does_not_mutate_best_params(
        self, default_test_simulator, default_optimizer
    ):
        """After ``run()`` then ``sample_solution(other_params)``, ``best_params`` is unchanged."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        qaoa.run()
        trained = qaoa.best_params.copy()

        other = trained + 1.0
        qaoa.sample_solution(other)

        np.testing.assert_array_equal(qaoa.best_params, trained)

    def test_wrong_shape_raises(self, default_test_simulator, default_optimizer):
        """``params`` with mismatched per-set size raises ``ValueError``."""
        qaoa = self._make_qaoa(
            default_test_simulator, default_optimizer, n_layers=2
        )  # expects 4 params

        with pytest.raises(ValueError, match="does not match"):
            qaoa.sample_solution(np.array([0.1, 0.2, 0.3]))  # 3 != 4

    def test_no_args_before_run_raises(self, default_test_simulator, default_optimizer):
        """``sample_solution()`` before ``run()`` raises a clear ``RuntimeError``."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)

        with pytest.raises(RuntimeError, match="call run\\(\\) first"):
            qaoa.sample_solution()

    def test_returns_self(self, default_test_simulator, default_optimizer):
        """``sample_solution`` returns the program for method chaining."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        assert qaoa.sample_solution(np.array([0.1, 0.2])) is qaoa

    def test_does_not_mutate_optimizer_state(
        self, default_test_simulator, default_optimizer
    ):
        """``sample_solution`` leaves optimizer-side state (losses, iterations) untouched."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)

        qaoa.sample_solution(np.array([0.1, 0.2]))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert qaoa.losses_history == []
        assert qaoa.current_iteration == 0
        assert qaoa.optimize_result is None

    def test_followed_by_run_works(self, default_test_simulator, default_optimizer):
        """Calling ``run()`` after ``sample_solution()`` produces a normal training run."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        qaoa.sample_solution(np.array([0.1, 0.2]))

        qaoa.run()

        assert qaoa.current_iteration == 1
        assert len(qaoa.losses_history) == 1
        assert qaoa.optimize_result is not None
        assert qaoa.get_top_solutions(n=1)


def _make_problem(cost: SparsePauliOp, mixer: SparsePauliOp, wire_labels=None):
    _labels = wire_labels

    class _Problem(QAOAProblem):
        @property
        def cost_hamiltonian(self):
            return cost

        @property
        def mixer_hamiltonian(self):
            return mixer

        @property
        def decode_fn(self):
            return lambda bs: bs

        @property
        def recommended_initial_state(self):
            return SuperpositionState()

        @property
        def wire_labels(self):
            return _labels if _labels is not None else super().wire_labels

    return _Problem()


class TestWireSpaceInvariant:
    @pytest.mark.parametrize(
        "cost_terms, mixer_terms, match",
        [
            pytest.param(
                ["IZZ", "ZZI"],
                ["IIIX", "IIXI", "IXII", "XIII"],
                r"mixer_hamiltonian\.num_qubits is 4 but the program has 3 qubits",
                id="mixer_wider_than_cost",
            ),
            pytest.param(
                ["IIZZ", "ZZII"],
                ["IIX", "IXI", "XII"],
                r"mixer_hamiltonian\.num_qubits is 3 but the program has 4 qubits",
                id="cost_wider_than_mixer",
            ),
        ],
    )
    def test_width_mismatch_raises(
        self, dummy_simulator, default_optimizer, cost_terms, mixer_terms, match
    ):
        prob = _make_problem(
            cost=SparsePauliOp.from_list([(t, 1.0) for t in cost_terms]),
            mixer=SparsePauliOp.from_list([(t, 1.0) for t in mixer_terms]),
        )
        with pytest.raises(ValueError, match=match):
            QAOA(prob, backend=dummy_simulator, optimizer=default_optimizer)

    def test_wire_labels_misaligned_with_hamiltonians_raises(
        self, dummy_simulator, default_optimizer
    ):
        # cost & mixer both 3-qubit but wire_labels claims 4 — qubit `i` of
        # the SPOs no longer maps to wire_labels[i].
        prob = _make_problem(
            cost=SparsePauliOp.from_list([("IZZ", 1.0), ("ZZI", 1.0)]),
            mixer=SparsePauliOp.from_list([("IIX", 1.0), ("IXI", 1.0), ("XII", 1.0)]),
            wire_labels=("a", "b", "c", "d"),
        )
        with pytest.raises(
            ValueError,
            match=r"cost_hamiltonian\.num_qubits is 3 but the program has 4 qubits",
        ):
            QAOA(prob, backend=dummy_simulator, optimizer=default_optimizer)

    @pytest.mark.parametrize("attribute", ["cost_hamiltonian", "mixer_hamiltonian"])
    def test_assigning_a_hamiltonian_of_another_width_raises(
        self, dummy_simulator, default_optimizer, attribute
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(2)),
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                f"{attribute}.num_qubits is 3 but the program has 2 qubits; "
                "they must match."
            ),
        ):
            setattr(qaoa, attribute, SparsePauliOp.from_list([("XII", 1.0)]))

    def test_isolated_node_graph_with_wire_labels_succeeds(
        self, dummy_simulator, default_optimizer
    ):
        g = nx.Graph()
        g.add_edges_from([(0, 1), (1, 2), (0, 2)])
        g.add_node(3)
        qaoa = QAOA(
            MaxCutProblem(g), backend=dummy_simulator, optimizer=default_optimizer
        )
        assert qaoa.n_qubits == 4

    def test_isolated_node_maxcut_runs_end_to_end(
        self, default_test_simulator, default_optimizer
    ):
        g = nx.Graph()
        g.add_edges_from([(0, 1), (1, 2), (0, 2)])
        g.add_node(3)
        qaoa = QAOA(
            MaxCutProblem(g),
            backend=default_test_simulator,
            max_iterations=1,
            n_layers=1,
            optimizer=default_optimizer,
        )
        qaoa.run()
        top = qaoa.get_top_solutions(n=1, include_decoded=True)[0]
        assert len(top.bitstring) == 4
        assert set(top.bitstring) <= {"0", "1"}
        assert top.decoded is not None


class TestCostPipelineCache:
    """QAOA cost-circuit construction reuses each pipeline's forward cache."""

    @staticmethod
    def _make_qaoa(strategy, backend, optimizer):
        return QAOA(
            MaxCutProblem(make_bull_graph()),
            n_layers=1,
            trotterization_strategy=strategy,
            backend=backend,
            max_iterations=1,
            optimizer=optimizer,
        )

    @staticmethod
    def _cost_pipeline(qaoa):
        return qaoa._build_preprocessor_pipeline(qaoa.cost_preprocessor())

    @staticmethod
    def _forward(qaoa):
        return TestCostPipelineCache._cost_pipeline(qaoa).run_forward_pass(
            qaoa._initial_spec(),
            qaoa._build_pipeline_env(),
        )

    def test_deterministic_strategy_reuses_stage_output(
        self, dummy_simulator, mocker, default_optimizer
    ):
        qaoa = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        spy = mocker.spy(qaoa, "_build_qaoa_qiskit_circuit")

        first = self._forward(qaoa)
        second = self._forward(qaoa)

        assert second.initial_batch is first.initial_batch
        assert spy.call_count == 1

    def test_qdrift_reuses_only_within_evaluation(
        self, dummy_simulator, default_optimizer
    ):
        strategy = QDrift(
            sampling_budget=2,
            n_hamiltonians_per_iteration=1,
            seed=42,
        )
        qaoa = self._make_qaoa(strategy, dummy_simulator, default_optimizer)
        first = self._forward(qaoa)
        same_evaluation = self._forward(qaoa)
        qaoa._evaluation_counter += 1
        next_evaluation = self._forward(qaoa)

        assert same_evaluation.initial_batch is first.initial_batch
        assert next_evaluation.initial_batch is not first.initial_batch

    def test_qdrift_resamples_for_non_qng_optimizer(self, dummy_simulator, mocker):
        qaoa = QAOA(
            MaxCutProblem(make_bull_graph()),
            n_layers=1,
            trotterization_strategy=QDrift(
                sampling_budget=2,
                n_hamiltonians_per_iteration=1,
                seed=42,
            ),
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=2,
            backend=dummy_simulator,
        )
        trotter_stage = next(
            stage
            for stage in self._cost_pipeline(qaoa).stages
            if isinstance(stage, TrotterSpecStage)
        )
        expand_spy = mocker.spy(trotter_stage, "expand")

        qaoa.run(perform_final_computation=False)

        assert expand_spy.call_count >= 2

    def test_construction_does_not_eager_build(
        self, dummy_simulator, default_optimizer
    ):
        """Construction leaves the compatibility factory unpopulated."""
        qaoa = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        assert qaoa._cost_circuit is None

    def test_cache_independent_per_instance(self, dummy_simulator, default_optimizer):
        qaoa1 = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        qaoa2 = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )

        assert (
            self._cost_pipeline(qaoa1)._forward_cache
            is not self._cost_pipeline(qaoa2)._forward_cache
        )

    @pytest.mark.parametrize(
        ("attribute", "replacement"),
        [
            ("cost_hamiltonian", [("ZIIII", 2.0), ("IZIII", -1.0)]),
            ("mixer_hamiltonian", [("YIIII", 1.0), ("IYIII", 1.0)]),
        ],
        ids=["cost", "mixer"],
    )
    def test_reassigning_a_hamiltonian_rebuilds_derived_state(
        self, dummy_simulator, default_optimizer, attribute, replacement
    ):
        qaoa = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        old_rule = qaoa._grad_shift_rule
        old_circuit = qaoa.cost_circuit

        setattr(qaoa, attribute, SparsePauliOp.from_list(replacement))

        assert qaoa.cost_circuit is not old_circuit
        assert qaoa._grad_shift_rule is not old_rule

    @pytest.mark.parametrize(
        ("attribute", "replacement"),
        [
            (
                "cost_hamiltonian",
                SparsePauliOp.from_list([("ZIIII", 2.0), ("IZIII", -1.0)]),
            ),
            (
                "mixer_hamiltonian",
                SparsePauliOp.from_list([("YIIII", 1.0), ("IYIII", 1.0)]),
            ),
            ("n_layers", 2),
            ("initial_state", ZerosState()),
            ("trotterization_strategy", ExactTrotterization(keep_top_n=1)),
        ],
        ids=["cost", "mixer", "n_layers", "initial_state", "trotterization"],
    )
    def test_reassigning_the_ansatz_inputs_rebuilds_the_circuits(
        self, dummy_simulator, default_optimizer, attribute, replacement
    ):
        qaoa = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        first = self._forward(qaoa)

        setattr(qaoa, attribute, replacement)
        second = self._forward(qaoa)

        assert second.initial_batch is not first.initial_batch
        assert (
            next(iter(second.initial_batch.values())).circuit_bodies
            != next(iter(first.initial_batch.values())).circuit_bodies
        )

    def test_reassigning_n_layers_resizes_the_parameters(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = self._make_qaoa(
            ExactTrotterization(), dummy_simulator, default_optimizer
        )
        shifts_before, _ = qaoa._grad_shift_rule

        qaoa.n_layers = 3
        shifts_after, _ = qaoa._grad_shift_rule

        assert qaoa.n_params == 6
        assert len(qaoa.cost_circuit.parameters) == 6
        assert (shifts_before.shape[1], shifts_after.shape[1]) == (2, 6)


class TestObservableMeasuringContracts(ObservableMeasuringContractsBase):
    @pytest.fixture
    def make_program(self, dummy_simulator, default_optimizer):
        def _make(**kwargs):
            return QAOA(
                MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
                backend=dummy_simulator,
                optimizer=default_optimizer,
                **kwargs,
            )

        return _make
