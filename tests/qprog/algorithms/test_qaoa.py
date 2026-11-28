# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0


import warnings
from collections.abc import Hashable, Mapping

import networkx as nx
import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Clbit, Parameter, ParameterExpression, Qubit
from qiskit.quantum_info import SparsePauliOp

from divi.circuits.zne import ZNE, LinearExtrapolator
from divi.hamiltonians._term_ops import _spo_to_qiskit_basis_gates
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    QDrift,
)
from divi.pipeline.stages import (
    CircuitSpecStage,
    TrotterSpecStage,
    _trotter_spec_stage,
)
from divi.qprog.algorithms import QAOA
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.initial_states import SuperpositionState, ZerosState
from divi.qprog.optimizers import MonteCarloOptimizer, ScipyMethod, ScipyOptimizer
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    MaxCliqueProblem,
    MaxCutProblem,
    MinVertexCoverProblem,
    QAOAProblem,
)
from divi.reporting._events import EventKind, TerminalStatus
from tests._helpers import exact_match
from tests.qprog._program_contracts import (
    ObservableMeasuringContractsBase,
    edit_checkpointed_subclass_state,
    verify_correct_circuit_count,
    verify_load_state_rejects_missing_state_key,
)
from tests.qprog.algorithms._helpers import seed_best_probs
from tests.qprog.problems._helpers import QUBO_MATRIX, make_bull_graph

_INCOMMENSURATE_MESSAGE = exact_match(
    "Parameters [0] have no parameter-shift rule: each drives a gate outside the "
    "supported rotations, enters an angle non-linearly or through another symbol, "
    "or carries incommensurate frequencies. Use a gradient-free optimizer or SPSA."
)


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
        with pytest.raises(NotImplementedError, match=_INCOMMENSURATE_MESSAGE):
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
        with pytest.raises(
            NotImplementedError,
            match=exact_match(
                "QAOA has no parameter-shift gradient for stochastic or approximate "
                "trotterization. Use a gradient-free optimizer or SPSA."
            ),
        ):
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
        with qaoa._bind_progress_emitter(emitted.append):
            qaoa.run()

        assert qaoa.total_circuit_count > 0
        assert qaoa.total_run_time >= 0
        iteration_events = [
            event for event in emitted if event.kind is EventKind.ADVANCE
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
        spy = mocker.spy(_trotter_spec_stage, "reduce_merge_histograms")

        qaoa.run()

        assert spy.call_count > 0
        for call in spy.call_args_list:
            grouped = call.args[0]
            assert all(len(values) == n_hamiltonians for values in grouped.values())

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
    source._results["solution_bitstring"] = "10100"
    target = make_qaoa(nx.relabel_nodes(graph, {node: f"n{node}" for node in graph}))

    target._load_subclass_state(source._save_subclass_state())

    assert target.solution == target._decode_solution_fn("10100")
    assert target.solution != source._decode_solution_fn("10100")
    assert target.solution_bitstring == "10100"


def _path_qaoa(dummy_simulator, default_optimizer, **kwargs):
    return QAOA(
        MaxCutProblem(nx.path_graph(3)),
        backend=dummy_simulator,
        optimizer=default_optimizer,
        **kwargs,
    )


def _checkpointed_path_qaoa(backend, optimizer, checkpoint_dir):
    """Run a path-graph QAOA for one iteration, checkpointing into ``checkpoint_dir``."""
    qaoa = _path_qaoa(backend, optimizer)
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


def test_load_rejects_a_state_missing_required_keys(
    dummy_simulator, default_optimizer, tmp_path
):
    _checkpointed_path_qaoa(dummy_simulator, default_optimizer, tmp_path)

    verify_load_state_rejects_missing_state_key(
        tmp_path,
        "problem_metadata",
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
        return "1" * len(bitstring), "repaired", float(len(bitstring))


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
            {"n": 0, "feasibility": "filter"},
            ["1010", "0110", "0101", "1110", "1101", "1011", "0111", "1111"],
        ),
        (
            {"n": 0, "feasibility": "filter", "min_prob": 10 / 136},
            ["1010", "1110", "1101", "1011", "1111"],
        ),
    ],
    ids=["ignore-min-prob", "filter-all", "filter-min-prob"],
)
def test_get_top_solutions_selection(ramp_qaoa, kwargs, expected):
    solutions = ramp_qaoa.get_top_solutions(**kwargs)

    assert [solution.bitstring for solution in solutions] == expected
    assert all(solution.decoded is None for solution in solutions)


def test_get_top_solutions_repair_merges_into_the_repaired_cover(ramp_qaoa):
    """The eight infeasible samples (total weight 47/136) fold into 1111."""
    solutions = ramp_qaoa.get_top_solutions(n=0, feasibility="repair")

    full_cover = next(s for s in solutions if s.bitstring == "1111")
    assert full_cover.prob == pytest.approx((16 + 47) / 136)
    assert len(solutions) == 8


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
        assert qaoa.solution is None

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
        assert qaoa.solution == [0, 2, 1, 0]

    def test_default_decode(self, default_test_simulator, default_optimizer):
        """Default QUBO decode returns a binary int array."""
        qaoa = QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        qaoa.run()
        sol = qaoa.solution
        assert all(b in (0, 1) for b in sol)

    def test_solution_bitstring_after_run(
        self, default_test_simulator, default_optimizer
    ):
        """``solution_bitstring`` exposes the raw measured bitstring as a string."""
        qaoa = QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        qaoa.run()
        bs = qaoa.solution_bitstring
        assert isinstance(bs, str)
        assert len(bs) == qaoa.n_qubits
        assert set(bs) <= {"0", "1"}
        # Bitstring corresponds to the same state ``solution`` was decoded from.
        assert [int(c) for c in bs] == list(qaoa.solution)

    def test_solution_bitstring_before_run_raises(
        self, default_test_simulator, default_optimizer
    ):
        """Accessing ``solution_bitstring`` before ``.run()`` is an error."""
        qaoa = QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            backend=default_test_simulator,
            max_iterations=1,
            optimizer=default_optimizer,
        )
        with pytest.raises(
            RuntimeError, match=r"not available yet.*sample_solution\(\)"
        ):
            _ = qaoa.solution_bitstring


class TestSampleSolution:
    """Tests for ``sample_solution(params)`` — sampling without training."""

    def _make_qaoa(self, backend, optimizer, n_layers=1):
        return QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            n_layers=n_layers,
            backend=backend,
            max_iterations=1,
            optimizer=optimizer,
        )

    def test_populates_solution_and_bitstring(
        self, default_test_simulator, default_optimizer
    ):
        """``sample_solution`` produces the same kind of outputs as ``run()``'s final step."""
        qaoa = self._make_qaoa(default_test_simulator, default_optimizer)
        params = np.array([0.1, 0.2])

        qaoa.sample_solution(params)

        assert qaoa.solution_bitstring is not None
        assert isinstance(qaoa.solution_bitstring, str)
        assert len(qaoa.solution_bitstring) == qaoa.n_qubits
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
            event for event in session.emitted if event.kind is EventKind.FINISH
        ]
        assert len(terminal_events) == 1
        assert terminal_events[0].terminal_status is TerminalStatus.SUCCESS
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
        assert qaoa.solution is not None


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
        assert len(qaoa.solution_bitstring) == 4
        assert set(qaoa.solution_bitstring) <= {"0", "1"}
        assert qaoa.solution is not None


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


_ASYMMETRIC_3Q_QUBO: Mapping[tuple[Hashable, ...], float] = {
    (0,): -1.2,
    (1,): 0.7,
    (2,): -0.5,
    (0, 1): 1.8,
    (1, 2): -1.4,
    (): 0.35,
}


def _build_routed_ecr_qaoa_circuit(
    problem: QAOAProblem,
    wire_map: tuple[int, ...] = (3, 0, 2),
    n_circuit_qubits: int = 4,
) -> tuple[QuantumCircuit, tuple[Parameter, ...]]:
    """Build a 2-layer routed QAOA circuit with custom param order, ancilla, and ecr."""
    z1 = Parameter("Z_1")
    x1 = Parameter("X_1")
    z2 = Parameter("Z_2")
    x2 = Parameter("X_2")
    ordered_params = (z1, x1, z2, x2)

    logical_qc = QuantumCircuit(len(wire_map))
    logical_qc.compose(
        problem.recommended_initial_state.build(range(len(wire_map))), inplace=True
    )
    cost_spo = problem.cost_hamiltonian
    qubits = list(range(len(wire_map)))
    for gamma, beta in ((z1, x1), (z2, x2)):
        _spo_to_qiskit_basis_gates(logical_qc, cost_spo, gamma, qubits)
        problem.apply_mixer(logical_qc, beta, qubits)

    routed = QuantumCircuit(n_circuit_qubits, n_circuit_qubits)
    ancillas = sorted(set(range(n_circuit_qubits)) - set(wire_map))
    for anc in ancillas:
        routed.h(anc)
    routed.compose(logical_qc, qubits=list(wire_map), inplace=True)
    compiled = transpile(
        routed,
        basis_gates=["ecr", "rz", "sx", "x", "rx", "h"],
        optimization_level=0,
    )
    compiled.measure(range(n_circuit_qubits), range(n_circuit_qubits))
    return compiled, ordered_params


class TestPrecompiledCircuitQAOA:
    """Tests for QAOA with an externally pre-compiled QuantumCircuit."""

    def test_evaluate_cost_matches_trotterized_qaoa_without_optimizer(
        self, default_test_simulator
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        assert "ecr" in {inst.operation.name for inst in circuit.data}
        assert tuple(circuit.parameters) != ordered_params

        stock = QAOA(problem, n_layers=2, backend=default_test_simulator)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            backend=default_test_simulator,
        )

        assert compiled.n_layers == 2
        assert compiled.n_params == 4
        assert compiled.n_qubits == 3
        assert compiled.cost_circuit.n_qubits == 4
        assert compiled.cost_circuit.wire_map == (3, 0, 2)
        assert compiled.cost_circuit.parameters == ordered_params
        assert isinstance(compiled._spec_stage(), CircuitSpecStage)
        assert compiled._initial_spec() is compiled.cost_circuit

        single_params = np.array([0.37, 0.61, -0.43, 0.29])
        assert compiled.evaluate_cost(single_params) == pytest.approx(
            stock.evaluate_cost(single_params), rel=1e-7
        )

        batch_params = np.array(
            [
                [0.37, 0.61, -0.43, 0.29],
                [-0.21, 0.84, 0.55, -0.17],
            ]
        )
        np.testing.assert_allclose(
            compiled.evaluate_cost(batch_params),
            stock.evaluate_cost(batch_params),
            rtol=1e-7,
        )

    def test_sample_solution_projects_wire_map_and_drops_ancillas(
        self, make_maestro_simulator
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        params = np.array([0.45, 0.35, 0.75, 0.25])

        sim_stock = make_maestro_simulator(shots=20_000)
        sim_stock.set_seed(1234)
        stock = QAOA(problem, n_layers=2, backend=sim_stock)
        stock.sample_solution(params)

        sim_compiled = make_maestro_simulator(shots=20_000)
        sim_compiled.set_seed(1234)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            backend=sim_compiled,
        )
        compiled.sample_solution(params)

        assert len(compiled.solution_bitstring) == 3
        assert compiled.solution_bitstring == stock.solution_bitstring
        assert list(compiled.solution) == list(stock.solution)

        compiled_probs = compiled.best_probs[0]
        stock_probs = stock.best_probs[0]
        assert all(len(bs) == 3 for bs in compiled_probs)
        assert sum(compiled_probs.values()) == pytest.approx(1.0)
        for bs, prob in stock_probs.items():
            assert compiled_probs.get(bs, 0.0) == pytest.approx(prob, abs=0.025)

        top = compiled.get_top_solutions(n=3, include_decoded=True)
        assert len(top) == 3
        assert all(len(entry.bitstring) == 3 for entry in top)

    def test_dry_run_reports_routed_circuit_and_sample_routine(self, dummy_simulator):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            backend=dummy_simulator,
        )

        reports = compiled.dry_run()

        assert set(reports) == {"cost", "sample"}
        spec_info = reports["cost"].stages[0]
        assert spec_info.name == "CircuitSpecStage"
        assert spec_info.metadata["n_qubits"] == 4
        assert reports["cost"].total_circuits >= 1
        assert reports["sample"].total_circuits == 1

    def test_cobyla_optimization_matches_trotterized_qaoa(self, default_test_simulator):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        init_params = np.array([[0.25, 0.4, 0.5, 0.3]])

        default_test_simulator.set_seed(99)
        stock = QAOA(
            problem,
            n_layers=2,
            max_iterations=8,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            backend=default_test_simulator,
        ).run(initial_params=init_params)

        default_test_simulator.set_seed(99)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            max_iterations=8,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            backend=default_test_simulator,
        ).run(initial_params=init_params)

        assert compiled.best_loss == pytest.approx(stock.best_loss, rel=1e-7)
        np.testing.assert_allclose(compiled.best_params, stock.best_params, atol=1e-6)
        assert len(compiled.solution_bitstring) == 3
        assert set(compiled.solution_bitstring) <= {"0", "1"}

    def test_l_bfgs_b_optimization_matches_trotterized_qaoa_via_vjp(
        self, default_test_simulator
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        init_params = np.array([[0.3, 0.4, 0.2, 0.5]])

        stock = QAOA(
            problem,
            n_layers=2,
            max_iterations=5,
            optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
            backend=default_test_simulator,
        )
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            max_iterations=5,
            optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
            backend=default_test_simulator,
        )

        np.testing.assert_allclose(
            compiled._evaluate_gradients(init_params),
            stock._evaluate_gradients(init_params),
            rtol=1e-7,
            atol=1e-9,
        )

        default_test_simulator.set_seed(77)
        stock.run(initial_params=init_params)
        default_test_simulator.set_seed(77)
        compiled.run(initial_params=init_params)

        assert compiled.best_loss == pytest.approx(stock.best_loss, rel=1e-6)
        np.testing.assert_allclose(compiled.best_params, stock.best_params, atol=1e-5)
        assert len(compiled.solution_bitstring) == 3

    def test_l_bfgs_b_on_sampling_backend_uses_circuit_derived_parameter_space(
        self, sampling_test_simulator
    ):
        # MaxCliqueProblem with constrained mixer declares mixer_parameter_frequency=(1.0, 6);
        # a pre-compiled circuit with plain RX/RZ gates must derive frequencies from its own
        # gates rather than inheriting the problem's mixer frequency.
        problem = MaxCliqueProblem(nx.path_graph(3), use_constrained_mixer=True)
        p0, p1 = Parameter("a0"), Parameter("a1")
        qc = QuantumCircuit(3)
        qc.h([0, 1, 2])
        qc.rz(p0, 0)
        qc.rx(p1, 1)

        sampling_test_simulator.set_seed(42)
        compiled = QAOA(
            problem,
            circuit=qc,
            circuit_parameters=(p0, p1),
            max_iterations=2,
            optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
            backend=sampling_test_simulator,
            seed=42,
        )

        assert compiled.parameter_space.frequencies == ((1.0, 1), (1.0, 1))
        shifts, _ = compiled._grad_shift_rule
        assert shifts.shape == (4, 2)

        compiled.run(initial_params=np.array([[0.2, 0.3]]))
        assert len(compiled.solution_bitstring) == 3

    def test_identity_wire_map_is_the_default(self, default_test_simulator):
        problem = MaxCutProblem(nx.path_graph(3))
        p0, p1 = Parameter("p0"), Parameter("p1")
        qc = QuantumCircuit(3)
        qc.h([0, 1, 2])
        qc.rzz(2 * p0, 0, 1)
        qc.rzz(2 * p0, 1, 2)
        qc.rx(2 * p1, [0, 1, 2])

        compiled = QAOA(
            problem,
            circuit=qc,
            circuit_parameters=(p0, p1),
            backend=default_test_simulator,
        )
        assert compiled.n_layers == 1
        assert compiled.cost_circuit.parameters == (p0, p1)
        assert compiled.cost_circuit.wire_map == (0, 1, 2)

        loss = compiled.evaluate_cost(np.array([0.3, 0.4]))
        assert np.isfinite(loss)

    def test_zne_mitigation_works_with_precompiled_routed_circuit(
        self, sampling_test_simulator
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        sampling_test_simulator.set_seed(123)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            qem_protocol=ZNE(
                scale_factors=[1.0, 3.0], extrapolator=LinearExtrapolator()
            ),
            backend=sampling_test_simulator,
        )

        loss = compiled.evaluate_cost(np.array([0.2, 0.3, 0.4, 0.1]))
        assert np.isfinite(loss)

    def test_checkpoint_round_trip_and_ansatz_mismatch_guard(
        self, dummy_simulator, tmp_path
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)

        source = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            max_iterations=1,
            optimizer=MonteCarloOptimizer(population_size=3, n_best_sets=1),
            backend=dummy_simulator,
            seed=7,
        )
        source.run(
            perform_final_computation=False,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
        )

        loaded = QAOA.load_state(
            tmp_path,
            backend=dummy_simulator,
            problem=problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
        )
        assert loaded.current_iteration == 1
        np.testing.assert_allclose(loaded.best_params, source.best_params)

        with pytest.raises(ValueError, match="ansatz"):
            QAOA.load_state(
                tmp_path,
                backend=dummy_simulator,
                problem=problem,
                n_layers=2,
            )

        with pytest.raises(ValueError, match="ansatz"):
            QAOA.load_state(
                tmp_path,
                backend=dummy_simulator,
                problem=problem,
                circuit=circuit,
                circuit_parameters=ordered_params,
                wire_map=(0, 3, 2),
            )

    @pytest.mark.parametrize(
        "extra_kwargs",
        [
            {"circuit_parameters": [Parameter("p0"), Parameter("p1")]},
            {"wire_map": [0, 1, 2]},
        ],
        ids=["circuit_parameters-only", "wire_map-only"],
    )
    def test_rejects_circuit_parameters_or_wire_map_without_circuit(
        self, dummy_simulator, extra_kwargs
    ):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "circuit_parameters and wire_map require a pre-compiled circuit."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                backend=dummy_simulator,
                **extra_kwargs,
            )

    def test_rejects_non_quantum_circuit(self, dummy_simulator):
        with pytest.raises(TypeError, match="QuantumCircuit"):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit="not-a-circuit",  # type: ignore[arg-type]
                backend=dummy_simulator,
            )

    @pytest.mark.parametrize(
        "extra_kwargs",
        [
            {"initial_state": ZerosState()},
            {"trotterization_strategy": ExactTrotterization()},
        ],
        ids=["initial_state", "trotterization_strategy"],
    )
    def test_rejects_initial_state_or_trotterization_strategy_with_circuit(
        self, dummy_simulator, extra_kwargs
    ):
        p0, p1 = Parameter("p0"), Parameter("p1")
        qc = QuantumCircuit(3)
        qc.rx(p0, 0)
        qc.rz(p1, 1)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "initial_state and trotterization_strategy cannot be combined "
                "with a pre-compiled circuit; the circuit already fixes the ansatz."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc,
                circuit_parameters=(p0, p1),
                backend=dummy_simulator,
                **extra_kwargs,
            )

    @pytest.mark.parametrize("n_params", [0, 1, 3], ids=["zero", "one", "three"])
    def test_rejects_zero_or_odd_parameter_counts(self, dummy_simulator, n_params):
        params = [Parameter(f"p{idx}") for idx in range(n_params)]
        qc = QuantumCircuit(3)
        for idx, param in enumerate(params):
            qc.rx(param, idx % 3)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "A pre-compiled QAOA circuit needs two parameters per layer "
                f"(cost angle, mixer angle); got {n_params}."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc,
                circuit_parameters=params,
                backend=dummy_simulator,
            )

    def test_requires_circuit_parameters_with_circuit(self, dummy_simulator):
        gamma, beta = Parameter("gamma"), Parameter("beta")
        qc = QuantumCircuit(3)
        qc.rz(gamma, 0)
        qc.rx(beta, 0)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "circuit_parameters is required with a pre-compiled circuit: list "
                "the circuit's parameters per layer, cost angle then mixer angle "
                "([γ_0, β_0, γ_1, β_1, ...])."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc,
                backend=dummy_simulator,
            )

    def test_parameter_sets_follow_circuit_parameters_not_parameter_names(
        self, default_test_simulator
    ):
        """Names that sort mixer-before-cost must not reorder a parameter set."""
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        gammas = [Parameter(f"gamma_{layer}") for layer in range(2)]
        betas = [Parameter(f"beta_{layer}") for layer in range(2)]
        qubits = list(range(3))
        qc = QuantumCircuit(3)
        qc.compose(problem.recommended_initial_state.build(qubits), inplace=True)
        for gamma, beta in zip(gammas, betas):
            _spo_to_qiskit_basis_gates(qc, problem.cost_hamiltonian, gamma, qubits)
            problem.apply_mixer(qc, beta, qubits)

        compiled = QAOA(
            problem,
            circuit=qc,
            circuit_parameters=(gammas[0], betas[0], gammas[1], betas[1]),
            backend=default_test_simulator,
        )
        stock = QAOA(problem, n_layers=2, backend=default_test_simulator)

        params = np.array([0.37, 0.61, -0.43, 0.29])
        assert compiled.evaluate_cost(params) == pytest.approx(
            stock.evaluate_cost(params), rel=1e-7
        )

    @pytest.mark.parametrize(
        "names, exc_type",
        [
            pytest.param(["p0", "p0"], ValueError, id="duplicate"),
            pytest.param(["p0"], ValueError, id="missing-one"),
            pytest.param(["p0", "p1", "unknown"], ValueError, id="extra"),
            pytest.param(["p0", "unknown"], ValueError, id="foreign"),
            pytest.param("p0p1", TypeError, id="str"),
            pytest.param(["p0", 1.5], TypeError, id="non-parameter-entry"),
        ],
    )
    def test_rejects_invalid_circuit_parameters(self, dummy_simulator, names, exc_type):
        by_name = {name: Parameter(name) for name in ("p0", "p1", "unknown")}
        qc = QuantumCircuit(3)
        qc.rx(by_name["p0"], 0)
        qc.rz(by_name["p1"], 1)
        bad_params = (
            names
            if isinstance(names, str)
            else [by_name.get(name, name) for name in names]
        )

        with pytest.raises(exc_type, match="circuit_parameters"):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc,
                circuit_parameters=bad_params,
                backend=dummy_simulator,
            )

    def test_rejects_n_layers_that_disagrees_with_circuit_parameters(
        self, dummy_simulator
    ):
        params = [Parameter(f"p{i}") for i in range(4)]
        qc = QuantumCircuit(3)
        for idx, param in enumerate(params):
            qc.rx(param, idx % 3)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "n_layers (1) does not match the 2 layer(s) given by "
                "circuit_parameters."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc,
                circuit_parameters=params,
                n_layers=1,
                backend=dummy_simulator,
            )

    @pytest.mark.parametrize("with_circuit", [False, True], ids=["stock", "compiled"])
    @pytest.mark.parametrize(
        "bad_n_layers, exc_type",
        [
            pytest.param(True, TypeError, id="bool"),
            pytest.param(1.5, TypeError, id="float"),
            pytest.param("2", TypeError, id="str"),
            pytest.param(0, ValueError, id="zero"),
            pytest.param(-2, ValueError, id="negative"),
        ],
    )
    def test_rejects_invalid_n_layers(
        self, dummy_simulator, with_circuit, bad_n_layers, exc_type
    ):
        circuit_kwargs = {}
        if with_circuit:
            params = [Parameter(f"p{i}") for i in range(4)]
            qc = QuantumCircuit(3)
            for idx, param in enumerate(params):
                qc.rx(param, idx % 3)
            circuit_kwargs = {"circuit": qc, "circuit_parameters": params}

        with pytest.raises(exc_type, match="n_layers"):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                n_layers=bad_n_layers,
                backend=dummy_simulator,
                **circuit_kwargs,
            )

    def test_accepts_a_circuit_built_on_bits_without_registers(
        self, default_test_simulator
    ):
        """Circuit exporters often emit circuits on bare bits, measurements
        included; they run like any other compiled circuit."""
        gamma, beta = Parameter("gamma"), Parameter("beta")
        circuit = QuantumCircuit(
            [Qubit() for _ in range(3)], [Clbit() for _ in range(3)]
        )
        circuit.x(1)
        circuit.rz(gamma, 0)
        circuit.rx(beta, 2)
        circuit.measure(range(3), range(3))

        compiled = QAOA(
            MaxCutProblem(nx.path_graph(3)),
            circuit=circuit,
            circuit_parameters=[gamma, beta],
            backend=default_test_simulator,
        )
        compiled.sample_solution([0.0, 0.0])

        assert compiled.solution_bitstring == "010"

    def test_ignores_the_problem_mixer(self, dummy_simulator):
        """The compiled circuit fixes the ansatz, so a mixer the built-in ansatz
        would reject does not stop the program from being built."""
        problem = _make_problem(
            cost=SparsePauliOp.from_list([("IZZ", 1.0), ("ZZI", 1.0)]),
            mixer=SparsePauliOp.from_list([("IIIX", 1.0)]),
        )
        gamma, beta = Parameter("gamma"), Parameter("beta")
        circuit = QuantumCircuit(3)
        circuit.rzz(gamma, 0, 1)
        circuit.rx(beta, 2)

        with pytest.raises(ValueError, match="mixer_hamiltonian.num_qubits is 4"):
            QAOA(problem, backend=dummy_simulator)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=[gamma, beta],
            backend=dummy_simulator,
        )

        assert compiled.n_qubits == 3

    def test_rejects_wider_circuit_without_wire_map(self, dummy_simulator):
        p0, p1 = Parameter("p0"), Parameter("p1")
        qc_4q = QuantumCircuit(4)
        qc_4q.rx(p0, 0)
        qc_4q.rz(p1, 2)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "circuit has 4 qubits while problem has 3 variables; pass "
                "wire_map to map problem variables onto circuit qubits."
            ),
        ):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc_4q,
                circuit_parameters=(p0, p1),
                backend=dummy_simulator,
            )

    @pytest.mark.parametrize(
        "bad_wire_map, exc_type, match",
        [
            pytest.param([0, 1], ValueError, "one circuit qubit per", id="too-few"),
            pytest.param(
                [0, 1, 2, 3], ValueError, "one circuit qubit per", id="too-many"
            ),
            pytest.param([0, 0, 2], ValueError, "duplicate", id="duplicate"),
            pytest.param([0, 1, 4], ValueError, "out of range", id="too-large"),
            pytest.param([-1, 0, 1], ValueError, "out of range", id="negative"),
            pytest.param("012", TypeError, "sequence of ints", id="str"),
            pytest.param([True, 0, 1], TypeError, "must be ints", id="bool"),
            pytest.param([0.5, 1, 2], TypeError, "must be ints", id="float"),
        ],
    )
    def test_rejects_invalid_wire_map(
        self, dummy_simulator, bad_wire_map, exc_type, match
    ):
        p0, p1 = Parameter("p0"), Parameter("p1")
        qc_4q = QuantumCircuit(4)
        qc_4q.rx(p0, 0)
        qc_4q.rz(p1, 2)

        with pytest.raises(exc_type, match=match):
            QAOA(
                MaxCutProblem(nx.path_graph(3)),
                circuit=qc_4q,
                circuit_parameters=(p0, p1),
                wire_map=bad_wire_map,
                backend=dummy_simulator,
            )

    def test_rejects_mutating_n_layers_initial_state_or_trotterization_after_init(
        self, dummy_simulator
    ):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=(3, 0, 2),
            backend=dummy_simulator,
        )

        # Re-assigning the circuit's own depth is harmless.
        compiled.n_layers = 2
        assert compiled.n_layers == 2

        def _owned_by_circuit(name: str) -> str:
            return exact_match(
                f"{name} cannot be set on a QAOA built from a pre-compiled "
                "circuit; the circuit already fixes the ansatz."
            )

        with pytest.raises(ValueError, match=_owned_by_circuit("n_layers")):
            compiled.n_layers = 3

        with pytest.raises(ValueError, match=_owned_by_circuit("initial_state")):
            compiled.initial_state = ZerosState()

        with pytest.raises(
            ValueError, match=_owned_by_circuit("trotterization_strategy")
        ):
            compiled.trotterization_strategy = ExactTrotterization()

        with pytest.raises(ValueError, match=_owned_by_circuit("mixer_hamiltonian")):
            compiled.mixer_hamiltonian = SparsePauliOp.from_list(
                [("IIX", 1.0), ("IXI", 1.0), ("XII", 1.0)]
            )

    def test_accepts_single_pass_iterable_wire_map(self, default_test_simulator):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)
        compiled = QAOA(
            problem,
            circuit=circuit,
            circuit_parameters=ordered_params,
            wire_map=reversed([2, 0, 3]),
            backend=default_test_simulator,
        )

        assert compiled.cost_circuit.wire_map == (3, 0, 2)
        stock = QAOA(problem, n_layers=2, backend=default_test_simulator)
        params = np.array([0.37, 0.61, -0.43, 0.29])
        assert compiled.evaluate_cost(params) == pytest.approx(
            stock.evaluate_cost(params), rel=1e-7
        )


class TestPrecompiledObservableMeasuringContracts(ObservableMeasuringContractsBase):
    @pytest.fixture
    def make_program(self, dummy_simulator, default_optimizer):
        problem = BinaryOptimizationProblem(_ASYMMETRIC_3Q_QUBO)
        circuit, ordered_params = _build_routed_ecr_qaoa_circuit(problem)

        def _make(**kwargs):
            return QAOA(
                problem,
                circuit=circuit,
                circuit_parameters=ordered_params,
                wire_map=(3, 0, 2),
                backend=dummy_simulator,
                optimizer=default_optimizer,
                **kwargs,
            )

        return _make
