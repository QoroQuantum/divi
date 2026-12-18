# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import json
import logging
import warnings
from functools import partial
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest
from pydantic import ValidationError
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult

from divi.backends import MaestroConfig
from divi.circuits import MetaCircuit
from divi.circuits.zne import ZNE
from divi.exceptions import ExecutionCancelledError, VJPUnavailableError
from divi.hamiltonians.trotterization import QDrift
from divi.pipeline import (
    CircuitPreprocessor,
    ContractViolation,
    CostEstimate,
    PipelineResult,
)
from divi.qprog import EarlyStopping, ParameterSpace, RunBudget, StopReason
from divi.qprog._program_checkpoint import VQACheckpoint, VQAIterationCheckpoint
from divi.qprog.algorithms import (
    QAOA,
)
from divi.qprog.checkpointing import (
    CheckpointConfig,
    CheckpointCorruptedError,
    list_checkpoints,
)
from divi.qprog.checkpointing.names import (
    PROGRAM_COMPLETION_FILE,
    PROGRAM_STATE_FILE,
)
from divi.qprog.mixins import SolutionEntry, SolutionSamplingMixin
from divi.qprog.optimizers import (
    CheckpointableOptimizer,
    GridSearchOptimizer,
    MonteCarloOptimizer,
    OptimizerState,
    QNGOptimizer,
    QNSPSAOptimizer,
    QUIVEROptimizer,
    ScipyMethod,
    ScipyOptimizer,
    SPSAOptimizer,
)
from divi.qprog.optimizers._monte_carlo import MonteCarloState
from divi.qprog.problems import MaxCutProblem
from divi.qprog.variational_quantum_algorithm import VariationalQuantumAlgorithm
from divi.reporting._events import (
    AdvanceEvent,
    FinishEvent,
    ProgressEvent,
    ShowEvent,
    TerminalStatus,
)
from divi.reporting._session import open_run_scope
from tests._helpers import (
    bind_cancelled_run_scope,
    bind_test_run_scope,
    build_dephasing_config,
    exact_match,
    press_ctrl_c,
)
from tests.pipeline._helpers import meta_from_circuit, metric_compatible_vqe
from tests.qprog._helpers import (
    DEVICE_SHOTS_ENDED_PATTERN,
    build_analytic_budget_warning,
    build_unknown_frequencies_message,
    central_difference_hessian_of_loss,
    central_difference_of_loss,
    restore_iteration_checkpoint,
)
from tests.qprog.algorithms._helpers import seed_best_probs
from tests.qprog.optimizers._helpers import NO_FINITE_COST


@pytest.fixture
def mock_backend(make_dummy_simulator):
    return make_dummy_simulator(1000)


class SampleVQAProgram(SolutionSamplingMixin, VariationalQuantumAlgorithm):
    def __init__(self, circ_count, run_time, n_params_per_layer=4, **kwargs):
        self.circ_count = circ_count
        self.run_time = run_time
        self._n_params_per_layer = n_params_per_layer

        self.n_layers = 1
        self.current_iteration = 0
        self.max_iterations = 0  # Default value to prevent AttributeError

        super().__init__(backend=kwargs.pop("backend", None), **kwargs)

        self.n_qubits = 2
        self.cost_hamiltonian = SparsePauliOp.from_sparse_list(
            [("X", [0], 1.0), ("Z", [1], 1.0), ("XZ", [0, 1], 1.0)], num_qubits=2
        )
        self.checkpointed_value = None

    @property
    def n_params_per_layer(self) -> int:
        return self._n_params_per_layer

    def _create_cost_circuit(self) -> MetaCircuit:
        qc = QuantumCircuit(2)
        for index, theta in enumerate(
            ParameterVector("theta", self._n_params_per_layer)
        ):
            qc.ry(theta, index % 2)
        qc.cx(0, 1)
        return meta_from_circuit(
            qc,
            parameters=tuple(qc.parameters),
            observable=self.cost_hamiltonian,
            precision=self._precision,
        )

    def _run_solution_measurement_for(self, param_sets, *, backend=None):
        # This double's circuit measures an expectation value, not a sampling
        # distribution, so the real PROBS pipeline would yield malformed
        # ``best_probs``. Sampling-distribution behaviour is exercised by the
        # concrete VQE/QAOA suites; here it is inert.
        return

    def run(
        self,
        perform_final_computation: bool = True,
        **kwargs,
    ) -> tuple[int, float]:
        return super().run(
            perform_final_computation=perform_final_computation,
            **kwargs,
        )

    def _save_subclass_state(self) -> dict[str, Any]:
        """Save SampleVQAProgram-specific state."""
        return {
            **super()._save_subclass_state(),
            "checkpointed_value": self.checkpointed_value,
        }

    def _load_subclass_state(self, state: dict[str, Any]) -> None:
        """Load SampleVQAProgram-specific state."""
        super()._load_subclass_state(state)
        self.checkpointed_value = state.get("checkpointed_value")


def _build_final_result(iterate):
    """The final result an optimizer returns after ``iterate``: its best member,
    with a 1-D ``x`` and a float ``fun``."""
    losses = np.asarray(iterate.fun, dtype=np.float64).ravel()
    best = int(np.argmin(losses))
    return OptimizeResult(x=np.atleast_2d(iterate.x)[best], fun=float(losses[best]))


class BaseVariationalQuantumAlgorithmTest:
    """Base test class for VariationalQuantumAlgorithm functionality."""

    @pytest.fixture(autouse=True)
    def _dummy_backend_factory(self, make_dummy_simulator):
        self._make_backend = make_dummy_simulator

    def _create_mock_optimizer(self, mocker, n_param_sets=1):
        """Helper to create a mock optimizer with specified n_param_sets."""
        mock_optimizer = mocker.MagicMock(spec=CheckpointableOptimizer)
        mock_optimizer.n_param_sets = n_param_sets
        mock_optimizer.has_resume_state = False
        # No finite cost, so the program keeps the iterate its callback tracked.
        mock_optimizer.optimize.return_value = OptimizeResult(x=np.zeros(4), fun=np.nan)
        return mock_optimizer

    def _create_program_with_mock_optimizer(self, mocker, **kwargs):
        """Helper method to create SampleProgram with mocked optimizer and backend."""
        if "optimizer" not in kwargs:
            kwargs["optimizer"] = self._create_mock_optimizer(mocker, n_param_sets=1)
        if "backend" not in kwargs:
            kwargs["backend"] = self._make_backend(1000)
        return SampleVQAProgram(circ_count=1, run_time=0.1, **kwargs)

    def _setup_program_with_probs(self, mocker, probs_dict: dict[str, float], **kwargs):
        """Helper to create a program with a synthetic probability distribution."""
        program = self._create_program_with_mock_optimizer(mocker, **kwargs)
        seed_best_probs(program, probs_dict)
        return program


class TestProgram(BaseVariationalQuantumAlgorithmTest):
    """Test suite for VariationalQuantumAlgorithm core functionality."""

    def _create_sample_program(self, mocker, **kwargs):
        """Helper to create a SampleVQAProgram with common defaults."""
        if "optimizer" not in kwargs:
            kwargs["optimizer"] = self._create_mock_optimizer(mocker)
        if "backend" not in kwargs:
            kwargs["backend"] = self._make_backend(100)
        return SampleVQAProgram(10, 5.5, seed=1997, **kwargs)

    def test_correct_random_behavior(self, mocker):
        """Test that random number generation works correctly with seeds."""
        program = self._create_sample_program(mocker)

        assert (
            program._rng.bit_generator.state
            == np.random.default_rng(seed=1997).bit_generator.state
        )

        first_init = program._initialize_param_sets()[0]
        assert first_init.shape == (program.n_layers * program.n_params_per_layer,)

        second_init = program._initialize_param_sets()[0]

        np.testing.assert_raises(
            AssertionError, np.testing.assert_array_equal, first_init, second_init
        )

    def test_shot_distribution_threaded_to_measurement_stage(self, mocker):
        """Implementation detail: the program's measurement-stage factory forwards
        shot_distribution to MeasurementStage's constructor."""
        program = self._create_sample_program(
            mocker, shot_distribution="weighted_random"
        )

        assert program._make_measurement_stage()._shot_distribution == "weighted_random"

    def test_shot_distribution_callable_threaded_through(self, mocker):
        """Implementation detail: callable shot_distribution survives threading."""

        def custom(norms, total):
            return [total] + [0] * (len(norms) - 1)

        program = self._create_sample_program(mocker, shot_distribution=custom)

        assert program._make_measurement_stage()._shot_distribution is custom

    def test_program_rng_threaded_into_pipeline_env(self, mocker):
        """Spec: VariationalQuantumAlgorithm._build_pipeline_env populates
        env.rng from self._rng so weighted_random shot allocation is
        reproducible across runs of the same seeded program."""
        program = self._create_sample_program(
            mocker, shot_distribution="weighted_random"
        )
        env = program._build_pipeline_env(param_sets=np.zeros((1, 4)))
        assert env.rng is program._rng

    def test_build_pipeline_env_does_not_consume_rng(self, mocker):
        """Building an env is pure: with no param_sets it uses deterministic zeros,
        never an RNG draw, so it cannot shift the program or optimizer streams."""
        program = self._create_sample_program(mocker)
        rng_before = program._rng.bit_generator.state
        opt_before = program._optimizer_rng.bit_generator.state

        program._build_pipeline_env()  # no param_sets -> zeros placeholder

        assert program._rng.bit_generator.state == rng_before
        assert program._optimizer_rng.bit_generator.state == opt_before

    def test_optimizer_rng_is_isolated_from_program_rng(self, mocker):
        """The optimizer stream is spawned independently from the program RNG."""
        program = self._create_sample_program(mocker)
        assert program._optimizer_rng is not program._rng
        assert (
            program._optimizer_rng.bit_generator.state
            != program._rng.bit_generator.state
        )

    def test_evaluate_cost_param_sets_uses_initial_spec_seed(self, mocker):
        """Cost evaluation seeds from the ``_initial_spec`` hook, threads the param sets,
        and returns results sorted by param-set index."""
        program = self._create_sample_program(mocker)

        mocker.patch.object(program, "_initial_spec", return_value="hook_spec")
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult(
                {
                    (("param_set", 1),): [2.0],
                    (("param_set", 0),): [1.0],
                }
            ),
        )

        param_sets = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
        losses = program._evaluate_cost_param_sets(param_sets)

        # ``_execute(pipeline, initial_spec, **env_overrides)``: the seed comes
        # from the ``_initial_spec`` hook and the param sets ride the env overrides.
        assert execute.call_args.args[1] == "hook_spec"
        np.testing.assert_array_equal(
            execute.call_args.kwargs["param_sets"], param_sets
        )
        assert list(losses.items()) == [(0, 1.0), (1, 2.0)]

    def test_evaluate_cost_variances_threads_estimator_samples(self, mocker):
        program = self._create_sample_program(mocker)
        evaluate = mocker.patch.object(
            program,
            "evaluate",
            return_value=({0: [1.0], 1: [2.0]}, {0: 0.1, 1: 0.2}),
        )
        param_sets = np.zeros((2, 4))

        losses, variances = program._evaluate_cost_variances(
            param_sets, estimator_samples=[2, 8]
        )

        assert evaluate.call_args.kwargs["estimator_samples"] == [2, 8]
        assert evaluate.call_args.kwargs["return_variance"] is True
        assert losses == {0: 1.0, 1: 2.0}
        assert variances == pytest.approx({0: 0.1, 1: 0.2})

    def test_evaluate_routes_initial_spec_and_params_to_execute(self, mocker):
        """``evaluate`` itself (not only ``_evaluate_cost_param_sets``) wires the
        ``_initial_spec`` seed and param sets into the pipeline execution."""
        program = self._create_sample_program(mocker)
        mocker.patch.object(program, "_initial_spec", return_value="hook_spec")
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult({(("param_set", 0),): [1.0]}),
        )

        params = np.array([[0.1, 0.2, 0.3, 0.4]])
        program.evaluate(params, program.cost_preprocessor())

        assert execute.call_args.args[1] == "hook_spec"
        np.testing.assert_array_equal(execute.call_args.kwargs["param_sets"], params)

    def test_evaluate_shots_override_threads_to_execute(self, mocker):
        program = self._create_sample_program(mocker)
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult({(("param_set", 0),): [1.0]}),
        )

        program.evaluate(np.zeros((1, 4)), program.cost_preprocessor(), shots=512)

        assert execute.call_args.kwargs["shots_override"] == 512

    @pytest.mark.parametrize("estimator_samples", [1, 32])
    def test_evaluate_estimator_samples_threads_scalar_to_execute(
        self, mocker, estimator_samples
    ):
        program = self._create_sample_program(mocker)
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult({(("param_set", 0),): [1.0]}),
        )

        program.evaluate(
            np.zeros((1, 4)),
            program.cost_preprocessor(),
            estimator_samples=estimator_samples,
        )

        assert execute.call_args.kwargs["estimator_samples"] == (estimator_samples,)

    def test_evaluate_estimator_samples_threads_per_set_budgets(self, mocker):
        program = self._create_sample_program(mocker)
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult(
                {
                    (("param_set", 0),): [1.0],
                    (("param_set", 1),): [1.0],
                }
            ),
        )

        program.evaluate(
            np.zeros((2, 4)),
            program.cost_preprocessor(),
            estimator_samples=[1, 8],
        )

        assert execute.call_args.kwargs["estimator_samples"] == (1, 8)

    def test_evaluate_returns_estimator_sufficient_statistics(self, mocker):
        program = self._create_sample_program(mocker)
        mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult({(("param_set", 0),): [1.25]}),
        )
        program._last_cost_variance = {(("param_set", 0),): 0.125}

        estimates = program.evaluate_estimates(
            np.zeros((1, 4)),
            program.cost_preprocessor(),
            estimator_samples=8,
        )

        assert estimates == {
            0: CostEstimate(
                mean=1.25,
                variance_of_mean=0.125,
                single_shot_variance=1.0,
                samples_used=8,
            )
        }

    def test_evaluate_estimates_threads_params_backend_and_samples(self, mocker):
        program = self._create_sample_program(mocker)
        evaluate = mocker.patch.object(
            program,
            "evaluate",
            return_value=({0: [1.0], 1: [2.0]}, {0: 0.5, 1: 0.25}),
        )
        params = np.arange(8, dtype=float).reshape(2, 4)
        preprocessor = program.cost_preprocessor()

        estimates = program.evaluate_estimates(
            params, preprocessor, estimator_samples=[2, 8], backend=mocker.sentinel.b
        )

        (passed_params, passed_preprocessor), kwargs = evaluate.call_args
        np.testing.assert_array_equal(passed_params, params)
        assert passed_preprocessor is preprocessor
        assert kwargs == {
            "backend": mocker.sentinel.b,
            "estimator_samples": (2, 8),
            "return_variance": True,
        }
        assert [e.single_shot_variance for e in estimates.values()] == [1.0, 2.0]
        assert [e.samples_used for e in estimates.values()] == [2, 8]

    @pytest.mark.parametrize(
        ("estimator_samples", "message"),
        [
            (0, "estimator_samples must be positive."),
            (-1, "estimator_samples must be positive."),
            (
                1.5,
                "estimator_samples must be a positive integer or a sequence "
                "of positive integers.",
            ),
            (True, "estimator_samples must be a positive integer."),
            ([2, 0], "estimator_samples values must be positive integers."),
            ([2, -1], "estimator_samples values must be positive integers."),
            ([2, True], "estimator_samples values must be positive integers."),
        ],
    )
    def test_evaluate_rejects_non_positive_estimator_samples(
        self, mocker, estimator_samples, message
    ):
        program = self._create_sample_program(mocker)

        with pytest.raises(ValueError, match=exact_match(message)):
            program.evaluate(
                np.zeros((2, 4)),
                program.cost_preprocessor(),
                estimator_samples=estimator_samples,
            )

    def test_evaluate_rejects_wrong_number_of_estimator_samples(self, mocker):
        program = self._create_sample_program(mocker)

        with pytest.raises(
            ValueError,
            match=exact_match(
                "estimator_samples must contain one value per parameter set."
            ),
        ):
            program.evaluate(
                np.zeros((2, 4)),
                program.cost_preprocessor(),
                estimator_samples=[2],
            )

    def test_evaluate_rejects_shots_with_estimator_samples(self, mocker):
        program = self._create_sample_program(mocker)

        with pytest.raises(ValueError, match="mutually exclusive"):
            program.evaluate(
                np.zeros((1, 4)),
                program.cost_preprocessor(),
                shots=100,
                estimator_samples=8,
            )

    def test_evaluate_return_variance_returns_values_and_variances(self, mocker):
        program = self._create_sample_program(mocker)
        mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult({(("param_set", 0),): [0.5]}),
        )
        program._last_cost_variance = {(("param_set", 0),): 0.01}

        out = program.evaluate(
            np.zeros((1, 4)), program.cost_preprocessor(), return_variance=True
        )

        assert isinstance(out, tuple) and len(out) == 2
        values, variances = out
        assert values == {0: [0.5]}
        assert variances == {0: 0.01}

    def test_evaluate_by_branch_keeps_the_named_axes_apart(self, mocker):
        program = self._create_sample_program(mocker)
        execute = mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult(
                {
                    (("ham", 0), ("param_set", 1)): [0.9],
                    (("ham", 0), ("param_set", 0)): [0.5],
                    (("ham", 1), ("param_set", 0)): [0.7],
                }
            ),
        )

        out = program.evaluate_by_branch(
            np.zeros((2, 4)), program.cost_preprocessor(), ("ham",)
        )

        assert execute.call_args.kwargs["axes_to_preserve"] == ("ham",)
        assert out == {
            (("ham", 0),): {0: [0.5], 1: [0.9]},
            (("ham", 1),): {0: [0.7]},
        }

    def test_evaluate_by_branch_refuses_an_empty_pipeline_result(self, mocker):
        program = self._create_sample_program(mocker)
        mocker.patch.object(program, "_execute", return_value=PipelineResult({}))

        with pytest.raises(
            RuntimeError, match=exact_match("Pipeline returned no results.")
        ):
            program.evaluate_by_branch(
                np.zeros((1, 4)), program.cost_preprocessor(), ("ham",)
            )

    def test_evaluate_refuses_results_that_share_a_parameter_set(self, mocker):
        program = self._create_sample_program(mocker)
        mocker.patch.object(
            program,
            "_execute",
            return_value=PipelineResult(
                {
                    (("ham", 0), ("param_set", 0)): [0.5],
                    (("ham", 1), ("param_set", 0)): [0.7],
                }
            ),
        )

        with pytest.raises(ContractViolation, match="parameter set 0"):
            program.evaluate(np.zeros((1, 4)), program.cost_preprocessor())

    def test_build_preprocessor_pipeline_memoizes_per_cache_key(self, mocker):
        """A keyed preprocessor returns the cached pipeline (keyed by its
        ``cache_key``, not object identity), so a fresh but equal preprocessor
        hits and its forward cache survives across optimizer iterations."""
        program = self._create_sample_program(mocker)

        pipe_a = program._build_preprocessor_pipeline(program.cost_preprocessor())
        # A freshly-constructed cost preprocessor is a distinct object but shares
        # the "cost" cache key, so it must reuse the same pipeline.
        pipe_b = program._build_preprocessor_pipeline(program.cost_preprocessor())

        assert pipe_a is pipe_b
        assert "cost" in program._preprocessor_pipeline_cache

    def test_build_preprocessor_pipeline_does_not_cache_keyless_preprocessor(
        self, mocker
    ):
        """A preprocessor with ``cache_key=None`` (the metric estimators, whose
        transforms carry per-call state) is rebuilt every call and never retained,
        so a stale closure can never be replayed across iterations."""
        program = self._create_sample_program(mocker)
        preprocessor = CircuitPreprocessor("metric")  # cache_key defaults to None

        pipe_a = program._build_preprocessor_pipeline(preprocessor)
        pipe_b = program._build_preprocessor_pipeline(preprocessor)

        assert pipe_a is not pipe_b
        assert program._initial_spec() is program.cost_circuit
        assert not program._preprocessor_pipeline_cache


class TestParametersBehavior(BaseVariationalQuantumAlgorithmTest):
    """Test suite for parameters functionality."""

    def _setup_mock_optimizer_single_run(self, mocker, program, final_params):
        """Helper to set up a mock optimizer for a single optimization run."""
        mock_optimizer = self._create_mock_optimizer(
            mocker, n_param_sets=program.optimizer.n_param_sets
        )

        def mock_optimize_logic(cost_fn, initial_params, callback_fn, **kwargs):
            loss = cost_fn(final_params)
            result = OptimizeResult(x=final_params, fun=np.array([loss]))
            callback_fn(result)
            return _build_final_result(result)

        mock_optimizer.optimize.side_effect = mock_optimize_logic
        program.optimizer = mock_optimizer
        return mock_optimizer

    def test_run_validates_parameter_shape(self, mocker, mock_backend):
        """Test that run() validates explicit initial parameters."""
        invalid_params = np.array([[0.1, 0.2]])  # Wrong shape
        mock_optimizer = self._create_mock_optimizer(mocker, n_param_sets=1)
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            optimizer=mock_optimizer,
            backend=mock_backend,
        )
        # max_iterations=0 would emit a max_iterations-exhausted warning
        # before the shape check; bump it so the validation path runs first.
        program.max_iterations = 1

        with pytest.raises(ValueError, match="Initial parameters must have shape"):
            program.run(initial_params=invalid_params)

    def test_run_uses_explicit_initial_params(self, mocker):
        """Test that run() forwards explicit initial_params to the optimizer."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 1

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )

        custom_initial_params = np.array([[1.0, 2.0, 3.0, 4.0]])
        final_params = np.array([[0.5, 1.0, 1.5, 2.0]])
        mock_optimizer = self._setup_mock_optimizer_single_run(
            mocker, program, final_params
        )

        program.run(initial_params=custom_initial_params)

        assert mock_optimizer.optimize.called
        call_args = mock_optimizer.optimize.call_args
        np.testing.assert_array_equal(
            call_args.kwargs["initial_params"], custom_initial_params
        )

    def test_resuming_optimizer_takes_no_initial_params(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        mock_optimizer = self._setup_mock_optimizer_single_run(
            mocker, program, np.array([[0.5, 1.0, 1.5, 2.0]])
        )
        mock_optimizer.has_resume_state = True

        with pytest.raises(
            ValueError,
            match=exact_match(
                "initial_params cannot be provided when resuming from optimizer "
                "state. Load a fresh program instance or reset the optimizer first."
            ),
        ):
            program.run(initial_params=np.array([[1.0, 2.0, 3.0, 4.0]]))
        program.run()

        assert mock_optimizer.optimize.call_args.kwargs["initial_params"] is None

    def test_run_initializes_params_when_not_provided(self, mocker):
        """Test that run() generates fresh initial parameters when needed."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 1

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        mock_init = mocker.spy(program, "_initialize_param_sets")

        final_params = np.array([[0.5, 1.0, 1.5, 2.0]])
        self._setup_mock_optimizer_single_run(mocker, program, final_params)

        program.run()

        mock_init.assert_called_once()
        expected_shape = (
            program.optimizer.n_param_sets,
            program.n_layers * program.n_params_per_layer,
        )
        call_args = program.optimizer.optimize.call_args
        assert call_args.kwargs["initial_params"].shape == expected_shape

    @pytest.mark.parametrize(
        "n_param_sets,initial_params_shape",
        [
            (1, (1, 4)),  # Single parameter set
            (2, (2, 4)),  # Multiple parameter sets
        ],
    )
    def test_run_accepts_initial_params_for_multiple_shapes(
        self, mocker, mock_backend, n_param_sets, initial_params_shape
    ):
        """Test that run() accepts explicit initial_params with the expected shape."""
        custom_params = np.random.uniform(0, 2 * np.pi, initial_params_shape)
        mock_optimizer = self._create_mock_optimizer(mocker, n_param_sets=n_param_sets)
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            backend=mock_backend,
            optimizer=mock_optimizer,
        )

        program.max_iterations = 1

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )

        final_params = np.array([[0.5, 1.0, 1.5, 2.0]])
        self._setup_mock_optimizer_single_run(mocker, program, final_params)

        program.run(initial_params=custom_params)

        call_args = program.optimizer.optimize.call_args
        np.testing.assert_array_equal(call_args.kwargs["initial_params"], custom_params)

    def _create_three_set_program(self, mocker, backend):
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            backend=backend,
            optimizer=self._create_mock_optimizer(mocker, n_param_sets=3),
        )
        program.max_iterations = 1
        return program

    def test_run_spreads_one_initial_set_across_the_population(
        self, mocker, mock_backend
    ):
        program = self._create_three_set_program(mocker, mock_backend)
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_mock_optimizer_single_run(
            mocker, program, np.array([[0.5, 1.0, 1.5, 2.0]])
        )
        center = np.array([1.0, 2.0, 3.0, 4.0])

        program.run(initial_params=center)

        forwarded = program.optimizer.optimize.call_args.kwargs["initial_params"]
        assert forwarded.shape == (3, 4)
        np.testing.assert_array_equal(forwarded[0], center)
        assert not np.array_equal(forwarded[1], center)

    def test_run_rejects_one_initial_set_of_the_wrong_length(
        self, mocker, mock_backend
    ):
        program = self._create_three_set_program(mocker, mock_backend)

        with pytest.raises(
            ValueError,
            match=exact_match("Initial parameters must have shape (3, 4), got (2,)"),
        ):
            program.run(initial_params=np.array([0.1, 0.2]))


class TestOptimizerBehavior(BaseVariationalQuantumAlgorithmTest):
    """Test suite for optimizer initialization behavior."""

    def test_optimizer_required_raises_value_error(self, mock_backend):
        """Test that omitting optimizer raises ValueError."""
        with pytest.raises(
            ValueError,
            match="A VariationalQuantumAlgorithm requires an explicit optimizer",
        ):
            SampleVQAProgram(circ_count=1, run_time=0.1, backend=mock_backend)

    def test_optimizer_can_be_passed_via_kwargs(self, mocker, mock_backend):
        """Test that optimizer can be passed via kwargs."""
        custom_optimizer = self._create_mock_optimizer(mocker, n_param_sets=5)
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            backend=mock_backend,
            optimizer=custom_optimizer,
        )
        assert program.optimizer is custom_optimizer
        assert program.optimizer.n_param_sets == 5

    def test_unexpected_constructor_kwargs_raise(self, mocker, mock_backend):
        """Unknown constructor kwargs should fail fast instead of being ignored."""
        with pytest.raises(TypeError, match="Unexpected keyword argument\\(s\\): foo"):
            SampleVQAProgram(
                circ_count=1,
                run_time=0.1,
                backend=mock_backend,
                foo="bar",
            )


@pytest.mark.parametrize(
    "optimizer, loss, stop_reason, message",
    [
        (
            SPSAOptimizer(learning_rate=0.1),
            np.nan,
            StopReason.NON_FINITE,
            NO_FINITE_COST.format(nit=2),
        ),
        (
            MonteCarloOptimizer(),
            -0.5,
            None,
            "Optimisation terminated: reached max_iterations.",
        ),
    ],
    ids=["no-finite-cost", "budget-spent"],
)
@pytest.mark.filterwarnings("ignore:SPSAOptimizer appears to be diverging:UserWarning")
def test_run_reports_how_a_spent_budget_ended(
    mock_backend, mocker, optimizer, loss, stop_reason, message
):
    """A run that spends its iterations is unconverged; the program takes over the
    optimizer's reason when no cost was finite."""
    program = SampleVQAProgram(
        circ_count=1, run_time=0.1, backend=mock_backend, optimizer=optimizer, seed=7
    )
    mocker.patch.object(
        program,
        "_evaluate_cost_param_sets",
        side_effect=lambda params, **_: {
            i: loss for i in range(len(np.atleast_2d(params)))
        },
    )

    program.run(max_iterations=2, perform_final_computation=False)

    assert program.optimize_result.success is False
    assert program.stop_reason is stop_reason
    assert program.optimize_result.message == message
    assert "nit" not in program.optimize_result


def _record_cost_calls(mocker, optimizer):
    """The parameter sets, one 2-D array per call, that ``optimizer`` hands its
    cost function."""
    calls = []
    optimize = optimizer.optimize

    def optimize_recording(cost_fn, **kwargs):
        def record(params, **cost_kwargs):
            calls.append(np.atleast_2d(params))
            return cost_fn(params, **cost_kwargs)

        return optimize(record, **kwargs)

    mocker.patch.object(optimizer, "optimize", side_effect=optimize_recording)
    return calls


class TestRunIntegration(BaseVariationalQuantumAlgorithmTest):
    """Test suite for the integration of the run method's components."""

    def setup_mock_optimizer(self, program, mocker, side_effects):
        """Configures a mock optimizer that executes callbacks."""
        mock_optimizer = self._create_mock_optimizer(
            mocker, n_param_sets=program.optimizer.n_param_sets
        )

        def mock_optimize_logic(cost_fn, initial_params, callback_fn, **kwargs):
            last_result = None
            for params, _ in side_effects:
                # Call the actual cost function to trigger the patched evaluator
                actual_loss = cost_fn(params)
                result = OptimizeResult(x=params, fun=actual_loss)
                callback_fn(result)
                last_result = result
            return _build_final_result(last_result)

        mock_optimizer.optimize.side_effect = mock_optimize_logic
        program.optimizer = mock_optimizer

    def test_run_uses_one_direct_session_and_emits_typed_progress(
        self, mocker, recording_direct_sessions
    ):
        """A standalone run owns one session and starts visible iterations at one."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 1
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        params = np.array([[0.1, 0.2, 0.3, 0.4]])
        self.setup_mock_optimizer(program, mocker, [(params, -0.5)])

        program.run(perform_final_computation=False)

        (session,) = recording_direct_sessions
        emitted = session.emitted
        assert (
            ShowEvent(
                progress_key=program._progress_key,
                message="Iteration #1: Optimising",
            )
            in emitted
        )
        assert (
            AdvanceEvent(
                progress_key=program._progress_key,
                loss=-0.5,
            )
            in emitted
        )
        assert (
            FinishEvent(
                progress_key=program._progress_key,
                status=TerminalStatus.SUCCESS,
                detail="Finished successfully!",
            )
            in emitted
        )

    def test_run_rejects_a_keyword_no_layer_consumes(self, mocker):
        """``run()`` forwards ``**kwargs`` through several layers, each popping what
        it consumes, so a leftover is claimed by nobody — silently discarded before,
        with the run proceeding anyway."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 1
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            program.run(bogus_kwarg=True)

    def test_run_points_a_dry_run_flag_at_the_dry_run_method(self, mocker):
        """A flag on the action is the near-universal convention, so
        ``run(dry_run=True)`` is the reflex to catch: ignoring it would execute the
        very run the caller was avoiding."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 1
        with pytest.raises(TypeError, match=r"program\.dry_run\(\)"):
            program.run(dry_run=True)
        assert program.total_circuit_count == 0

    def test_run_still_accepts_the_keyword_it_pops(self, mocker):
        """``max_iterations`` is consumed out of ``**kwargs`` rather than named, so
        the guard has to see the pop, not the signature."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        program.run(max_iterations=1, perform_final_computation=False)
        assert program.max_iterations == 1

    def test_max_iterations_is_a_total_across_runs(self, mocker):
        """``max_iterations`` caps the program, not the call.

        Only the program knows what it has already spent — the stateless optimizers
        keep the iterate in a local and cannot know at all — so ``run()`` subtracts
        and hands each optimizer the remainder. Before, a repeat ``run()`` spent
        ``max_iterations`` again on SPSA and scipy while doing nothing on the
        population optimizers.
        """
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        spy = mocker.spy(program.optimizer, "optimize")

        program.run(max_iterations=2, perform_final_computation=False)
        assert spy.call_args.kwargs["max_iterations"] == 2

        program.current_iteration = 2
        program.run(max_iterations=5, perform_final_computation=False)
        assert spy.call_args.kwargs["max_iterations"] == 3, "only the remainder"

    def test_a_program_at_its_limit_runs_nothing(self, mocker):
        """Reaching the limit makes ``run()`` a no-op rather than a second batch, so
        a finished program cannot be re-run into more circuits by accident."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        spy = mocker.spy(program.optimizer, "optimize")
        program.max_iterations = 2
        program.current_iteration = 2

        with pytest.warns(UserWarning, match="call sample_solution"):
            program.run(perform_final_computation=False)

        spy.assert_not_called()
        assert program.total_circuit_count == 0

    def test_run_successful_completion_and_state_tracking(self, mocker):
        """
        Tests that the run method correctly calls the cost function, tracks the best
        loss and parameters via its callback, and sets the final state correctly.
        """
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 3

        mock_run_circuits = mocker.patch.object(program, "_evaluate_cost_param_sets")
        mock_run_circuits.side_effect = [{0: -0.8}, {0: -0.5}, {0: -0.9}]

        curr_params1 = np.array([[0.1, 0.2, 0.3, 0.4]])
        curr_params2 = np.array([[0.5, 0.6, 0.7, 0.8]])
        curr_params3 = np.array([[0.9, 1.0, 1.1, 1.2]])

        self.setup_mock_optimizer(
            program,
            mocker,
            [(curr_params1, -0.8), (curr_params2, -0.5), (curr_params3, -0.9)],
        )

        program.run()

        # Assertions
        assert program.best_loss == -0.9
        np.testing.assert_allclose(program.best_params, curr_params3.flatten())
        np.testing.assert_allclose(program.final_params, curr_params3.flatten())
        assert len(program.losses_history) == 3
        assert program.losses_history[0]["0"] == -0.8
        assert program.losses_history[2]["0"] == -0.9
        assert len(program.param_history()) == 3
        np.testing.assert_allclose(program.param_history()[0], curr_params1)
        np.testing.assert_allclose(program.param_history()[2], curr_params3)
        best_only = program.param_history(mode="best_per_iteration")
        assert len(best_only) == 3
        np.testing.assert_allclose(best_only[0], curr_params1)
        np.testing.assert_allclose(best_only[2], curr_params3)
        assert mock_run_circuits.call_count == 3

    def test_param_history_best_per_iteration_multi_member(self, mocker):
        """best_per_iteration picks the population row with minimum loss each step."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.optimizer.n_param_sets = 2
        program.max_iterations = 2

        mock_run_circuits = mocker.patch.object(program, "_evaluate_cost_param_sets")
        mock_run_circuits.side_effect = [
            {0: 0.0, 1: -1.0},
            {0: -2.0, 1: 0.0},
        ]

        row0 = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        row1 = np.array([[2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]])
        self.setup_mock_optimizer(
            program,
            mocker,
            [(row0, None), (row1, None)],
        )

        program.run()

        best = program.param_history(mode="best_per_iteration")
        assert len(best) == 2
        np.testing.assert_allclose(best[0], [[1.0, 1.0, 1.0, 1.0]])
        np.testing.assert_allclose(best[1], [[2.0, 2.0, 2.0, 2.0]])
        full = program.param_history(mode="all_evaluated")
        np.testing.assert_allclose(full[0], row0)
        np.testing.assert_allclose(full[1], row1)
        np.testing.assert_array_equal(program.param_history(), full)

    def test_run_method_cancellation_handling(self, mocker):
        """Cancellation now halts the script at ``run()``: ``ExecutionCancelledError``
        re-raises after the partial ``optimize_result`` is recorded, so any
        downstream aggregate that depended on the return value never sees an
        empty/half-set state."""
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1
        program.optimizer.optimize.side_effect = ExecutionCancelledError(
            "Cancellation requested"
        )

        with pytest.raises(ExecutionCancelledError, match="Cancelled by user"):
            program.run()

        # The bookkeeping side-effects (totals, the recorded partial result)
        # still happen — only the return is replaced by the raise.
        assert program.optimize_result is not None
        assert program.optimize_result.success is False
        assert program.optimize_result.message == "Cancelled by user"

    def test_a_ctrl_c_cancels_its_operation_and_not_the_next(
        self, mock_backend, default_optimizer
    ):
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        with open_run_scope(program._progress_key, "interrupted", None):
            press_ctrl_c()
            with pytest.raises(ExecutionCancelledError):
                program.run(max_iterations=1)

        program.run(max_iterations=1)

        assert program.optimize_result.message == (
            "Optimisation terminated: reached max_iterations."
        )

    def test_run_method_keyboard_interrupt_propagates_as_hard_abort(self, mocker):
        """A KeyboardInterrupt escaping the optimizer (e.g. the documented
        second-press hard-abort path, or a host with its own SIGINT handler)
        must propagate unchanged. VQA only translates the cooperative
        ExecutionCancelledError; KeyboardInterrupt is the user's request to
        bypass graceful shutdown."""
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1
        program.optimizer.optimize.side_effect = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            program.run()

    def _setup_program_for_final_computation_test(self, mocker):
        """Helper to set up program with mocks for final computation tests."""
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        mock_final_computation = mocker.spy(program, "sample_solution")

        final_params = np.array([[0.1, 0.2, 0.3, 0.4]])
        final_loss = -0.5
        self.setup_mock_optimizer(program, mocker, [(final_params, final_loss)])

        return program, mock_final_computation

    @pytest.mark.parametrize(
        "perform_final_computation,should_call",
        [
            (None, True),  # Default (None means use default)
            (True, True),
            (False, False),
        ],
    )
    def test_run_perform_final_computation(
        self, mocker, perform_final_computation, should_call
    ):
        """Test that sample_solution is called/not called based on the run() flag."""
        program, mock_final_computation = (
            self._setup_program_for_final_computation_test(mocker)
        )

        if perform_final_computation is None:
            program.run()
        else:
            program.run(perform_final_computation=perform_final_computation)

        if should_call:
            mock_final_computation.assert_called_once()
        else:
            mock_final_computation.assert_not_called()

    @pytest.mark.parametrize(
        "losses_history,expected_min_losses",
        [
            (
                [{0: -0.8}, {0: -0.5}, {0: -0.9}],
                [-0.8, -0.5, -0.9],
            ),  # Single parameter set per iteration
            (
                [
                    {0: -0.8, 1: -0.6, 2: -0.9},  # min is -0.9
                    {0: -0.5, 1: -0.3},  # min is -0.5
                    {0: -0.9, 1: -0.7, 2: -0.4},  # min is -0.9
                ],
                [-0.9, -0.5, -0.9],
            ),  # Multiple parameter sets per iteration
        ],
    )
    def test_min_losses_per_iteration(
        self, mocker, losses_history, expected_min_losses
    ):
        """Test min_losses_per_iteration returns correct minimum losses."""
        program = self._create_program_with_mock_optimizer(mocker)
        program._losses_history = losses_history

        min_losses = program.min_losses_per_iteration

        assert isinstance(min_losses, list)
        assert len(min_losses) == len(expected_min_losses)
        assert min_losses == expected_min_losses

    def test_min_losses_per_iteration_returns_copy(self, mocker):
        """Test that min_losses_per_iteration returns a new list each time."""
        program = self._create_program_with_mock_optimizer(mocker)
        program._losses_history = [
            {0: -0.8},
            {0: -0.5},
        ]

        min_losses1 = program.min_losses_per_iteration
        min_losses2 = program.min_losses_per_iteration

        # Should return new lists (not the same object)
        assert min_losses1 == min_losses2
        assert min_losses1 is not min_losses2

    @staticmethod
    def _set_history(program, losses_per_iteration):
        """Row ``j`` of iteration ``i`` is ``[2j + 10i, 2j + 10i + 1]``."""
        program._losses_history = [
            {str(j): loss for j, loss in enumerate(losses)}
            for losses in losses_per_iteration
        ]
        program._param_history = [
            10.0 * i + np.arange(2.0 * len(losses)).reshape(len(losses), 2)
            for i, losses in enumerate(losses_per_iteration)
        ]

    @pytest.mark.parametrize(
        "losses, expected_row",
        [
            ([np.nan, 1.0, 0.5], 2),
            ([1.0, np.nan, 0.5], 2),
            ([-np.inf, 1.0], 1),
            ([np.inf, 2.0], 1),
            ([0.5, 0.5, 1.0], 0),
        ],
        ids=[
            "leading-nan",
            "middle-nan",
            "neg-inf-excluded",
            "pos-inf-excluded",
            "tie-takes-first",
        ],
    )
    def test_history_views_pick_the_smallest_finite_loss(
        self, mocker, losses, expected_row
    ):
        program = self._create_program_with_mock_optimizer(mocker)
        self._set_history(program, [losses])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            best = program.param_history(mode="best_per_iteration")
            mins = program.min_losses_per_iteration

        np.testing.assert_array_equal(
            best[0], program._param_history[0][[expected_row]]
        )
        assert mins == [losses[expected_row]]

    @pytest.mark.parametrize(
        "losses",
        [
            [np.nan, np.nan],
            [np.inf, np.nan],
            [np.nan, np.inf],
            [np.inf, np.inf],
        ],
        ids=["all-nan", "inf-nan", "nan-inf", "all-inf"],
    )
    def test_iteration_without_finite_loss_warns_and_falls_back(self, mocker, losses):
        program = self._create_program_with_mock_optimizer(mocker)
        self._set_history(program, [[0.2, 0.1], losses, [0.3, 0.4]])
        warning = r"1 iteration\(s\) had no finite loss \(losses_history indices 1\)"

        with pytest.warns(UserWarning, match=warning) as record:
            best = program.param_history(mode="best_per_iteration")
        assert len(record) == 1
        for iteration, row in enumerate([1, 0, 0]):
            np.testing.assert_array_equal(
                best[iteration], program._param_history[iteration][[row]]
            )

        with pytest.warns(UserWarning, match=warning) as record:
            mins = program.min_losses_per_iteration
        assert len(record) == 1
        assert mins == [0.1, np.inf, 0.3]
        assert len(best) == len(mins) == len(program.losses_history)

    def test_non_finite_warning_names_each_iteration_and_points_at_the_caller(
        self, mocker
    ):
        program = self._create_program_with_mock_optimizer(mocker)
        self._set_history(program, [[np.nan], [1.0], [np.inf]])
        warning = r"2 iteration\(s\).*indices 0, 2"

        with pytest.warns(UserWarning, match=warning) as record:
            program.param_history(mode="best_per_iteration")
        assert len(record) == 1
        assert record[0].filename == __file__

        with pytest.warns(UserWarning, match=warning) as record:
            program.min_losses_per_iteration
        assert len(record) == 1
        assert record[0].filename == __file__

    def test_non_finite_warning_truncates_long_index_lists(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        self._set_history(program, [[np.nan]] * 12)

        with pytest.warns(
            UserWarning,
            match=r"12 iteration\(s\).*indices 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, \.\.\.\)",
        ):
            program.min_losses_per_iteration

    def test_grid_search_with_no_finite_loss_keeps_its_history(self, mocker):
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=self._make_backend(1000),
            optimizer=GridSearchOptimizer(param_grid=np.zeros((2, 4))),
        )
        program.max_iterations = 1
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: np.nan, 1: np.nan}
        )

        program.run(perform_final_computation=False)

        assert program.optimize_result.success is False
        np.testing.assert_array_equal(program.optimize_result.x, np.zeros(4))
        assert program.optimize_result.fun == np.inf
        assert len(program.losses_history) == 1
        with pytest.warns(
            UserWarning, match="best_loss is inf: no finite loss was recorded"
        ) as record:
            assert program.best_loss == np.inf
        assert len(record) == 1
        assert record[0].filename == __file__

    def test_nfev_counts_every_member_of_a_population(self, default_test_simulator):
        program = metric_compatible_vqe(
            default_test_simulator,
            MonteCarloOptimizer(population_size=4, n_best_sets=1),
        )

        program.run(max_iterations=3, perform_final_computation=False)

        result = program.optimize_result
        assert (result.nfev, result.njev, result.gradient_method) == (12, 0, None)
        assert result.x.shape == (program.n_params,)
        assert type(result.fun) is float

    def test_nfev_counts_each_cost_evaluation_of_a_scipy_method(
        self, mocker, default_test_simulator
    ):
        optimizer = ScipyOptimizer(ScipyMethod.COBYLA)
        calls = _record_cost_calls(mocker, optimizer)
        program = metric_compatible_vqe(default_test_simulator, optimizer)

        program.run(max_iterations=3, perform_final_computation=False)

        assert program.optimize_result.nfev == sum(map(len, calls)) > 0

    def test_min_losses_per_iteration_returns_python_floats(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        self._set_history(program, [[np.float32(0.5), np.float64(0.25)]])

        assert [type(loss) for loss in program.min_losses_per_iteration] == [float]

    def test_best_probs_returns_copy(self, mocker):
        """Test that best_probs returns a copy, not a reference."""
        program = self._setup_program_with_probs(mocker, {"00": 0.5, "01": 0.5})

        result = program.best_probs
        # best_probs returns a shallow copy of the nested structure
        # Modifying the outer dict keys doesn't affect original
        original_keys = list(program._results["best_probs"].keys())
        result["new_tag"] = {"11": 1.0}  # Add new key to returned dict

        # Original keys should be unchanged
        assert list(program._results["best_probs"].keys()) == original_keys
        # But modifying nested dicts will affect original (shallow copy)
        # So we test that the outer dict is copied, not the inner dicts
        assert "new_tag" not in program._results["best_probs"]


class TestCheckpointing:
    """Tests for VariationalQuantumAlgorithm checkpointing functionality."""

    @pytest.mark.parametrize(
        "mutate, detail",
        [
            (lambda state: state.pop("param_history"), "Field required"),
            (lambda state: state.update(param_history=None), "valid array"),
            (lambda state: state["param_history"].pop(), "one entry per iteration"),
            (lambda state: state.pop("optimizer_type"), "Field required"),
        ],
        ids=[
            "missing_param_history",
            "null_param_history",
            "history_length_mismatch",
            "completion_state",
        ],
    )
    def test_load_state_rejects_an_invalid_iteration_checkpoint(
        self, sample_program, mock_backend, tmp_path, mutate, detail
    ):
        sample_program._losses_history = [{"0": 0.5}]
        sample_program._param_history = [np.array([[0.1, 0.2, 0.3, 0.4]])]
        state = json.loads(
            VQAIterationCheckpoint.from_program(sample_program).model_dump_json()
        )
        mutate(state)
        checkpoint = tmp_path / "checkpoint_001"
        checkpoint.mkdir()
        (checkpoint / "optimizer_state.json").write_text("{}")
        (checkpoint / "program_state.json").write_text(json.dumps(state))

        with pytest.raises(CheckpointCorruptedError) as exc_info:
            SampleVQAProgram.load_state(
                tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
            )
        assert detail in exc_info.value.details

    def test_restore_accepts_a_checkpoint_without_best_params(
        self, sample_program, mock_backend, default_optimizer
    ):
        checkpoint = VQACheckpoint.from_program(sample_program)
        target = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )

        checkpoint.restore(target)

        assert target._best_params.size == 0

    @pytest.fixture
    def sample_program(self, mock_backend, default_optimizer):
        """Create a sample program for testing."""
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        # The mock optimizer controls iteration count; set max_iterations high
        # enough that ``run()``'s default check doesn't short-circuit with a
        # "max_iterations <= current_iteration" warning.
        program.max_iterations = 10
        return program

    def _setup_optimizer_state(self, program, iteration: int = 1):
        """Helper to set optimizer state for testing.

        Sets up internal state so that save_state() can be called without errors.
        Note: This assumes MonteCarloOptimizer since SampleVQAProgram defaults to it.
        """
        program.optimizer._import_state(
            MonteCarloState(
                config=program.optimizer.get_config(),
                curr_iteration=iteration,
                population=np.zeros((10, 4)),
                evaluated_population=np.zeros((10, 4)),
                losses=np.zeros(10),
                rng_state=np.random.default_rng().bit_generator.state,
                best_params=None,
                best_loss=None,
            )
        )

    def _create_mock_optimize(
        self, program, n_iterations: int = 1, result_x=None, result_fun=None
    ):
        """Helper to create a mock optimize function.

        Args:
            program: The program instance (for optimizer state setup)
            n_iterations: Number of iterations to simulate
            result_x: Optional custom x values for OptimizeResult
            result_fun: Optional custom fun values for OptimizeResult
        """

        def mock_optimize(**kwargs):
            self._setup_optimizer_state(program, iteration=n_iterations)
            callback = kwargs.get("callback_fn")
            if callback:
                if n_iterations > 1:
                    # Simulate multiple iterations
                    for i in range(n_iterations):
                        x = (
                            result_x
                            if result_x is not None
                            else np.array([[0.1, 0.2, 0.3, 0.4]])
                        )
                        fun = (
                            result_fun if result_fun is not None else np.array([0.123])
                        )
                        res = OptimizeResult(x=x, fun=fun, nit=i + 1)
                        callback(res)
                else:
                    # Single iteration
                    x = result_x if result_x is not None else np.zeros((1, 4))
                    fun = result_fun if result_fun is not None else np.array([0.5])
                    res = OptimizeResult(x=x, fun=fun, nit=1)
                    callback(res)

            # Return final result
            final_x = result_x if result_x is not None else np.zeros(4)
            final_fun = result_fun if result_fun is not None else 0.5
            return _build_final_result(OptimizeResult(x=final_x, fun=final_fun))

        return mock_optimize

    def test_save_state_creates_files(self, sample_program, tmp_path, mocker):
        """Test that save_state() creates the expected files."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)

        checkpoint_dir = tmp_path / "checkpoint"
        sample_program.save_state(CheckpointConfig(checkpoint_dir=checkpoint_dir))

        # Files should be in the per-iteration subdirectory
        assert (
            tmp_path / "checkpoint" / "checkpoint_001" / "program_state.json"
        ).exists()
        assert (
            tmp_path / "checkpoint" / "checkpoint_001" / "optimizer_state.json"
        ).exists()

    def test_save_state_serializes_populated_best_probs(self, sample_program, mocker):
        # Regression: best_probs is dict[int, dict[str, float]] (a param-set
        # index to its bitstring distribution), nested rather than flat.
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)
        sample_program._results["best_probs"] = {0: {"01": 0.5, "10": 0.5}}

        state = VQAIterationCheckpoint.from_program(sample_program)

        assert state.subclass_state.data["best_probs"] == {0: {"01": 0.5, "10": 0.5}}

    def test_save_state_auto_generates_directory(
        self, sample_program, tmp_path, mocker
    ):
        """Test that save_state() generates a directory name if none provided."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)

        # Change working directory to tmp_path so we don't pollute the repo
        with pytest.MonkeyPatch.context() as m:
            m.chdir(tmp_path)
            path = sample_program.save_state(CheckpointConfig.with_timestamped_dir())
            assert "checkpoint_" in str(path)
            # Path should point to the subdirectory
            assert path.exists()
            assert path.name.startswith("checkpoint_")

    def test_save_load_round_trip(self, sample_program, tmp_path, mocker):
        """Test saving and loading restores state."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(
                sample_program,
                n_iterations=5,
                result_x=np.array([[0.1, 0.2, 0.3, 0.4]]),
                result_fun=np.array([0.123]),
            )
        )
        sample_program.run(max_iterations=5)

        checkpoint_dir = tmp_path / "checkpoint"
        sample_program.save_state(CheckpointConfig(checkpoint_dir=checkpoint_dir))

        # Load state
        # We need to provide required init args: circ_count, run_time
        loaded_program = SampleVQAProgram.load_state(
            checkpoint_dir, backend=sample_program.backend, circ_count=0, run_time=0.0
        )

        assert loaded_program.current_iteration == 5
        assert loaded_program._best_loss == 0.123
        assert isinstance(loaded_program.optimizer, MonteCarloOptimizer)
        assert len(loaded_program._param_history) == 5
        np.testing.assert_allclose(
            loaded_program._param_history[0],
            [[0.1, 0.2, 0.3, 0.4]],
        )

    def test_restore_state_applies_checkpoint_to_existing_program(
        self, sample_program, mock_backend, default_optimizer, tmp_path, mocker
    ):
        """Ensembles can restore a program they have already reconstructed."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(
                sample_program,
                n_iterations=3,
                result_x=np.array([[0.1, 0.2, 0.3, 0.4]]),
                result_fun=np.array([0.123]),
            )
        )
        sample_program.run(max_iterations=3, perform_final_computation=False)
        sample_program.save_state(CheckpointConfig(checkpoint_dir=tmp_path))

        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )

        restored = restore_iteration_checkpoint(fresh, tmp_path)

        assert restored is fresh
        assert fresh.current_iteration == 3
        assert fresh._best_loss == 0.123
        assert isinstance(fresh.optimizer, MonteCarloOptimizer)
        assert fresh.optimizer is not default_optimizer, "the loaded one is installed"
        np.testing.assert_allclose(fresh._best_params, [0.1, 0.2, 0.3, 0.4])

    def test_restore_state_rolls_back_when_subclass_restore_fails(
        self, sample_program, mock_backend, default_optimizer, tmp_path, mocker
    ):
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program)
        )
        sample_program.run(max_iterations=1, perform_final_computation=False)
        sample_program.save_state(CheckpointConfig(checkpoint_dir=tmp_path))
        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        original_optimizer = fresh.optimizer
        fresh.current_iteration = 7
        fresh.max_iterations = 11
        fresh.checkpointed_value = "fresh"
        fresh._preprocessor_pipeline_cache["sentinel"] = object()

        def fail_after_mutation(state):
            fresh.checkpointed_value = "mutated"
            fresh._preprocessor_pipeline_cache.clear()
            raise ValueError("stale subclass state")

        mocker.patch.object(fresh, "_load_subclass_state", fail_after_mutation)

        with pytest.raises(ValueError, match="stale subclass state"):
            restore_iteration_checkpoint(fresh, tmp_path)

        assert fresh.current_iteration == 7
        assert fresh.max_iterations == 11
        assert fresh.checkpointed_value == "fresh"
        assert "sentinel" in fresh._preprocessor_pipeline_cache
        assert fresh.optimizer is original_optimizer

    def test_restore_state_rejects_a_different_program_type(
        self, sample_program, mock_backend, default_optimizer, tmp_path, mocker
    ):
        """A manifest/path mix-up cannot silently mutate the wrong program."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1, perform_final_computation=False)
        checkpoint = sample_program.save_state(
            CheckpointConfig(checkpoint_dir=tmp_path)
        )
        state_file = checkpoint / "program_state.json"
        state = json.loads(state_file.read_text())
        state["program_type"] = "SomeOtherProgram"
        state_file.write_text(json.dumps(state))

        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )

        with pytest.raises(ValueError, match="SomeOtherProgram"):
            restore_iteration_checkpoint(fresh, tmp_path)

        assert fresh.current_iteration == 0
        assert fresh.optimizer is default_optimizer

    def test_vqa_checkpoint_restore_applies_fields_onto_fresh_program(
        self, sample_program, mock_backend, default_optimizer, mocker
    ):
        """VQACheckpoint.restore() writes every mapped attribute back onto a fresh
        program (in-memory, no disk): scalars, numpy-coerced params, the ndarray
        _param_history, the nested _best_probs, and the RNG bit-generator state."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(
                sample_program,
                n_iterations=3,
                result_x=np.array([[0.1, 0.2, 0.3, 0.4]]),
                result_fun=np.array([0.123]),
            )
        )
        sample_program.run(max_iterations=3)
        sample_program._results["best_probs"] = {0: {"0101": 1.0}}
        state = VQAIterationCheckpoint.from_program(sample_program)

        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        state.restore(fresh)

        assert fresh.current_iteration == 3
        assert fresh._best_loss == 0.123
        assert fresh._total_circuit_count == sample_program._total_circuit_count
        assert fresh._results["best_probs"] == {0: {"0101": 1.0}}
        # params restored as numpy, not lists; _param_history blocks are ndarrays.
        np.testing.assert_allclose(fresh._best_params, [0.1, 0.2, 0.3, 0.4])
        assert isinstance(fresh._best_params, np.ndarray)
        assert all(isinstance(block, np.ndarray) for block in fresh._param_history)
        assert fresh._param_history[0].dtype == np.float64
        # RNG bit-generator state round-trips so resumed runs are reproducible.
        assert fresh._rng.bit_generator.state == sample_program._rng.bit_generator.state

    def test_completed_state_round_trips_without_optimizer_checkpointing(
        self, mock_backend, tmp_path
    ):
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            seed=17,
        )
        program.current_iteration = 2
        program.max_iterations = 4
        program._losses_history = [{"0": 0.5}, {"0": 0.25}]
        program._param_history = [
            np.array([[0.1, 0.2, 0.3, 0.4]]),
            np.array([[0.4, 0.3, 0.2, 0.1]]),
        ]
        program._best_loss = 0.25
        program._best_params = np.array([0.4, 0.3, 0.2, 0.1])
        program._final_params = np.array([0.4, 0.3, 0.2, 0.1])
        program._results["best_probs"] = {0: {"01": 0.75, "10": 0.25}}
        program._stop_reason = StopReason.PATIENCE_EXCEEDED
        program._total_circuit_count = 12
        program._total_run_time = 1.5
        program.checkpointed_value = "terminal"
        program._rng.random()

        checkpoint = program._make_checkpoint(tmp_path)
        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            seed=17,
        )
        fresh._restore_checkpoint(checkpoint.model_dump_json(), tmp_path)

        assert type(checkpoint) is VQACheckpoint
        assert fresh.current_iteration == 2
        assert fresh.max_iterations == 4
        assert fresh._losses_history == program._losses_history
        assert fresh._best_loss == 0.25
        assert fresh._results["best_probs"] == program._results["best_probs"]
        assert fresh._stop_reason is StopReason.PATIENCE_EXCEEDED
        assert fresh._total_circuit_count == 12
        assert fresh._total_run_time == 1.5
        assert fresh.checkpointed_value == "terminal"
        assert fresh._rng.bit_generator.state == program._rng.bit_generator.state
        np.testing.assert_allclose(fresh._best_params, program._best_params)
        np.testing.assert_allclose(fresh._final_params, program._final_params)
        assert all(isinstance(block, np.ndarray) for block in fresh._param_history)

    def test_completed_restore_rejects_an_iterative_vqa_checkpoint(
        self, sample_program, tmp_path
    ):
        sample_program._best_loss = 0.0
        checkpoint = VQAIterationCheckpoint.from_program(sample_program)

        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            sample_program._restore_checkpoint(checkpoint.model_dump_json(), tmp_path)

    def test_completed_state_restore_rolls_back_when_subclass_restore_fails(
        self, sample_program, mock_backend, default_optimizer, tmp_path, mocker
    ):
        sample_program.checkpointed_value = "checkpoint"
        sample_program._best_loss = 0.0
        checkpoint = sample_program._make_checkpoint(tmp_path)
        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        fresh.current_iteration = 7
        fresh.max_iterations = 11
        fresh.checkpointed_value = "fresh"
        fresh._preprocessor_pipeline_cache["sentinel"] = object()

        def fail_after_mutation(state):
            fresh.checkpointed_value = "mutated"
            fresh._preprocessor_pipeline_cache.clear()
            raise ValueError("stale completed state")

        mocker.patch.object(fresh, "_load_subclass_state", fail_after_mutation)

        with pytest.raises(ValueError, match="stale completed state"):
            fresh._restore_checkpoint(checkpoint.model_dump_json(), tmp_path)

        assert fresh.current_iteration == 7
        assert fresh.max_iterations == 11
        assert fresh.checkpointed_value == "fresh"
        assert "sentinel" in fresh._preprocessor_pipeline_cache

    def test_grid_search_checkpoint_round_trips(self, mock_backend, tmp_path):
        """A CheckpointableOptimizer's checkpoint can be loaded back."""
        grid = np.linspace(0.0, 1.0, 12).reshape(3, 4)
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=GridSearchOptimizer(param_grid=grid),
        )
        program.max_iterations = 1
        program.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
            perform_final_computation=False,
        )

        loaded = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )

        assert isinstance(loaded.optimizer, GridSearchOptimizer)
        np.testing.assert_allclose(loaded.optimizer._param_grid, grid)
        assert loaded.current_iteration == program.current_iteration

    def test_load_state_rejects_uncheckpointable_optimizer(
        self, mock_backend, tmp_path
    ):
        """An unknown optimizer type names the ones that can be loaded."""
        checkpoint = tmp_path / "checkpoint_001"
        checkpoint.mkdir()
        (checkpoint / "optimizer_state.json").write_text("{}")
        (checkpoint / "program_state.json").write_text(
            json.dumps(
                {
                    "program_type": "SampleVQAProgram",
                    "current_iteration": 1,
                    "max_iterations": 1,
                    "losses_history": [],
                    "param_history": [],
                    "best_loss": 0.0,
                    "total_circuit_count": 0,
                    "total_run_time": 0.0,
                    "seed": None,
                    "grouping_strategy": None,
                    "optimizer_type": "ScipyOptimizer",
                    "subclass_state": {"data": {}},
                    "rng_state": {},
                    "cost_hamiltonian_fingerprint": "",
                }
            )
        )

        with pytest.raises(ValueError, match="Checkpoints can be loaded for"):
            SampleVQAProgram.load_state(
                tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
            )

    def _save_one_iteration(self, program, checkpoint_dir, mocker):
        program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(program, n_iterations=1)
        )
        program.run(max_iterations=1, perform_final_computation=False)
        program.save_state(CheckpointConfig(checkpoint_dir=checkpoint_dir))

    def test_load_restores_the_rng(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        self._save_one_iteration(sample_program, tmp_path, mocker)

        loaded = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )

        assert loaded._rng.random() == sample_program._rng.random()

    @pytest.mark.parametrize("argument", ["optimizer", "max_iterations"])
    def test_load_rejects_arguments_the_checkpoint_restores(
        self, sample_program, tmp_path, mocker, mock_backend, argument
    ):
        self._save_one_iteration(sample_program, tmp_path, mocker)

        with pytest.raises(TypeError, match=f"restores {argument}"):
            SampleVQAProgram.load_state(
                tmp_path,
                backend=mock_backend,
                circ_count=0,
                run_time=0.0,
                **{argument: mocker.sentinel.value},
            )

    @pytest.mark.parametrize(
        "attribute, value, match",
        [
            (
                "_serialized_cost_hamiltonian_fingerprint",
                "another",
                "different cost Hamiltonian",
            ),
            ("_serialized_ansatz_type", "OtherAnsatz", "written with ansatz None"),
        ],
        ids=["cost-hamiltonian", "ansatz"],
    )
    def test_load_rejects_a_differently_constructed_program(
        self, sample_program, tmp_path, mocker, mock_backend, attribute, value, match
    ):
        self._save_one_iteration(sample_program, tmp_path, mocker)
        mocker.patch.object(
            SampleVQAProgram,
            attribute,
            new_callable=mocker.PropertyMock,
            return_value=value,
        )

        with pytest.raises(ValueError, match=match):
            SampleVQAProgram.load_state(
                tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
            )

    def test_fingerprint_ignores_numerical_noise_in_the_coefficients(
        self, sample_program
    ):
        fingerprint = sample_program._serialized_cost_hamiltonian_fingerprint
        hamiltonian = sample_program.cost_hamiltonian
        sample_program.cost_hamiltonian = SparsePauliOp(
            hamiltonian.paulis, hamiltonian.coeffs + 1e-9
        )

        assert sample_program._serialized_cost_hamiltonian_fingerprint == fingerprint

    def test_load_rejects_a_different_parameter_count(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        self._save_one_iteration(sample_program, tmp_path, mocker)
        mocker.patch.object(
            SampleVQAProgram,
            "n_params",
            new_callable=mocker.PropertyMock,
            return_value=9,
        )

        with pytest.raises(ValueError, match="holds 4 parameters but this program"):
            SampleVQAProgram.load_state(
                tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
            )

    def test_stop_reason_round_trips(
        self, sample_program, mock_backend, default_optimizer, mocker
    ):
        """A program that stopped early comes back reporting why."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)
        sample_program._stop_reason = StopReason.PATIENCE_EXCEEDED

        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        VQAIterationCheckpoint.from_program(sample_program).restore(fresh)

        assert fresh.stop_reason is StopReason.PATIENCE_EXCEEDED

    def test_stop_reason_absent_restores_as_none(
        self, sample_program, mock_backend, default_optimizer, mocker
    ):
        """A run that never stopped early restores a null stop reason."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)

        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        fresh._stop_reason = StopReason.COST_VARIANCE_SETTLED
        VQAIterationCheckpoint.from_program(sample_program).restore(fresh)

        assert fresh.stop_reason is None

    def test_non_finite_losses_survive_the_json_round_trip(
        self, sample_program, mock_backend, default_optimizer, mocker
    ):
        """Non-finite losses and an unset best loss reload exactly."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(max_iterations=1)
        sample_program._losses_history = [{"0": np.nan, "1": -np.inf, "2": 0.5}]
        sample_program._best_loss = np.inf
        text = VQAIterationCheckpoint.from_program(sample_program).model_dump_json()
        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )

        VQAIterationCheckpoint.model_validate_json(text).restore(fresh)

        history = fresh._losses_history[0]
        assert np.isnan(history["0"])
        assert history["1"] == -np.inf
        assert history["2"] == 0.5
        assert fresh._best_loss == np.inf

    def test_save_state_raises_error_before_optimization(
        self, sample_program, tmp_path
    ):
        """Test that save_state() raises RuntimeError if optimization hasn't been run."""
        checkpoint_dir = tmp_path / "checkpoint"

        with pytest.raises(RuntimeError, match="optimisation has not been run"):
            sample_program.save_state(CheckpointConfig(checkpoint_dir=checkpoint_dir))
        assert not checkpoint_dir.exists()

    def test_save_state_twice_at_one_iteration_overwrites(
        self, sample_program, tmp_path, mocker
    ):
        self._save_one_iteration(sample_program, tmp_path, mocker)

        sample_program.save_state(CheckpointConfig(checkpoint_dir=tmp_path))

        assert [info.iteration for info in list_checkpoints(tmp_path)] == [1]

    def test_load_keeps_the_base_seed(self, tmp_path, mocker, mock_backend):
        program = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=MonteCarloOptimizer(),
            seed=11,
        )
        program.max_iterations = 10
        self._save_one_iteration(program, tmp_path, mocker)

        loaded = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )

        assert loaded._base_seed == program._base_seed == 11

    def test_load_rejects_a_seed_before_reading_anything(self, tmp_path, mock_backend):
        with pytest.raises(TypeError, match="restores seed"):
            SampleVQAProgram.load_state(
                tmp_path, backend=mock_backend, circ_count=0, run_time=0.0, seed=1
            )

    def test_automatic_checkpointing_in_run(self, sample_program, tmp_path, mocker):
        """Test that run() triggers checkpointing."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.save_state = mocker.Mock(wraps=sample_program.save_state)

        checkpoint_dir = tmp_path / "auto_check"
        sample_program.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir)
        )

        # Should have called save_state
        sample_program.save_state.assert_called()
        # Files should be in the per-iteration subdirectory
        assert (
            tmp_path / "auto_check" / "checkpoint_001" / "program_state.json"
        ).exists()

    def test_automatic_checkpointing_interval(self, sample_program, tmp_path, mocker):
        """Test that checkpoint_interval is respected."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=3)
        )
        sample_program.save_state = mocker.Mock(wraps=sample_program.save_state)

        checkpoint_dir = tmp_path / "interval_check"
        # Save every 2 iterations. Should save at iter 2.
        sample_program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=checkpoint_dir, checkpoint_interval=2
            )
        )

        # Over iterations 1, 2, 3 the interval fires only at iteration 2; the
        # final flush then saves iteration 3, so the run ends fully persisted.
        assert sample_program.save_state.call_count == 2
        for iteration in (2, 3):
            assert (
                tmp_path
                / "interval_check"
                / f"checkpoint_{iteration:03d}"
                / "program_state.json"
            ).exists()
        assert not (tmp_path / "interval_check" / "checkpoint_001").exists()

    def _raise_after_one_iteration(self, program, mocker, error):
        """Make the optimizer raise ``error`` after running iteration 1."""
        one_iteration = self._create_mock_optimize(program, n_iterations=1)

        def optimize_then_raise(**kwargs):
            one_iteration(**kwargs)
            raise error

        program.optimizer.optimize = mocker.Mock(side_effect=optimize_then_raise)

    @pytest.mark.parametrize(
        "error", [ExecutionCancelledError, RuntimeError], ids=["cancel", "error"]
    )
    def test_aborted_run_checkpoints_its_last_iteration(
        self, sample_program, tmp_path, mocker, error
    ):
        """An abort mid-run persists the work done before it."""
        self._raise_after_one_iteration(sample_program, mocker, error("abort"))

        # An interval that will not fire at iteration 1, so only the final
        # flush can produce a checkpoint.
        with pytest.raises(error):
            sample_program.run(
                checkpoint_config=CheckpointConfig(
                    checkpoint_dir=tmp_path, checkpoint_interval=5
                )
            )

        assert (tmp_path / "checkpoint_001" / "program_state.json").exists()

    @pytest.mark.parametrize(
        "error", [ExecutionCancelledError, RuntimeError], ids=["cancel", "error"]
    )
    def test_abort_survives_a_failing_last_iteration_checkpoint(
        self, sample_program, tmp_path, mocker, error
    ):
        """A failed checkpoint write is logged, not raised over the abort."""
        self._raise_after_one_iteration(sample_program, mocker, error("abort"))
        sample_program.save_state = mocker.Mock(side_effect=OSError("disk full"))

        with pytest.raises(error):
            sample_program.run(
                checkpoint_config=CheckpointConfig(
                    checkpoint_dir=tmp_path, checkpoint_interval=5
                )
            )

        sample_program.save_state.assert_called_once()

    def test_rejected_run_keeps_the_finished_results(
        self, sample_program, tmp_path, mocker
    ):
        """A run() that fails validation has changed nothing, so it must not
        drop the results or the completion file."""
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        sample_program.max_iterations = 5
        sample_program.optimizer = ScipyOptimizer(method=ScipyMethod.COBYLA)

        with pytest.raises(ValueError, match="does not support checkpointing"):
            sample_program.run(
                checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path)
            )

        assert sample_program._results["best_probs"] == {0: {"01": 1.0}}
        assert (tmp_path / PROGRAM_COMPLETION_FILE).is_file()

    @pytest.mark.parametrize(
        "optimizer",
        [
            pytest.param(ScipyOptimizer(method=ScipyMethod.COBYLA), id="scipy"),
            pytest.param(SPSAOptimizer(), id="spsa"),
            pytest.param(QNSPSAOptimizer(), id="qnspsa"),
            pytest.param(QUIVEROptimizer(), id="quiver"),
            pytest.param(QNGOptimizer(), id="qng"),
        ],
    )
    def test_a_checkpoint_dir_needs_a_checkpointable_optimizer(
        self, sample_program, tmp_path, optimizer
    ):
        sample_program.optimizer = optimizer

        with pytest.raises(
            ValueError,
            match=exact_match(
                f"{type(optimizer).__name__} does not support checkpointing; use a "
                "CheckpointableOptimizer or drop the checkpoint directory."
            ),
        ):
            sample_program.run(
                checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path)
            )

    def test_later_sample_lands_in_the_completion_file(
        self, sample_program, tmp_path, mocker
    ):
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
            perform_final_computation=False,
        )

        def measure(param_sets, *, backend=None):
            sample_program._results["best_probs"] = {0: {"01": 1.0}}

        mocker.patch.object(
            sample_program, "_run_solution_measurement_for", side_effect=measure
        )
        sample_program.sample_solution()

        completion = json.loads((tmp_path / PROGRAM_COMPLETION_FILE).read_text())
        assert completion["subclass_state"]["data"]["best_probs"] == {"0": {"01": 1.0}}

    def test_later_run_keeps_checkpointing_into_the_same_directory(
        self, sample_program, tmp_path, mocker
    ):
        for _ in range(2):
            sample_program.optimizer.optimize = mocker.Mock(
                side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
            )
            sample_program.run(
                checkpoint_config=(
                    CheckpointConfig(checkpoint_dir=tmp_path)
                    if sample_program.current_iteration == 0
                    else None
                ),
                perform_final_computation=False,
            )

        assert (tmp_path / "checkpoint_002" / "program_state.json").is_file()

    def test_fresh_run_rejects_a_used_directory(
        self, sample_program, tmp_path, mocker, mock_backend, default_optimizer
    ):
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        fresh = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        fresh.max_iterations = 10

        with pytest.raises(ValueError, match="already holds checkpoints"):
            fresh.run(checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path))

    def test_resume_from_an_earlier_iteration_rejects_the_later_checkpoints(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        """A program loaded from a named iteration keeps checkpointing into the
        directory, so it refuses to write beside the original run's later
        checkpoints instead of mixing the two runs."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=3)
        )
        sample_program.run(
            max_iterations=3,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
            perform_final_computation=False,
        )
        loaded = SampleVQAProgram.load_state(
            tmp_path,
            backend=mock_backend,
            subdirectory="checkpoint_001",
            circ_count=0,
            run_time=0.0,
        )
        loaded.max_iterations = 5

        with pytest.raises(
            ValueError, match=r"after iteration 1 \(iterations \[2, 3\]\)"
        ):
            loaded.run(perform_final_computation=False)

    def test_resume_rewrites_an_incomplete_last_checkpoint(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        """A write interrupted at the last iteration leaves that checkpoint
        incomplete; resuming from the one before overwrites it."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=3)
        )
        sample_program.run(
            max_iterations=3,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
            perform_final_computation=False,
        )
        (tmp_path / PROGRAM_COMPLETION_FILE).unlink()
        (tmp_path / "checkpoint_003" / PROGRAM_STATE_FILE).unlink()
        loaded = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )
        loaded.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(loaded, n_iterations=2)
        )

        loaded.run(max_iterations=4, perform_final_computation=False)

        assert loaded.current_iteration == 4
        assert [
            (info.iteration, info.is_valid) for info in list_checkpoints(tmp_path)
        ] == [
            (1, True),
            (2, True),
            (3, True),
            (4, True),
        ]

    def _run_more(self, program, mocker, iterations, **run_kwargs):
        """Run ``iterations`` further iterations with a mocked optimizer."""
        program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(program, n_iterations=iterations)
        )
        program.run(
            max_iterations=program.current_iteration + iterations,
            perform_final_computation=False,
            **run_kwargs,
        )

    def _load_unfinished(self, tmp_path, backend):
        (tmp_path / PROGRAM_COMPLETION_FILE).unlink(missing_ok=True)
        return SampleVQAProgram.load_state(
            tmp_path, backend=backend, circ_count=0, run_time=0.0
        )

    def _checkpoint_then_load(
        self, program, tmp_path, mocker, backend, config, iterations
    ):
        """Run ``iterations`` under ``config`` and load the result."""
        self._run_more(program, mocker, iterations, checkpoint_config=config)
        return self._load_unfinished(tmp_path, backend)

    def _continue_run(self, loaded, mocker, tmp_path, iterations, **run_kwargs):
        self._run_more(loaded, mocker, iterations, **run_kwargs)
        return [info.iteration for info in list_checkpoints(tmp_path)]

    # Interval 2: the post-run save writes the stopping iteration.
    @pytest.mark.parametrize(
        "interval, checkpointed", [(1, [1, 2, 3, 4, 5]), (2, [1, 2, 4, 5])]
    )
    def test_a_budget_stop_is_not_recorded_so_load_state_continues(
        self, sample_program, tmp_path, mocker, mock_backend, interval, checkpointed
    ):
        self._run_more(
            sample_program,
            mocker,
            5,
            budget=RunBudget(wall_time=1e-9),
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=tmp_path, checkpoint_interval=interval
            ),
        )

        assert sample_program.stop_reason is StopReason.WALL_TIME_EXHAUSTED
        assert (tmp_path / PROGRAM_COMPLETION_FILE).is_file()
        loaded = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )
        assert loaded.stop_reason is None
        assert loaded.current_iteration == 1

        assert self._continue_run(loaded, mocker, tmp_path, 4) == checkpointed
        assert loaded.current_iteration == 5

    def test_keep_last_n_leaves_the_newest_checkpoints(
        self, sample_program, tmp_path, mocker
    ):
        self._run_more(
            sample_program,
            mocker,
            4,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path, keep_last_n=2),
        )

        assert [info.iteration for info in list_checkpoints(tmp_path)] == [3, 4]

    def test_a_failing_prune_is_logged_and_the_run_completes(
        self, sample_program, tmp_path, mocker, caplog
    ):
        mocker.patch(
            "divi.qprog.checkpointing.write.shutil.rmtree", side_effect=OSError("busy")
        )

        with caplog.at_level(logging.WARNING):
            self._run_more(
                sample_program,
                mocker,
                3,
                checkpoint_config=CheckpointConfig(
                    checkpoint_dir=tmp_path, keep_last_n=1
                ),
            )

        assert sample_program.current_iteration == 3
        assert "Could not prune old checkpoints" in caplog.text
        assert [info.iteration for info in list_checkpoints(tmp_path)] == [1, 2, 3]

    def test_resume_keeps_the_checkpoint_interval(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        loaded = self._checkpoint_then_load(
            sample_program,
            tmp_path,
            mocker,
            mock_backend,
            CheckpointConfig(checkpoint_dir=tmp_path, checkpoint_interval=2),
            iterations=4,
        )

        assert self._continue_run(loaded, mocker, tmp_path, iterations=2) == [2, 4, 6]

    def test_resume_keeps_keep_last_n(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        loaded = self._checkpoint_then_load(
            sample_program,
            tmp_path,
            mocker,
            mock_backend,
            CheckpointConfig(checkpoint_dir=tmp_path, keep_last_n=3),
            iterations=4,
        )

        assert self._continue_run(loaded, mocker, tmp_path, iterations=2) == [4, 5, 6]

    def test_an_explicit_run_config_overrides_the_saved_settings(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        loaded = self._checkpoint_then_load(
            sample_program,
            tmp_path,
            mocker,
            mock_backend,
            CheckpointConfig(
                checkpoint_dir=tmp_path, checkpoint_interval=2, keep_last_n=2
            ),
            iterations=4,
        )

        assert self._continue_run(
            loaded,
            mocker,
            tmp_path,
            iterations=2,
            checkpoint_config=CheckpointConfig(tmp_path),
        ) == [2, 4, 5, 6]

    def test_a_run_config_without_a_dir_keeps_the_loaded_dir(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        loaded = self._checkpoint_then_load(
            sample_program,
            tmp_path,
            mocker,
            mock_backend,
            CheckpointConfig(checkpoint_dir=tmp_path),
            iterations=4,
        )

        assert self._continue_run(
            loaded,
            mocker,
            tmp_path,
            iterations=2,
            checkpoint_config=CheckpointConfig(keep_last_n=2),
        ) == [5, 6]

    def test_a_config_without_a_dir_or_stored_dir_warns(self, sample_program, mocker):
        with pytest.warns(
            UserWarning,
            match=exact_match(
                "checkpoint_config sets checkpoint_interval or keep_last_n without "
                "a checkpoint_dir, so nothing is checkpointed."
            ),
        ):
            self._run_more(
                sample_program,
                mocker,
                1,
                checkpoint_config=CheckpointConfig(checkpoint_interval=2),
            )

    def test_a_rejected_checkpoint_dir_is_not_kept(
        self, sample_program, tmp_path, mocker
    ):
        checkpointable = sample_program.optimizer
        sample_program.optimizer = ScipyOptimizer(method=ScipyMethod.COBYLA)
        with pytest.raises(ValueError, match="does not support checkpointing"):
            sample_program.run(
                checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path)
            )
        sample_program.optimizer = checkpointable

        self._run_more(sample_program, mocker, 1)

        assert list_checkpoints(tmp_path) == []

    def test_a_checkpoint_without_saved_settings_checkpoints_every_iteration(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        self._run_more(
            sample_program,
            mocker,
            2,
            checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
        )
        for state_file in tmp_path.glob(f"checkpoint_*/{PROGRAM_STATE_FILE}"):
            state = json.loads(state_file.read_text())
            del state["checkpoint_interval"], state["keep_last_n"]
            state_file.write_text(json.dumps(state))
        loaded = self._load_unfinished(tmp_path, mock_backend)

        assert self._continue_run(loaded, mocker, tmp_path, iterations=2) == [
            1,
            2,
            3,
            4,
        ]

    def test_save_state_records_the_settings_it_was_given(
        self, sample_program, tmp_path, mocker, mock_backend
    ):
        self._run_more(sample_program, mocker, 2)
        sample_program.save_state(
            CheckpointConfig(
                checkpoint_dir=tmp_path, checkpoint_interval=2, keep_last_n=1
            )
        )
        loaded = self._load_unfinished(tmp_path, mock_backend)

        assert self._continue_run(loaded, mocker, tmp_path, iterations=4) == [6]

    def test_newer_checkpoint_supersedes_the_completion(
        self, sample_program, tmp_path, mocker
    ):
        """Saving a later iteration removes the older finished results, so a
        load cannot roll the program back to them."""
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        sample_program.current_iteration += 1

        sample_program.save_state(CheckpointConfig(checkpoint_dir=tmp_path))

        assert not (tmp_path / PROGRAM_COMPLETION_FILE).exists()

    def test_loading_a_specific_iteration_skips_the_completion(
        self, sample_program, tmp_path, mocker, mock_backend, default_optimizer
    ):
        """Only the latest state carries the finished results; restoring an
        iteration by name clears whatever results the program held."""
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        target = SampleVQAProgram(
            circ_count=0,
            run_time=0.0,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        target._results = {"best_probs": {0: {"11": 1.0}}}

        restore_iteration_checkpoint(target, tmp_path, subdirectory="checkpoint_001")
        assert target._results == {}

        latest = SampleVQAProgram.load_state(
            tmp_path, backend=mock_backend, circ_count=0, run_time=0.0
        )
        assert latest._results["best_probs"] == {0: {"01": 1.0}}

    @pytest.mark.parametrize(
        "abort",
        [ExecutionCancelledError("stop"), RuntimeError("backend down")],
        ids=["cancel", "error"],
    )
    def test_aborted_run_final_params_are_the_last_iterate(
        self, sample_program, mocker, abort
    ):
        """The second, worse iterate is where the optimiser stopped."""

        def optimize_then_abort(**kwargs):
            self._setup_optimizer_state(sample_program, iteration=2)
            for x, loss in ((np.zeros((1, 4)), 0.1), (np.ones((1, 4)), 0.9)):
                kwargs["callback_fn"](OptimizeResult(x=x, fun=np.array([loss])))
            raise abort

        sample_program.optimizer.optimize = mocker.Mock(side_effect=optimize_then_abort)

        with pytest.raises(type(abort)):
            sample_program.run()

        np.testing.assert_array_equal(sample_program.best_params, np.zeros(4))
        np.testing.assert_array_equal(sample_program.final_params, np.ones(4))

    def test_failed_finalisation_keeps_the_last_iteration_and_run_stays_idle(
        self, sample_program, tmp_path, mocker
    ):
        """The last iteration is saved before finalising, and a run() with no
        iterations left samples nothing; sample_solution() is the way back."""
        sample_program.max_iterations = 1
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )
        sample_program.sample_solution = mocker.Mock(
            side_effect=RuntimeError("sampler down")
        )
        config = CheckpointConfig(checkpoint_dir=tmp_path, checkpoint_interval=5)

        with pytest.raises(RuntimeError, match="sampler down"):
            sample_program.run(checkpoint_config=config)
        assert (tmp_path / "checkpoint_001" / "program_state.json").is_file()
        assert not (tmp_path / PROGRAM_COMPLETION_FILE).exists()

        sample_program.sample_solution = mocker.Mock(return_value=sample_program)
        with pytest.warns(UserWarning, match="call sample_solution"):
            sample_program.run(checkpoint_config=config)

        sample_program.sample_solution.assert_not_called()

    def test_continued_run_does_not_checkpoint_previous_results(
        self, sample_program, tmp_path, mocker
    ):
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )

        sample_program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=tmp_path, checkpoint_interval=1
            ),
            perform_final_computation=False,
        )

        state = json.loads(
            (tmp_path / "checkpoint_002" / "program_state.json").read_text()
        )
        assert "best_probs" not in state["subclass_state"]["data"]

    def test_last_iteration_checkpoint_not_duplicated_on_interval_boundary(
        self, sample_program, tmp_path, mocker
    ):
        """A run ending on an interval boundary is not checkpointed twice."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=2)
        )
        sample_program.save_state = mocker.Mock(wraps=sample_program.save_state)

        sample_program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=tmp_path / "boundary", checkpoint_interval=2
            ),
            perform_final_computation=False,
        )

        assert sample_program.save_state.call_count == 1

    def _run_with_final_sample(self, program, checkpoint_dir, mocker):
        program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(program, n_iterations=1)
        )

        def sample_solution(**kwargs):
            program._results["best_probs"] = {0: {"01": 1.0}}
            return program

        program.sample_solution = mocker.Mock(side_effect=sample_solution)
        program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=checkpoint_dir, checkpoint_interval=1
            )
        )

    def test_final_sample_lands_in_the_completion_file(
        self, sample_program, tmp_path, mocker
    ):
        """Results go to the completion file; iteration checkpoints stay resume
        state and are not rewritten."""
        self._run_with_final_sample(sample_program, tmp_path, mocker)

        completion = json.loads((tmp_path / PROGRAM_COMPLETION_FILE).read_text())
        iteration = json.loads(
            (tmp_path / "checkpoint_001" / "program_state.json").read_text()
        )
        assert "optimizer_type" not in completion
        assert completion["subclass_state"]["data"]["best_probs"] == {"0": {"01": 1.0}}
        assert "best_probs" not in iteration["subclass_state"]["data"]

    def test_new_run_discards_the_previous_completion(
        self, sample_program, tmp_path, mocker
    ):
        """An interrupted rerun must not leave the old results to be loaded over
        its newer iterations."""
        self._run_with_final_sample(sample_program, tmp_path, mocker)
        sample_program.max_iterations = 5
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=1)
        )

        with (
            pytest.raises(ExecutionCancelledError),
            bind_cancelled_run_scope(),
        ):
            sample_program.run(
                checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path)
            )

        assert not (tmp_path / PROGRAM_COMPLETION_FILE).exists()

    def test_multiple_checkpoints_and_load_latest(
        self, sample_program, tmp_path, mocker
    ):
        """Test that multiple checkpoints are created and load_state finds the latest."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=5)
        )

        checkpoint_dir = tmp_path / "multi_check"
        # Save every iteration
        sample_program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=checkpoint_dir, checkpoint_interval=1
            )
        )

        # Should have created checkpoints for iterations 1-5
        for i in range(1, 6):
            assert (
                tmp_path / "multi_check" / f"checkpoint_{i:03d}" / "program_state.json"
            ).exists()

        # Load state without specifying subdirectory - should load latest (checkpoint_005)
        loaded_program = SampleVQAProgram.load_state(
            checkpoint_dir, backend=sample_program.backend, circ_count=0, run_time=0.0
        )
        assert loaded_program.current_iteration == 5

        # Load specific checkpoint
        loaded_program_2 = SampleVQAProgram.load_state(
            checkpoint_dir,
            backend=sample_program.backend,
            subdirectory="checkpoint_003",
            circ_count=0,
            run_time=0.0,
        )
        assert loaded_program_2.current_iteration == 3

    def test_resume_with_less_iterations(self, sample_program, tmp_path, mocker):
        """Test resuming with max_iterations less than already completed is a no-op and warns."""
        sample_program.optimizer.optimize = mocker.Mock(
            side_effect=self._create_mock_optimize(sample_program, n_iterations=3)
        )
        sample_program.run(
            max_iterations=3,
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=tmp_path / "checkpoint_test"
            ),
        )
        assert sample_program.current_iteration == 3

        # Resume with max_iterations=2 (less than completed)
        loaded_program = SampleVQAProgram.load_state(
            tmp_path / "checkpoint_test",
            backend=sample_program.backend,
            circ_count=0,
            run_time=0.0,
        )
        loaded_program.max_iterations = 2

        # Should warn and not run additional iterations since already completed
        with pytest.warns(
            UserWarning,
            match="ran 3 of max_iterations=2",
        ):
            loaded_program.run()

        # Should not run additional iterations since already completed
        assert loaded_program.current_iteration == 3
        assert len(loaded_program.losses_history) == 3


class TestPrecisionFunctionality(BaseVariationalQuantumAlgorithmTest):
    """Test suite for precision functionality in VariationalQuantumAlgorithm."""

    def test_precision_defaults_to_8(self, mock_backend, default_optimizer):
        """Test that precision defaults to 8 when not provided."""
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            backend=mock_backend,
            optimizer=default_optimizer,
        )
        assert program._precision == 8

    @pytest.mark.parametrize("precision", [1, 4, 8, 12, 16])
    def test_precision_kwarg_propagates_to_meta_circuit(
        self, mock_backend, default_optimizer, precision
    ):
        """The precision kwarg is stored and propagates to created MetaCircuits."""
        program = SampleVQAProgram(
            circ_count=1,
            run_time=0.1,
            backend=mock_backend,
            optimizer=default_optimizer,
            precision=precision,
        )
        assert program._precision == precision
        assert program.cost_circuit.precision == precision


class TestPropertyWarnings(BaseVariationalQuantumAlgorithmTest):
    """Test suite for property warnings when accessing uninitialized state."""

    @pytest.mark.parametrize(
        "property_name,expected_warning_msg",
        [
            ("losses_history", "losses_history is empty"),
            ("min_losses_per_iteration", "min_losses_per_iteration is empty"),
            ("best_loss", "best_loss has not been computed yet"),
            ("best_probs", "best_probs is empty"),
        ],
    )
    def test_property_warns_before_optimization(
        self, mocker, property_name, expected_warning_msg
    ):
        """Test that properties warn when accessed before optimization runs."""
        program = self._create_program_with_mock_optimizer(mocker)

        with pytest.warns(UserWarning, match=expected_warning_msg):
            _ = getattr(program, property_name)

    def test_param_history_warn_before_optimization(self, mocker):
        """param_history() warns when called before optimization runs."""
        program = self._create_program_with_mock_optimizer(mocker)
        with pytest.warns(UserWarning, match="Parameter history is unavailable"):
            assert program.param_history() == []
            assert program.param_history(mode="best_per_iteration") == []

    @pytest.mark.parametrize(
        "property_name,expected_warning_msg",
        [
            ("final_params", "final_params is not available"),
            ("best_params", "best_params is not available"),
        ],
    )
    def test_params_warn_before_optimization(
        self, mocker, property_name, expected_warning_msg
    ):
        """Test that final_params and best_params warn when accessed before optimization."""
        program = self._create_program_with_mock_optimizer(mocker)

        with pytest.warns(UserWarning, match=expected_warning_msg):
            result = getattr(program, property_name)
            assert isinstance(result, np.ndarray)
            assert len(result) == 0

    def test_a_run_converged_at_its_start_reports_its_result(self, mocker, recwarn):
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1
        start = np.array([[0.1, 0.2, 0.3, 0.4]])
        program.optimizer.optimize = mocker.Mock(
            return_value=OptimizeResult(x=start[0], fun=-0.5, nit=0)
        )

        program.run(initial_params=start, perform_final_computation=False)

        assert program.best_loss == -0.5
        np.testing.assert_array_equal(program.best_params, start[0])
        assert not recwarn.list

    def test_best_probs_warns_when_empty_after_optimization(self, mocker):
        """Test that best_probs warns when empty even after optimization."""
        program = self._create_program_with_mock_optimizer(mocker)
        program.max_iterations = 1

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )

        final_params = np.array([[0.1, 0.2, 0.3, 0.4]])

        def mock_optimize_logic(cost_fn, initial_params, callback_fn, **kwargs):
            loss = cost_fn(final_params)
            result = OptimizeResult(x=final_params, fun=np.array([loss]))
            callback_fn(result)
            return _build_final_result(result)

        program.optimizer.optimize = mocker.Mock(side_effect=mock_optimize_logic)

        # Run without final computation
        program.run(perform_final_computation=False)

        # best_probs should still warn because it's empty
        with pytest.warns(UserWarning, match="best_probs is empty"):
            _ = program.best_probs


class TestTopSolutionsAPI(BaseVariationalQuantumAlgorithmTest):
    """Test suite for get_top_solutions() and best_probs API."""

    def test_get_top_solutions_raises_when_no_probs(self, mocker):
        """Test that get_top_solutions raises RuntimeError when distribution is empty."""
        program = self._create_program_with_mock_optimizer(mocker)
        program._results["best_probs"] = {}

        with pytest.raises(
            RuntimeError, match=r"No sampled distribution yet.*sample_solution\(\)"
        ):
            program.get_top_solutions(n=5)

    def test_decode_solution_fn_default_returns_identity(self, mocker):
        """Test that default decode_solution_fn returns bitstring unchanged."""
        program = self._create_program_with_mock_optimizer(mocker)

        result = program._decode_solution_fn("1010")

        assert result == "1010"

    @pytest.mark.parametrize(
        "probs, n, expected",
        [
            (
                {"00": 0.1, "01": 0.5, "10": 0.3, "11": 0.1},
                3,
                [("01", 0.5), ("10", 0.3), ("00", 0.1)],
            ),
            (
                {"111": 0.3, "000": 0.3, "101": 0.2, "010": 0.2},
                4,
                [("000", 0.3), ("111", 0.3), ("010", 0.2), ("101", 0.2)],
            ),
        ],
        ids=["probability_descending", "lexicographic_tie_breaking"],
    )
    def test_get_top_solutions_order(self, mocker, probs, n, expected):
        """Solutions sort by probability descending, ties lexicographically."""
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=n)

        assert [(s.bitstring, s.prob) for s in result] == expected

    def test_get_top_solutions_warns_and_uses_first_of_multiple_param_sets(
        self, mocker
    ):
        """With several sampled sets, ranking uses the first and warns."""
        program = self._setup_program_with_probs(mocker, {"00": 0.6, "11": 0.4})
        program._results["best_probs"] = {
            0: {"00": 0.6, "11": 0.4},
            1: {"01": 0.9, "10": 0.1},
        }
        with pytest.warns(UserWarning, match="only the first"):
            result = program.get_top_solutions(n=2)
        assert [s.bitstring for s in result] == ["00", "11"]

    def test_get_top_solutions_respects_n_parameter(self, mocker):
        """Test that get_top_solutions returns at most n solutions."""
        probs = {f"{i:03b}": 0.1 for i in range(8)}  # 8 solutions with equal prob
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=3)

        assert len(result) == 3
        # Should return first 3 in lexicographic order (tie-breaking)
        assert result[0].bitstring == "000"
        assert result[1].bitstring == "001"
        assert result[2].bitstring == "010"

    def test_get_top_solutions_n_exceeds_available(self, mocker):
        """Test that get_top_solutions returns all solutions when n exceeds count."""
        probs = {"00": 0.6, "01": 0.4}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=100)

        assert len(result) == 2  # Only 2 available

    def test_get_top_solutions_single_entry_from_one_set_is_silent(self, mocker):
        program = self._setup_program_with_probs(mocker, {"00": 0.6, "01": 0.4})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = program.get_top_solutions(n=1)

        assert result == [SolutionEntry(bitstring="00", prob=0.6)]

    def test_get_top_solutions_min_prob_one_keeps_a_certain_outcome(self, mocker):
        program = self._setup_program_with_probs(mocker, {"00": 1.0, "01": 0.0})

        result = program.get_top_solutions(min_prob=1.0)

        assert result == [SolutionEntry(bitstring="00", prob=1.0)]

    def test_get_top_solutions_n_zero_returns_empty(self, mocker):
        """Test that get_top_solutions returns empty list when n=0."""
        probs = {"00": 0.5, "11": 0.5}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=0)

        assert result == []

    def test_get_top_solutions_n_none_returns_all(self, mocker):
        """n=None returns every solution that passes min_prob, ranked."""
        probs = {f"{i:04b}": (i + 1) / 136 for i in range(16)}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=None, min_prob=2 / 136)

        assert [entry.bitstring for entry in result] == [
            f"{i:04b}" for i in range(15, 0, -1)
        ]

    def test_get_top_solutions_n_negative_raises_error(self, mocker):
        """Test that get_top_solutions raises ValueError for negative n."""
        probs = {"00": 1.0}
        program = self._setup_program_with_probs(mocker, probs)

        with pytest.raises(ValueError, match="n must be non-negative"):
            program.get_top_solutions(n=-1)

    def test_get_top_solutions_min_prob_filtering(self, mocker):
        """Test that get_top_solutions filters by min_prob threshold."""
        probs = {
            "00": 0.5,
            "01": 0.3,
            "10": 0.15,
            "11": 0.05,
        }
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=10, min_prob=0.2)

        # Only "00" (0.5) and "01" (0.3) should pass the threshold
        assert len(result) == 2
        assert result[0].bitstring == "00"
        assert result[1].bitstring == "01"

    def test_get_top_solutions_min_prob_invalid_raises_error(self, mocker):
        """Test that get_top_solutions raises ValueError for invalid min_prob."""
        probs = {"00": 1.0}
        program = self._setup_program_with_probs(mocker, probs)

        with pytest.raises(ValueError, match="min_prob must be in range"):
            program.get_top_solutions(min_prob=-0.1)

        with pytest.raises(ValueError, match="min_prob must be in range"):
            program.get_top_solutions(min_prob=1.5)

    def test_get_top_solutions_include_decoded_false(self, mocker):
        """Test that get_top_solutions with include_decoded=False sets decoded to None."""
        probs = {"00": 0.6, "11": 0.4}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=2, include_decoded=False)

        assert len(result) == 2
        assert result[0].decoded is None
        assert result[1].decoded is None

    def test_get_top_solutions_include_decoded_true_calls_decode(self, mocker):
        """Test that get_top_solutions with include_decoded=True uses decode_solution_fn."""
        probs = {"00": 0.6, "11": 0.4}

        # Create a custom decode function
        def mock_decode(bitstring):
            return f"decoded_{bitstring}"

        program = self._setup_program_with_probs(
            mocker, probs, decode_solution_fn=mock_decode
        )

        result = program.get_top_solutions(n=2, include_decoded=True)

        assert len(result) == 2
        assert result[0].decoded == "decoded_00"
        assert result[1].decoded == "decoded_11"

    def test_get_top_solutions_returns_solution_entry_instances(self, mocker):
        """Test that get_top_solutions returns SolutionEntry namedtuple instances."""
        probs = {"00": 0.6, "11": 0.4}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=2)

        assert len(result) == 2
        assert isinstance(result[0], SolutionEntry)
        assert isinstance(result[1], SolutionEntry)
        assert result[0].bitstring == "00"
        assert result[0].prob == 0.6

    def test_get_top_solutions_combined_filters(self, mocker):
        """Test get_top_solutions with both n and min_prob filters."""
        probs = {
            "0000": 0.4,
            "0001": 0.25,
            "0010": 0.15,
            "0011": 0.1,
            "0100": 0.05,
            "0101": 0.03,
            "0110": 0.02,
        }
        program = self._setup_program_with_probs(mocker, probs)

        # Request top 5, but filter out anything below 0.1
        result = program.get_top_solutions(n=5, min_prob=0.1)

        # Should get "0000" (0.4), "0001" (0.25), "0010" (0.15), "0011" (0.1)
        # Even though we asked for 5, only 4 pass the threshold
        assert len(result) == 4
        assert result[0].bitstring == "0000"
        assert result[1].bitstring == "0001"
        assert result[2].bitstring == "0010"
        assert result[3].bitstring == "0011"

    def test_get_top_solutions_empty_after_filtering(self, mocker):
        """Test get_top_solutions returns empty list when all solutions filtered out."""
        probs = {"00": 0.05, "01": 0.03, "10": 0.02}
        program = self._setup_program_with_probs(mocker, probs)

        result = program.get_top_solutions(n=10, min_prob=0.1)

        assert result == []

    def test_get_top_solutions_default_parameters(self, mocker):
        """Test get_top_solutions with default parameters."""
        # Create 15 solutions to test default n=10
        probs = {f"{i:04b}": 0.1 for i in range(15)}
        program = self._setup_program_with_probs(mocker, probs)

        result = (
            program.get_top_solutions()
        )  # Should use n=10, min_prob=0.0, include_decoded=False

        assert len(result) == 10  # Default n=10
        # All probabilities equal, so should be in lexicographic order
        for i in range(10):
            assert result[i].bitstring == f"{i:04b}"
            assert result[i].decoded is None  # Default include_decoded=False


class TestSpinMomentsAPI(BaseVariationalQuantumAlgorithmTest):
    """Test suite for get_correlations() and get_magnetisations()."""

    def test_perfectly_correlated_distribution(self, mocker):
        """An equal mix of "00" and "11" agrees on every pair and has zero bias."""
        program = self._setup_program_with_probs(mocker, {"00": 0.5, "11": 0.5})

        np.testing.assert_allclose(program.get_correlations(), np.ones((2, 2)))
        np.testing.assert_allclose(program.get_magnetisations(), np.zeros(2))

    def test_perfectly_anticorrelated_distribution(self, mocker):
        """An equal mix of "01" and "10" disagrees on every pair."""
        program = self._setup_program_with_probs(mocker, {"01": 0.5, "10": 0.5})

        np.testing.assert_allclose(
            program.get_correlations(), np.array([[1.0, -1.0], [-1.0, 1.0]])
        )
        np.testing.assert_allclose(program.get_magnetisations(), np.zeros(2))

    def test_deterministic_bitstring_saturates_moments(self, mocker):
        """A single certain bitstring pins every spin to +/-1."""
        program = self._setup_program_with_probs(mocker, {"010": 1.0})

        spins = np.array([1.0, -1.0, 1.0])
        np.testing.assert_allclose(program.get_magnetisations(), spins)
        np.testing.assert_allclose(program.get_correlations(), np.outer(spins, spins))

    def test_matches_hand_computed_mixed_distribution(self, mocker):
        """Values match the explicit sum over p(x) * s_i * s_j."""
        probs = {"00": 0.5, "01": 0.2, "10": 0.2, "11": 0.1}
        program = self._setup_program_with_probs(mocker, probs)

        expected_corr = np.zeros((2, 2))
        expected_mag = np.zeros(2)
        for bitstring, prob in probs.items():
            spins = np.array([1 - 2 * int(bit) for bit in bitstring])
            expected_corr += prob * np.outer(spins, spins)
            expected_mag += prob * spins

        np.testing.assert_allclose(program.get_correlations(), expected_corr)
        np.testing.assert_allclose(program.get_magnetisations(), expected_mag)

    def test_correlations_are_symmetric_with_unit_diagonal(self, mocker):
        """Z is symmetric and <Z_i^2> == 1 regardless of the distribution."""
        probs = {"011": 0.4, "101": 0.35, "000": 0.25}
        program = self._setup_program_with_probs(mocker, probs)

        correlations = program.get_correlations()

        np.testing.assert_allclose(correlations, correlations.T)
        np.testing.assert_allclose(np.diag(correlations), np.ones(3))

    def test_index_order_follows_bitstring_position(self, mocker):
        """Index i refers to bitstring position i, as decode_solution_fn does."""
        program = self._setup_program_with_probs(mocker, {"100": 1.0})

        # Only wire 0 is set, so it anticorrelates with the two unset wires.
        np.testing.assert_allclose(
            program.get_correlations()[0], np.array([1.0, -1.0, -1.0])
        )

    def test_partially_correlated_pair_is_between_the_extremes(self, mocker):
        """A 75/25 agree/disagree split gives a correlation of 0.5."""
        program = self._setup_program_with_probs(mocker, {"00": 0.75, "01": 0.25})

        assert program.get_correlations()[0, 1] == pytest.approx(0.5)

    @pytest.mark.parametrize("method", ["get_correlations", "get_magnetisations"])
    def test_raises_when_no_probs(self, mocker, method):
        """Both moments require a sampled distribution."""
        program = self._create_program_with_mock_optimizer(mocker)
        program._results["best_probs"] = {}

        with pytest.raises(
            RuntimeError, match=r"No sampled distribution yet.*sample_solution\(\)"
        ):
            getattr(program, method)()

    @pytest.mark.parametrize("method", ["get_correlations", "get_magnetisations"])
    def test_empty_sampled_distribution_raises(self, mocker, method):
        """A sample that measured nothing has no wires to take moments over."""
        program = self._create_program_with_mock_optimizer(mocker)
        program._results["best_probs"] = {0: {}}

        with pytest.raises(
            ValueError,
            match=exact_match("The distribution is empty: no bitstring was measured."),
        ):
            getattr(program, method)()

    @pytest.mark.parametrize("method", ["get_correlations", "get_magnetisations"])
    def test_warns_and_uses_first_of_multiple_param_sets(self, mocker, method):
        """With several sampled sets, the first is used and a warning is emitted."""
        program = self._setup_program_with_probs(mocker, {"00": 1.0})
        program._results["best_probs"] = {0: {"00": 1.0}, 1: {"11": 1.0}}

        with pytest.warns(UserWarning, match="only the first"):
            result = getattr(program, method)()

        # The first set is all-zeros, so every spin sits at +1.
        np.testing.assert_allclose(result, np.ones_like(result))

    @pytest.mark.parametrize("method", ["get_correlations", "get_magnetisations"])
    def test_ragged_bitstrings_raise(self, mocker, method):
        """Bitstrings of differing width have no consistent wire indexing."""
        program = self._setup_program_with_probs(mocker, {"00": 0.5, "111": 0.5})

        with pytest.raises(ValueError, match="same length"):
            getattr(program, method)()


class TestEarlyStoppingIntegration(BaseVariationalQuantumAlgorithmTest):
    """Integration tests for early stopping within the full run() loop."""

    def _setup_optimizer_with_flat_losses(
        self, program, mocker, n_iterations, loss_value=-0.5
    ):
        """Configure a mock optimizer that produces constant (flat) losses."""
        mock_optimizer = self._create_mock_optimizer(
            mocker, n_param_sets=program.optimizer.n_param_sets
        )

        def mock_optimize_logic(cost_fn, initial_params, callback_fn, **kwargs):
            last_result = None
            for i in range(n_iterations):
                params = np.full_like(initial_params, float(i))
                _ = cost_fn(params)
                result = OptimizeResult(x=params, fun=np.array([loss_value]))
                callback_fn(result)
                last_result = result
            return _build_final_result(last_result)

        mock_optimizer.optimize.side_effect = mock_optimize_logic
        program.optimizer = mock_optimizer

    def test_early_stopping_patience_stops_run(self, mocker):
        """Verify that patience-based early stopping terminates the run early."""
        es = EarlyStopping(patience=3, min_delta=0.0)
        program = self._create_program_with_mock_optimizer(
            mocker, seed=42, early_stopping=es
        )
        program.max_iterations = 100  # Would run forever without early stopping

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_optimizer_with_flat_losses(program, mocker, n_iterations=100)

        program.run()

        # Should have stopped after patience+1 iterations (1 to set best, then 3 stale)
        assert program.current_iteration == 4
        assert program.stop_reason == StopReason.PATIENCE_EXCEEDED

    def test_early_stopped_run_checkpoints_its_last_iteration(self, mocker, tmp_path):
        """The iteration early stopping halts on is the one left on disk."""
        program = self._create_program_with_mock_optimizer(
            mocker, seed=42, early_stopping=EarlyStopping(patience=3, min_delta=0.0)
        )
        program.max_iterations = 100

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_optimizer_with_flat_losses(program, mocker, n_iterations=100)
        program.optimizer.get_config.return_value = {}
        program.optimizer.save_state.side_effect = lambda path: (
            Path(path) / "optimizer_state.json"
        ).write_text("{}")

        # An interval that cannot fire before patience runs out at iteration 4.
        program.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=tmp_path, checkpoint_interval=50
            )
        )

        assert program.stop_reason is StopReason.PATIENCE_EXCEEDED
        assert [info.iteration for info in list_checkpoints(tmp_path)] == [
            program.current_iteration
        ]

    def test_no_early_stopping_runs_all_iterations(self, mocker):
        """Verify normal behavior when early_stopping is None."""
        program = self._create_program_with_mock_optimizer(mocker, seed=42)
        program.max_iterations = 5

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_optimizer_with_flat_losses(program, mocker, n_iterations=5)

        program.run()

        assert program.current_iteration == 5
        assert program.stop_reason is None

    def test_stop_reason_is_none_when_not_triggered(self, mocker):
        """Verify stop_reason stays None when loss keeps improving."""
        es = EarlyStopping(patience=3, min_delta=0.0)
        program = self._create_program_with_mock_optimizer(
            mocker, seed=42, early_stopping=es
        )
        program.max_iterations = 5

        # Each iteration produces a better loss
        losses = [{0: -0.1 * (i + 1)} for i in range(5)]
        mocker.patch.object(program, "_evaluate_cost_param_sets", side_effect=losses)

        mock_optimizer = self._create_mock_optimizer(
            mocker, n_param_sets=program.optimizer.n_param_sets
        )

        def mock_optimize_logic(cost_fn, initial_params, callback_fn, **kwargs):
            last_result = None
            for i in range(5):
                params = np.full_like(initial_params, float(i))
                actual_loss = cost_fn(params)
                result = OptimizeResult(x=params, fun=actual_loss)
                callback_fn(result)
                last_result = result
            return _build_final_result(last_result)

        mock_optimizer.optimize.side_effect = mock_optimize_logic
        program.optimizer = mock_optimizer

        program.run()

        assert program.current_iteration == 5
        assert program.stop_reason is None

    def test_a_shared_early_stopping_restarts_with_each_fresh_run(self, mocker):
        es = EarlyStopping(patience=3, min_delta=0.0)

        for loss in (-0.5, -0.4):
            program = self._create_program_with_mock_optimizer(
                mocker, seed=42, early_stopping=es
            )
            program.max_iterations = 100
            mocker.patch.object(
                program, "_evaluate_cost_param_sets", return_value={0: loss}
            )
            self._setup_optimizer_with_flat_losses(
                program, mocker, n_iterations=100, loss_value=loss
            )

            program.run()

            assert program.current_iteration == 4

    def _early_stopping_flat_loss_program(self, mocker, patience):
        """A program whose flat losses trip ``patience`` long before its limit."""
        program = self._create_program_with_mock_optimizer(
            mocker,
            seed=42,
            early_stopping=EarlyStopping(patience=patience, min_delta=0.0),
        )
        program.max_iterations = 100
        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_optimizer_with_flat_losses(program, mocker, n_iterations=100)
        return program

    def test_early_stopped_final_params_are_the_last_iterate(self, mocker):
        program = self._early_stopping_flat_loss_program(mocker, patience=3)

        program.run(perform_final_computation=False)

        # Flat losses keep iterate 0 as the best; patience stops at iterate 3.
        assert np.all(program.best_params == 0.0)
        assert np.all(program.final_params == 3.0)

    def test_early_stopped_program_runs_nothing_more(self, mocker):
        program = self._early_stopping_flat_loss_program(mocker, patience=1)
        program.run(perform_final_computation=False)
        iterations = program.current_iteration

        with pytest.warns(UserWarning, match="training has ended"):
            program.run(perform_final_computation=False)

        assert program.current_iteration == iterations

    def test_population_early_stop_keeps_final_params_one_dimensional(self, mocker):
        """A population's last iterate reduces to its best member, so the
        program can still be checkpointed."""
        program = self._create_program_with_mock_optimizer(
            mocker,
            seed=42,
            early_stopping=EarlyStopping(patience=1, min_delta=0.0),
            optimizer=self._create_mock_optimizer(mocker, n_param_sets=2),
        )
        program.max_iterations = 100
        n = program.n_params

        def optimize(cost_fn, initial_params, callback_fn, **kwargs):
            for i in range(100):
                x = np.stack([np.full(n, float(i)), np.full(n, i + 10.0)])
                callback_fn(OptimizeResult(x=x, fun=np.array([1.0, 0.5])))

        program.optimizer.optimize.side_effect = optimize

        program.run(perform_final_computation=False)

        np.testing.assert_array_equal(program.final_params, np.full(n, 11.0))
        VQACheckpoint.from_program(program)

    def test_final_computation_still_runs_after_early_stop(self, mocker):
        """Verify sample_solution is called after early stopping."""
        es = EarlyStopping(patience=2, min_delta=0.0)
        program = self._create_program_with_mock_optimizer(
            mocker, seed=42, early_stopping=es
        )
        program.max_iterations = 100

        mocker.patch.object(
            program, "_evaluate_cost_param_sets", return_value={0: -0.5}
        )
        self._setup_optimizer_with_flat_losses(program, mocker, n_iterations=100)
        mock_final = mocker.spy(program, "sample_solution")

        program.run()

        assert program.stop_reason == StopReason.PATIENCE_EXCEEDED
        mock_final.assert_called_once()


class TestRunBudgetIntegration(BaseVariationalQuantumAlgorithmTest):
    """Integration tests for ``run(budget=...)`` within the full run() loop."""

    def _create_spending_program(
        self, mocker, backend, max_iterations=100, shots=100, **kwargs
    ):
        """A program evaluating the cost once per iteration, spending ``shots``
        each (``None`` keeps the backend's real evaluation)."""

        def script(cost_fn, callback_fn, optimizer_kwargs):
            for _ in range(optimizer_kwargs["max_iterations"]):
                cost_fn(np.zeros(4))
                callback_fn(OptimizeResult(x=_X0, fun=np.asarray([-0.5])))
            return OptimizeResult(x=_X0[0], fun=-0.5)

        program = _scripted_program(mocker, backend, script, loss=None, **kwargs)
        program.max_iterations = max_iterations

        def spend(params, **_):
            program._total_device_shots += shots
            return {0: -0.5}

        if shots is not None:
            mocker.patch.object(program, "_evaluate_cost_param_sets", side_effect=spend)
        return program

    def test_device_shot_budget_stops_training_and_still_finalises(
        self, mocker, mock_backend
    ):
        program = self._create_spending_program(mocker, mock_backend)
        sample = mocker.spy(program, "sample_solution")

        program.run(budget=RunBudget(device_shots=300))

        assert program.current_iteration == 3
        assert program.stop_reason is StopReason.DEVICE_SHOTS_EXHAUSTED
        assert program.optimize_result.success is False
        assert (
            program.optimize_result.message
            == "Budget exhausted: device_shots_exhausted"
        )
        sample.assert_called_once()

        with pytest.warns(UserWarning, match=DEVICE_SHOTS_ENDED_PATTERN):
            program.run(perform_final_computation=False)

        assert program.current_iteration == 3

    def test_budget_counts_from_the_start_of_each_run(self, mocker, mock_backend):
        program = self._create_spending_program(mocker, mock_backend, max_iterations=2)
        program.run(perform_final_computation=False)

        program.run(
            max_iterations=10,
            budget=RunBudget(device_shots=300),
            perform_final_computation=False,
        )

        assert program.current_iteration == 5
        assert program.stop_reason is StopReason.DEVICE_SHOTS_EXHAUSTED

    def test_unspent_budget_leaves_the_run_unchanged(self, mocker, mock_backend):
        program = self._create_spending_program(mocker, mock_backend, max_iterations=4)

        program.run(
            budget=RunBudget(device_shots=10**6), perform_final_computation=False
        )

        assert program.current_iteration == 4
        assert program.stop_reason is None

    def test_device_shot_budget_counts_a_sampling_backends_real_shots(
        self, mocker, mock_backend
    ):
        program = self._create_spending_program(
            mocker, mock_backend, max_iterations=5, shots=None
        )

        program.run(budget=RunBudget(device_shots=1), perform_final_computation=False)

        assert program.current_iteration == 1
        assert program.stop_reason is StopReason.DEVICE_SHOTS_EXHAUSTED

    def test_a_wall_time_budget_stops_training_after_the_first_iteration(
        self, mocker, mock_backend
    ):
        program = self._create_spending_program(mocker, mock_backend, max_iterations=5)

        program.run(budget=RunBudget(wall_time=1e-9), perform_final_computation=False)

        assert program.current_iteration == 1
        assert program.stop_reason is StopReason.WALL_TIME_EXHAUSTED
        assert (
            program.optimize_result.message == "Budget exhausted: wall_time_exhausted"
        )

    def test_a_wall_time_budget_does_not_warn_on_an_expval_backend(
        self, mocker, make_maestro_simulator, recwarn
    ):
        program = self._create_spending_program(
            mocker, make_maestro_simulator(shots=100), max_iterations=2, shots=0
        )

        program.run(budget=RunBudget(wall_time=3600), perform_final_computation=False)

        assert not [w for w in recwarn if "RunBudget" in str(w.message)]
        assert program.stop_reason is None

    def test_device_shot_budget_warns_on_an_expval_backend(
        self, mocker, make_maestro_simulator
    ):
        program = self._create_spending_program(
            mocker, make_maestro_simulator(shots=100), max_iterations=3, shots=0
        )

        with pytest.warns(
            UserWarning,
            match=exact_match(build_analytic_budget_warning("MaestroSimulator")),
        ):
            program.run(
                budget=RunBudget(device_shots=1), perform_final_computation=False
            )

        assert program.total_device_shots == 0
        assert program.current_iteration == 3
        assert program.stop_reason is None

    def test_rejects_a_budget_that_is_not_a_run_budget(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)

        with pytest.raises(
            TypeError, match=exact_match("budget must be a RunBudget; got int.")
        ):
            program.run(budget=5)


class TestGradShiftRule(BaseVariationalQuantumAlgorithmTest):
    """Spec: a program's shift rule is built lazily from its parameter space."""

    def test_defaults_to_the_two_term_rule(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        shifts, _ = program._grad_shift_rule
        assert shifts.shape == (2 * program.n_params, program.n_params)

    def test_refuses_parameters_without_known_frequencies(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        mocker.patch.object(
            type(program),
            "_build_parameter_space",
            return_value=ParameterSpace(((1.0, 1), None, None, (1.0, 1))),
        )
        with pytest.raises(
            ContractViolation,
            match=exact_match(build_unknown_frequencies_message([1, 2])),
        ):
            program._grad_shift_rule

    def test_rejects_a_space_of_the_wrong_length(self, mocker):
        program = self._create_program_with_mock_optimizer(mocker)
        mocker.patch.object(
            type(program),
            "_build_parameter_space",
            return_value=ParameterSpace(((1.0, 1),)),
        )
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"SampleVQAProgram describes 1 parameters but has {program.n_params}."
            ),
        ):
            program.parameter_space


def _gradient_vqe(backend):
    return metric_compatible_vqe(backend, ScipyOptimizer(method=ScipyMethod.L_BFGS_B))


def _gradient_qaoa(backend, weights=(1.0, 1.0, 1.0, 1.0), **kwargs):
    graph = nx.cycle_graph(4)
    nx.set_edge_attributes(graph, dict(zip(graph.edges, weights)), "weight")
    return QAOA(
        MaxCutProblem(graph),
        n_layers=2,
        optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
        backend=backend,
        **kwargs,
    )


def _incommensurate_qaoa(backend, **kwargs):
    """Edge weights with an irrational ratio, which have no parameter-shift rule."""
    return _gradient_qaoa(backend, weights=(1.0, np.sqrt(2), 1.0, 1.0), **kwargs)


_FOLDING = ZNE(scale_factors=[1, 3])


def _folded_qaoa(backend, qem_protocol=_FOLDING):
    """A one-layer QAOA on a three-node path whose circuits ``qem_protocol`` folds."""
    return QAOA(
        MaxCutProblem(nx.path_graph(3)),
        n_layers=1,
        qem_protocol=qem_protocol,
        optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
        backend=backend,
    )


def _measure_folded_loss_variances(backend, qem_protocol=_FOLDING, **kwargs):
    """The loss variances of two parameter sets of :func:`_folded_qaoa`."""
    qaoa = _folded_qaoa(backend, qem_protocol)
    params = np.full((2, qaoa.n_layers * qaoa.n_params_per_layer), 0.3)
    params[1] += 0.4
    _, variances = qaoa._evaluate_cost_variances(params, **kwargs)
    return variances


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"shots": 4000}, id="fixed-shots"),
        pytest.param({"estimator_samples": 4000}, id="weighted-random"),
    ],
)
def test_zne_scales_the_loss_variance_by_its_squared_weights(
    make_maestro_simulator, kwargs
):
    backend = make_maestro_simulator(
        force_sampling=True, maestro_config=MaestroConfig(seed=7)
    )

    unmitigated = _measure_folded_loss_variances(backend, None, **kwargs)
    mitigated = _measure_folded_loss_variances(backend, **kwargs)

    # Linear extrapolation from scales 1 and 3 weighs them 1.5 and -0.5, and the
    # noiseless folded circuits spread alike, so the variance grows by 2.5.
    ratios = [mitigated[idx] / unmitigated[idx] for idx in (0, 1)]
    assert ratios == pytest.approx([2.5, 2.5], rel=0.1)


def test_loss_variance_scales_inversely_with_shots_under_zne(make_maestro_simulator):
    backend = make_maestro_simulator(
        force_sampling=True, maestro_config=MaestroConfig(seed=7)
    )

    few = _measure_folded_loss_variances(backend, shots=1000)
    many = _measure_folded_loss_variances(backend, shots=4000)

    ratios = [few[idx] / many[idx] for idx in (0, 1)]
    assert ratios == pytest.approx([4.0, 4.0], rel=0.3)


def _return_nothing(self, *args, **kwargs):
    return None


_DERIVATIVES_REQUIRED = (
    "overrides _evaluate_cost_param_sets, so it must also override _score_losses "
    "with its loss's value and slopes."
)
_CURVATURE_REQUIRED = (
    "overrides _score_losses, so it must also override _compute_loss_curvature "
    "with the loss's curvature (zeros for a loss linear in the cost values)."
)


class TestGradientFunction(BaseVariationalQuantumAlgorithmTest):
    """Spec: a program's gradients and Hessians match central differences of its loss,
    by adjoint jobs or by the parameter-shift rule."""

    @pytest.mark.parametrize(
        "method, submits_cost_circuits",
        [
            pytest.param(ScipyMethod.L_BFGS_B, False, id="l-bfgs-b"),
            pytest.param(ScipyMethod.BFGS, False, id="bfgs"),
            pytest.param(ScipyMethod.SLSQP, True, id="slsqp"),
        ],
    )
    def test_scipy_gradient_methods_submit_only_vjps_unless_they_need_the_loss_alone(
        self, mocker, default_test_simulator, method, submits_cost_circuits
    ):
        program = metric_compatible_vqe(default_test_simulator, ScipyOptimizer(method))
        submit_circuits = mocker.spy(default_test_simulator, "submit_circuits")
        submit_vjp = mocker.spy(default_test_simulator, "submit_vjp")

        program.run(max_iterations=3, perform_final_computation=False)

        submit_vjp.assert_called()
        assert (submit_circuits.call_count > 0) is submits_cost_circuits

    def test_losses_from_the_gradient_run_equal_the_cost_evaluation(
        self, default_test_simulator
    ):
        program = _gradient_vqe(default_test_simulator)
        param_sets = np.random.default_rng(7).uniform(-1.0, 1.0, (3, program.n_params))

        losses, _ = program._evaluate_losses_and_gradients(param_sets)

        np.testing.assert_allclose(
            losses,
            list(program._evaluate_cost_param_sets(param_sets).values()),
            rtol=0,
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "method, central_differences, atol",
        [
            pytest.param(
                lambda program, params: program._evaluate_gradients(params)[0],
                partial(central_difference_of_loss, step=1e-3),
                1e-5,
                id="gradient",
            ),
            pytest.param(
                lambda program, params: program._evaluate_hessian(params),
                central_difference_hessian_of_loss,
                1e-4,
                id="hessian",
            ),
        ],
    )
    def test_a_folded_noisy_qaoa_matches_central_differences(
        self, make_maestro_simulator, method, central_differences, atol
    ):
        """Its derivatives follow the rule of the circuits error mitigation folded."""
        program = _folded_qaoa(
            make_maestro_simulator(maestro_config=build_dephasing_config(3))
        )
        params = np.random.default_rng(7).uniform(-1.0, 1.0, program.n_params)

        np.testing.assert_allclose(
            method(program, params),
            central_differences(program, params),
            rtol=0,
            atol=atol,
        )

    @pytest.mark.parametrize(
        "build_config, qem_protocol, message",
        [
            pytest.param(
                partial(MaestroConfig, simulation_type="MatrixProductState"),
                None,
                build_unknown_frequencies_message([0, 2]),
                id="unknown-frequencies",
            ),
            pytest.param(
                partial(build_dephasing_config, 4),
                ZNE(scale_factors=[1, 3]),
                "The declared parameter-shift rule does not follow circuits that "
                "the pipeline's stages rewrote, whose frequencies are unknown.",
                id="declared-rule-for-folded-circuits",
            ),
        ],
    )
    @pytest.mark.parametrize("method", ["_evaluate_gradients", "_evaluate_hessian"])
    def test_a_shift_rule_that_does_not_apply_is_refused_before_any_submission(
        self,
        mocker,
        make_maestro_simulator,
        build_config,
        qem_protocol,
        message,
        method,
    ):
        backend = make_maestro_simulator(maestro_config=build_config())
        submissions = mocker.spy(backend, "submit_circuits")
        program = _incommensurate_qaoa(backend, qem_protocol=qem_protocol)

        with pytest.raises(ContractViolation, match=exact_match(message)):
            getattr(program, method)(np.zeros(program.n_params))

        submissions.assert_not_called()

    def test_the_fused_loss_and_gradient_takes_the_shot_budget_of_the_run(
        self, mocker, default_test_simulator
    ):
        program = _gradient_vqe(default_test_simulator)
        environments = mocker.spy(program, "_build_pipeline_env")

        program._evaluate_losses_and_gradients(np.zeros(program.n_params), shots=64)

        assert environments.call_args.kwargs["shots_override"] == 64

    @pytest.mark.parametrize(
        "make_program",
        [
            pytest.param(_gradient_vqe, id="vqe"),
            pytest.param(_gradient_qaoa, id="qaoa"),
            pytest.param(_incommensurate_qaoa, id="qaoa-without-a-shift-rule"),
        ],
    )
    def test_adjoint_gradient_is_one_circuit_and_the_loss_gradient(
        self, default_test_simulator, make_program
    ):
        program = make_program(default_test_simulator)
        params = np.random.default_rng(7).uniform(-1.0, 1.0, program.n_params)

        (gradient,) = program._evaluate_gradients(params)

        assert program.total_circuit_count == 1
        np.testing.assert_allclose(
            gradient, central_difference_of_loss(program, params), rtol=0, atol=1e-6
        )

    def test_a_backend_refusal_falls_back_to_the_shift_rule(
        self, make_maestro_simulator
    ):
        backend = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type="MatrixProductState")
        )
        program = _gradient_vqe(backend)
        params = np.random.default_rng(7).uniform(-1.0, 1.0, program.n_params)
        shifts, _ = program._grad_shift_rule

        (gradient,) = program._evaluate_gradients(params)

        assert program.total_circuit_count == len(shifts) + 1
        np.testing.assert_allclose(
            gradient, central_difference_of_loss(program, params), rtol=0, atol=1e-6
        )

    @pytest.mark.parametrize(
        "simulation_type",
        ["Statevector", "MatrixProductState"],
        ids=["adjoint", "shift-rule"],
    )
    def test_gradients_of_several_sets_match_each_set_alone(
        self, make_maestro_simulator, simulation_type
    ):
        program = _gradient_vqe(
            make_maestro_simulator(
                maestro_config=MaestroConfig(simulation_type=simulation_type)
            )
        )
        param_sets = np.random.default_rng(7).uniform(-1.0, 1.0, (3, program.n_params))

        gradients = program._evaluate_gradients(param_sets)

        np.testing.assert_allclose(
            gradients,
            np.vstack([program._evaluate_gradients(params) for params in param_sets]),
            rtol=0,
            atol=1e-9,
        )

    @pytest.mark.parametrize(
        "simulation_type, refuse_adjoint, method",
        [
            ("Statevector", False, "adjoint"),
            ("MatrixProductState", False, "parameter_shift"),
            ("Statevector", True, "parameter_shift"),
        ],
        ids=["adjoint", "shift-rule", "refused-adjoint"],
    )
    def test_gradient_method_names_how_the_gradients_were_computed(
        self, mocker, make_maestro_simulator, simulation_type, refuse_adjoint, method
    ):
        backend = make_maestro_simulator(
            maestro_config=MaestroConfig(simulation_type=simulation_type)
        )
        if refuse_adjoint:
            mocker.patch.object(
                backend, "submit_vjp", side_effect=VJPUnavailableError("refused")
            )
        program = _gradient_vqe(backend)

        program.run(max_iterations=2, perform_final_computation=False)

        result = program.optimize_result
        assert result.njev == result.nfev > 0
        assert result.gradient_method == method

    def test_stochastic_trotterisation_still_refuses_a_gradient(
        self, default_test_simulator
    ):
        qaoa = QAOA(
            MaxCutProblem(nx.path_graph(3)),
            trotterization_strategy=QDrift(sampling_budget=2, seed=42),
            optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
            backend=default_test_simulator,
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Pipeline derivatives cannot follow a sampling Trotterization: its "
                "sampled Hamiltonians differ from run to run."
            ),
        ):
            qaoa._evaluate_gradients(np.zeros(qaoa.n_params))

    @pytest.mark.parametrize(
        "overrides, message",
        [
            pytest.param(
                ("_evaluate_cost_param_sets",),
                _DERIVATIVES_REQUIRED,
                id="loss-evaluation",
            ),
            pytest.param(
                ("_evaluate_cost_param_sets", "_score_losses"),
                _CURVATURE_REQUIRED,
                id="loss-evaluation-and-scoring",
            ),
            pytest.param(
                ("_evaluate_cost_param_sets", "_compute_loss_curvature"),
                _DERIVATIVES_REQUIRED,
                id="loss-evaluation-and-curvature",
            ),
            pytest.param(("_score_losses",), _CURVATURE_REQUIRED, id="scoring"),
        ],
    )
    def test_overriding_the_loss_requires_its_derivatives(self, overrides, message):
        with pytest.raises(TypeError, match=exact_match(f"_Overriding {message}")):
            type(
                "_Overriding",
                (SampleVQAProgram,),
                {name: _return_nothing for name in overrides},
            )

    def test_an_override_of_the_whole_loss_interface_is_accepted(self):
        names = (
            "_evaluate_cost_param_sets",
            "_score_losses",
            "_compute_loss_curvature",
        )

        overriding = type(
            "_Overriding", (SampleVQAProgram,), dict.fromkeys(names, _return_nothing)
        )

        assert all(getattr(overriding, name) is _return_nothing for name in names)


class _ScriptedOptimizer(CheckpointableOptimizer):
    """An optimizer whose whole run is ``script(cost_fn, callback_fn, kwargs)``."""

    def __init__(self, script, n_param_sets=1, evaluators=None):
        self._script = script
        self._n_param_sets = n_param_sets
        self._evaluators = evaluators or {}

    @property
    def n_param_sets(self) -> int:
        return self._n_param_sets

    def optimize(self, cost_fn, initial_params=None, callback_fn=None, **kwargs):
        return self._script(cost_fn, callback_fn, kwargs)

    def get_config(self):
        return {}

    def _export_state(self):
        return OptimizerState(config={})

    def _import_state(self, state):
        pass

    def reset(self):
        pass

    def build_evaluators(self, program):
        return dict(self._evaluators)


_X0 = np.array([[0.1, 0.2, 0.3, 0.4]])
_X1 = np.array([[0.5, 0.6, 0.7, 0.8]])


def _iterations(*steps, final=None, then=None):
    """A script reporting each ``(x, fun, extra)`` step, then raising ``then`` or
    returning ``final`` (by default the last step, as a 1-D result)."""

    def script(cost_fn, callback_fn, kwargs):
        for x, fun, extra in steps:
            callback_fn(OptimizeResult(x=x, fun=np.asarray(fun), **extra))
        if then is not None:
            raise then
        if final is not None:
            return final
        x, fun, _ = steps[-1]
        return OptimizeResult(x=x[0], fun=fun[0])

    return script


def _evaluate_then(script):
    """``script`` preceded by a cost evaluation of two sets and one gradient."""

    def evaluate(cost_fn, callback_fn, kwargs):
        cost_fn(np.zeros((2, 4)))
        kwargs["jac"](np.zeros(4))
        return script(cost_fn, callback_fn, kwargs)

    return evaluate


def _scripted_program(mocker, backend, script, *, loss=-0.5, **kwargs):
    """A ``SampleVQAProgram`` driven by ``script``, every cost evaluating to
    ``loss`` (``None`` keeps the real evaluation)."""
    optimizer_kwargs = {
        key: kwargs.pop(key) for key in ("n_param_sets", "evaluators") if key in kwargs
    }
    program = SampleVQAProgram(
        circ_count=1,
        run_time=0.1,
        backend=backend,
        optimizer=_ScriptedOptimizer(script, **optimizer_kwargs),
        seed=7,
        **kwargs,
    )
    program.max_iterations = 5
    if loss is not None:
        mocker.patch.object(
            program,
            "_evaluate_cost_param_sets",
            side_effect=lambda params, **_: {
                i: loss for i in range(len(np.atleast_2d(params)))
            },
        )
    return program


def test_cost_fn_returns_a_python_float_for_a_single_vector(mocker, mock_backend):
    seen = {}

    def script(cost_fn, callback_fn, kwargs):
        seen["single"] = cost_fn(np.zeros(4))
        seen["batch"] = cost_fn(np.zeros((1, 4)))
        return _iterations((_X0, [-0.5], {}))(cost_fn, callback_fn, kwargs)

    _scripted_program(mocker, mock_backend, script).run(perform_final_computation=False)

    assert type(seen["single"]) is float
    assert seen["batch"].shape == (1,)


def test_optimizer_evaluators_reach_the_optimizer(mocker, mock_backend):
    """``jac`` is wrapped into the program's gradient function; every other
    evaluator is forwarded as is."""
    jac = mocker.Mock(return_value=np.ones(4))
    metric_fn = mocker.Mock()
    seen = {}

    def script(cost_fn, callback_fn, kwargs):
        seen.update(kwargs)
        seen["grad"] = kwargs["jac"](np.zeros(4))
        return _iterations((_X0, [-0.5], {}))(cost_fn, callback_fn, kwargs)

    program = _scripted_program(
        mocker,
        mock_backend,
        script,
        evaluators={"jac": jac, "metric_fn": metric_fn},
    )
    default_gradient = mocker.spy(program, "_evaluate_gradients")
    program.run(perform_final_computation=False)

    jac.assert_called_once()
    default_gradient.assert_not_called()
    np.testing.assert_array_equal(seen["grad"], np.ones(4))
    assert seen["metric_fn"] is metric_fn
    assert seen["jac"] is not jac
    assert "value_and_jac" not in seen


def test_an_optimizer_without_evaluators_receives_the_fused_loss_and_gradient(
    mocker, mock_backend
):
    seen = {}

    def script(cost_fn, callback_fn, kwargs):
        before = program._evaluation_counter
        seen["loss"], seen["grad"] = kwargs["value_and_jac"](np.zeros(4))
        seen["evaluations"] = program._evaluation_counter - before
        return _iterations((_X0, [-0.5], {}))(cost_fn, callback_fn, kwargs)

    program = _scripted_program(mocker, mock_backend, script)
    mocker.patch.object(
        program,
        "_evaluate_losses_and_gradients",
        return_value=(np.array([-0.5]), np.ones((1, 4))),
    )

    program.run(perform_final_computation=False)

    assert type(seen["loss"]) is float
    assert seen["loss"] == -0.5
    np.testing.assert_array_equal(seen["grad"], np.ones(4))
    assert seen["evaluations"] == 1


def test_the_fused_loss_and_gradient_passes_the_shot_budget_on(mocker, mock_backend):
    def script(cost_fn, callback_fn, kwargs):
        kwargs["value_and_jac"](np.zeros(4), shots=64)
        return _iterations((_X0, [-0.5], {}))(cost_fn, callback_fn, kwargs)

    program = _scripted_program(mocker, mock_backend, script)
    fused = mocker.patch.object(
        program,
        "_evaluate_losses_and_gradients",
        return_value=(np.array([-0.5]), np.ones((1, 4))),
    )

    program.run(perform_final_computation=False)

    assert fused.call_args.kwargs == {"shots": 64}


@pytest.mark.parametrize(
    "optimizer, expected",
    [
        (
            lambda: ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
            StopReason.GRADIENT_BELOW_THRESHOLD,
        ),
        (MonteCarloOptimizer, None),
    ],
    ids=["gradient-based", "gradient-free"],
)
def test_grad_norm_threshold_uses_the_reported_gradient(
    mocker, mock_backend, optimizer, expected
):
    """A gradient-free optimizer reports no gradient, so the threshold must not
    compare against one."""
    program = SampleVQAProgram(
        circ_count=1,
        run_time=0.1,
        backend=mock_backend,
        optimizer=optimizer(),
        seed=7,
        early_stopping=EarlyStopping(patience=50, grad_norm_threshold=1e-3),
    )
    mocker.patch.object(
        program,
        "_evaluate_cost_param_sets",
        side_effect=lambda params, **_: {
            i: float(np.sum((row - 1.0) ** 2))
            for i, row in enumerate(np.atleast_2d(params))
        },
    )
    mocker.patch.object(
        program,
        "_evaluate_losses_and_gradients",
        side_effect=lambda p, **_: (
            np.sum((np.atleast_2d(p) - 1.0) ** 2, axis=1),
            2.0 * (np.atleast_2d(p) - 1.0),
        ),
    )

    program.run(max_iterations=20, perform_final_computation=False)

    assert program.stop_reason is expected


@pytest.mark.parametrize(
    "track_best, expected", [(False, 2.0), (True, 1.0)], ids=["latest", "best"]
)
def test_track_best_flag_decides_which_iterate_is_kept(
    mocker, mock_backend, track_best, expected
):
    """An optimizer that reports ``track_best=False`` keeps its latest iterate as
    the best, even when an earlier one had a lower loss."""
    extra = {"track_best": track_best}
    script = _iterations(
        (_X0, [1.0], extra),
        (_X1, [2.0], extra),
        final=OptimizeResult(x=_X1[0], fun=np.nan),
    )
    program = _scripted_program(mocker, mock_backend, script)

    program.run(perform_final_computation=False)

    assert program.best_loss == expected
    np.testing.assert_array_equal(
        program.best_params, (_X1 if expected == 2.0 else _X0)[0]
    )


@pytest.mark.parametrize(
    "case, message, iterations",
    [
        ("stop-iteration", "Early stopping: Stopped", 1),
        ("patience", "Early stopping: patience_exceeded", 2),
        ("cancel", "Cancelled by user", 1),
    ],
)
def test_interrupted_run_records_the_best_so_far(
    mocker, mock_backend, case, message, iterations
):
    """However the optimizer is interrupted, ``optimize_result`` reports the best
    iterate seen and the evaluations spent, and the program counts the iterations
    spent, leaving the row's terminal status to the run scope's owner."""
    steps = [(_X0, [0.3], {}), (_X1, [0.3], {})]
    kwargs = {}
    if case == "stop-iteration":
        script = _iterations(steps[0], then=StopIteration())
    else:
        script = _iterations(*steps)
    if case == "patience":
        kwargs["early_stopping"] = EarlyStopping(patience=1)
    program = _scripted_program(
        mocker,
        mock_backend,
        _evaluate_then(script),
        evaluators={"jac": lambda params: np.zeros(4)},
        **kwargs,
    )
    events = []
    expected = (
        pytest.raises(ExecutionCancelledError, match=message)
        if case == "cancel"
        else contextlib.nullcontext()
    )
    bind = bind_cancelled_run_scope if case == "cancel" else bind_test_run_scope

    with expected, bind(events.append):
        program.run(perform_final_computation=False)

    result = program.optimize_result
    np.testing.assert_array_equal(result.x, _X0[0])
    assert type(result.fun) is float
    assert result.fun == 0.3
    assert (result.nfev, result.njev) == (2, 1)
    assert result.gradient_method == "parameter_shift"
    assert program.current_iteration == iterations
    assert "nit" not in result
    assert result.success is False
    assert result.message == message
    assert not any(isinstance(event, FinishEvent) for event in events)


@pytest.mark.parametrize(
    "early_stopping, extra, reason, success",
    [
        (EarlyStopping(patience=1), {}, StopReason.PATIENCE_EXCEEDED, False),
        (
            EarlyStopping(patience=100, grad_norm_threshold=1e-3),
            {"jac": np.zeros((1, 4))},
            StopReason.GRADIENT_BELOW_THRESHOLD,
            True,
        ),
        (
            EarlyStopping(patience=100, variance_window=2, variance_threshold=1.0),
            {},
            StopReason.COST_VARIANCE_SETTLED,
            False,
        ),
    ],
    ids=["patience", "gradient", "variance"],
)
def test_an_early_stop_succeeds_only_on_the_gradient_criterion(
    mocker, mock_backend, early_stopping, extra, reason, success
):
    """Patience and a settled variance show only that the loss stopped moving;
    a small gradient is a convergence test."""
    script = _iterations((_X0, [0.3], extra), (_X1, [0.3], extra))
    program = _scripted_program(
        mocker, mock_backend, script, early_stopping=early_stopping
    )

    program.run(perform_final_computation=False)

    assert program.stop_reason is reason
    assert program.optimize_result.success is success
    assert program.optimize_result.message == f"Early stopping: {reason.value}"


def test_an_optimizer_reason_ends_training(mocker, mock_backend):
    script = _iterations(
        (_X0, [0.3], {}),
        final=OptimizeResult(
            x=_X0[0],
            fun=0.3,
            success=False,
            stop_reason=StopReason.SHOT_BUDGET_EXHAUSTED,
            message="Optimisation terminated: total_shots budget exhausted.",
        ),
    )
    program = _scripted_program(mocker, mock_backend, script)

    program.run(perform_final_computation=False)

    assert program.stop_reason is StopReason.SHOT_BUDGET_EXHAUSTED
    with pytest.warns(UserWarning, match="stopped: shot_budget_exhausted"):
        program.run(max_iterations=10, perform_final_computation=False)
    assert program.current_iteration == 1


def test_all_nan_iterate_still_leaves_one_parameter_vector(mocker, mock_backend):
    population = np.arange(8, dtype=float).reshape(2, 4)
    script = _iterations((population, [np.nan, np.nan], {}), then=StopIteration())
    program = _scripted_program(mocker, mock_backend, script, n_param_sets=2)

    program.run(perform_final_computation=False)

    assert program.final_params.shape == (4,)
    np.testing.assert_array_equal(program.final_params, population[0])


def test_checkpointed_run_without_any_iteration_succeeds(
    mocker, mock_backend, tmp_path
):
    """An optimizer that returns before reporting an iteration leaves nothing to
    checkpoint, which must not fail the run."""
    script = _iterations(final=OptimizeResult(x=np.zeros(4), fun=0.5))
    program = _scripted_program(mocker, mock_backend, script)

    program.run(
        checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path),
        perform_final_computation=False,
    )

    assert program.optimize_result.fun == 0.5
    assert list_checkpoints(tmp_path) == []


def test_run_progress_events_are_keyed_to_the_program(mocker, mock_backend):
    program = _scripted_program(mocker, mock_backend, _iterations((_X0, [-0.5], {})))
    events = []

    with bind_test_run_scope(events.append):
        program.run(perform_final_computation=False)

    assert events
    assert all(isinstance(event, ProgressEvent) for event in events)
    assert {event.progress_key for event in events} == {program._progress_key}


def test_resources_used_count_each_run_alone(mocker, mock_backend):
    def script(cost_fn, callback_fn, kwargs):
        cost_fn(np.zeros(4))
        return _iterations((_X0, [-0.5], {}))(cost_fn, callback_fn, kwargs)

    program = _scripted_program(mocker, mock_backend, script)

    def spend(params, **_):
        program._total_circuit_count += 3
        program._total_device_shots += 300
        program._total_backend_jobs += 2
        return {0: -0.5}

    program._evaluate_cost_param_sets.side_effect = spend

    for max_iterations in (1, 2):
        program.run(max_iterations=max_iterations, perform_final_computation=False)
        result = program.optimize_result
        assert (
            result.circuits_used,
            result.device_shots_used,
            result.backend_jobs_used,
        ) == (3, 300, 2)
