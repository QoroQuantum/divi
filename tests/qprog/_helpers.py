# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared program stubs and pipeline stages for ``qprog`` tests."""

from functools import partial

import numpy as np

from divi.pipeline import BundleStage, StageOutput, average_values
from divi.qprog import RunBudget
from divi.qprog.quantum_program import QuantumProgram
from divi.reporting._events import ProgressEvent
from divi.reporting._state import ProgressState
from tests._helpers import (
    compute_central_difference_gradient,
    compute_central_difference_hessian,
)


def build_unknown_frequencies_message(unknown: list[int]) -> str:
    """The ``ContractViolation`` text for parameters ``unknown`` lacking frequencies."""
    return (
        f"Parameters {unknown} have no known frequencies: each drives a gate "
        "outside the supported rotations, enters an angle non-linearly or through "
        "another symbol, carries incommensurate frequencies, or is a cost angle "
        "under stochastic or approximate trotterisation. Use an optimizer that "
        "does not need them, such as SPSA, or adjoint differentiation for "
        "gradients."
    )


DEVICE_SHOTS_ENDED_PATTERN = r"training has ended \(stopped: device_shots_exhausted\)"


def build_analytic_budget_warning(backend_name: str) -> str:
    """The warning for a device-shot budget on an analytic backend ``backend_name``."""
    return (
        "RunBudget(device_shots=...) is set but backend "
        f"{backend_name} computes expectation values analytically "
        "(supports_expval=True), so training submits no device shots. Use a "
        "sampling backend, e.g. MaestroSimulator(force_sampling=True), to "
        "budget them."
    )


def measure_shots_per_iteration(run, *args) -> int:
    """Device shots one iteration submits: what ``run(*args, budget=...)`` spends
    before a one-shot budget stops it after the first iteration."""
    return run(*args, budget=RunBudget(device_shots=1)).total_device_shots


def _evaluate_losses(program, points) -> np.ndarray:
    """``program``'s loss at each of ``points``, from one evaluation."""
    losses = program._evaluate_cost_param_sets(points)
    return np.array([losses[index] for index in range(len(points))])


def central_difference_of_loss(program, params, step=1e-4):
    """Central differences of ``program``'s loss at ``params``, one per parameter."""
    return compute_central_difference_gradient(
        partial(_evaluate_losses, program), params, step
    )


def central_difference_hessian_of_loss(program, params, step=1e-3):
    """Central differences of ``program``'s loss at ``params``, two per pair of
    parameters."""
    return compute_central_difference_hessian(
        partial(_evaluate_losses, program), params, step
    )


class ReplicaBundleStage(BundleStage):
    """Fans every circuit body out into two replicas and averages the results."""

    def __init__(self):
        super().__init__(name="replica")

    @property
    def axis_name(self):
        return "replica"

    @property
    def consumes_dag_bodies(self):
        return False

    def expand(self, batch, env):
        return StageOutput(
            batch={
                key: meta.set_circuit_bodies(
                    tuple(
                        ((*tag, (self.axis_name, i)), dag)
                        for tag, dag in meta.circuit_bodies
                        for i in range(2)
                    )
                )
                for key, meta in batch.items()
            }
        )

    def reduce(self, results, env, token, *, key):
        return average_values(list(results.values()))


class _RecordingSession:
    """Synchronous session double that retains real reducer behaviour."""

    def __init__(self, state: ProgressState):
        self.state = state
        self.events: list[ProgressEvent] = []
        self.closed = False

    def emit(self, event: ProgressEvent) -> None:
        self.events.append(event)
        self.state.apply(event)

    def close(self) -> None:
        self.closed = True


def restore_iteration_checkpoint(program, checkpoint_dir, subdirectory=None):
    """Restore an iteration checkpoint onto ``program``, as ensemble recovery does."""
    path, state = type(program)._load_checkpoint_state(checkpoint_dir, subdirectory)
    program._restore_loaded_checkpoint(path, state)
    return program


class _FakeRunResult:
    """Mimics a program instance returned by run() for mocked futures."""

    def __init__(self, circuit_count: int, run_time: float):
        self._total_circuit_count = circuit_count
        self._total_run_time = run_time


class _StubProgram(QuantumProgram):
    """Base for ProgramEnsemble test programs.

    Stubs the abstract methods and tracks a ``_ran`` flag; subclasses
    implement only ``run()`` (and any extra constructor args they need).
    """

    def __init__(self, *, backend, **kwargs):
        super().__init__(backend=backend, **kwargs)
        self._ran = False

    def has_results(self) -> bool:
        return self._ran

    def _generate_circuits(self, **kwargs):
        return []

    def _post_process_results(self, results):
        pass


class SimpleTestProgram(_StubProgram):
    """A simple mock program whose ``run()`` assigns preset counter values."""

    def __init__(self, circ_count: int, run_time: float, *, backend, **kwargs):
        super().__init__(backend=backend, **kwargs)
        self.circ_count = circ_count
        self.run_time = run_time

    def run(self):
        self._total_circuit_count = self.circ_count
        self._total_run_time = self.run_time
        self._ran = True
        return self


class FailingTestProgram(_StubProgram):
    """A mock program whose ``run()`` always raises."""

    def __init__(self, message: str = "program boom", *, backend, **kwargs):
        super().__init__(backend=backend, **kwargs)
        self.message = message

    def run(self):
        raise RuntimeError(self.message)
