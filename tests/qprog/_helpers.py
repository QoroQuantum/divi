# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared program stubs and pipeline stages for ``qprog`` tests."""

from io import StringIO

import numpy as np
from rich.console import Console

from divi.pipeline import BundleStage, StageOutput, group_by_base_key, reduce_mean
from divi.qprog.quantum_program import QuantumProgram
from divi.reporting._events import ProgressEvent
from divi.reporting._session import ProgressSession
from divi.reporting._state import ProgressState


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


def central_difference_of_loss(program, params, step=1e-4):
    """Central differences of ``program``'s loss at ``params``, one per parameter."""
    rows = np.vstack(
        [params + step * np.eye(len(params)), params - step * np.eye(len(params))]
    )
    losses = np.array(list(program._evaluate_cost_param_sets(rows).values()))
    return (losses[: len(params)] - losses[len(params) :]) / (2 * step)


def central_difference_hessian_of_loss(program, params, step=1e-3):
    """Central differences of :func:`central_difference_of_loss` at ``params``,
    symmetrised."""
    hessian = np.array(
        [
            central_difference_of_loss(program, params + step * unit, step)
            - central_difference_of_loss(program, params - step * unit, step)
            for unit in np.eye(len(params))
        ]
    ) / (2 * step)
    return (hessian + hessian.T) / 2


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

    def reduce(self, results, env, token):
        return reduce_mean(group_by_base_key(results, self.axis_name, indexed=False))


class RecordingProgressSession(ProgressSession):
    """Real direct session that also records its typed input events."""

    def __init__(self, state: ProgressState) -> None:
        super().__init__(
            state,
            lambda _state, _affected: None,
            lambda: None,
            console=Console(file=StringIO()),
        )
        self.emitted: list[ProgressEvent] = []

    def emit(self, event: ProgressEvent) -> None:
        self.emitted.append(event)
        super().emit(event)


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
