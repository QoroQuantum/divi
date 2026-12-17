# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from qiskit.circuit import Parameter
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.circuits._types import ResultFormat

__all__ = [
    "OBSERVABLE_OVERRIDE",
    "QEMProtocol",
]

#: Type alias for QEM context data passed between expand and reduce.
#: A plain dict carrying protocol-specific side-channel information.
QEMContext = dict

#: Optional ``QEMContext`` key. A ``tuple[SparsePauliOp, ...]`` that
#: replaces the observable on the emitted circuits, so the measurement stage
#: reports one value per entry instead of one per originally-requested
#: observable. A protocol that sets it owns the remapping: its ``reduce`` still
#: returns one value per *requested* observable. An override that drops an
#: observable's identity terms loses its constant.
OBSERVABLE_OVERRIDE = "observable_override"


class QEMProtocol(ABC):
    """Abstract base class for Quantum Error Mitigation protocols.

    Subclasses implement two methods that mirror the pipeline's
    expand/reduce lifecycle:

    * ``expand`` — given a Qiskit :class:`~qiskit.dagcircuit.DAGCircuit`
      and the observable tuple being measured, return the DAGs to execute
      on quantum hardware and a ``QEMContext`` carrying any classically-
      computed side-channel data needed during postprocessing.
    * ``reduce`` — given the context from ``expand`` and the quantum
      results, produce a ``list[float]`` of per-observable mitigated
      expectation values.

    The observable flows through as a ``tuple[SparsePauliOp, ...]`` and is
    forwarded to whichever stage needs its structure. A protocol that needs
    the measurement stage to report finer-grained values than the caller
    asked for sets the ``OBSERVABLE_OVERRIDE`` key on its context; ``reduce``
    then maps those values back to one per requested observable.
    """

    #: Number of Pauli-twirling samples requested by the protocol; ``0`` means
    #: no twirling.
    n_twirls: int = 0

    #: Whether ``expand`` needs concrete parameter values rather than symbolic
    #: circuit parameters.
    requires_bound_params: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Protocol name."""

    @abstractmethod
    def expand(
        self,
        dag: DAGCircuit,
        observable: Sequence[SparsePauliOp] | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[DAGCircuit, ...], QEMContext]:
        """Generate DAGs and classical context for error mitigation.

        The input ``dag`` is consumed by this method: implementations may
        mutate it, and callers must not retain it expecting the original
        state.

        Args:
            dag: Circuit to mitigate.
            observable: ``tuple[SparsePauliOp, ...]`` (one entry per
                expectation value being measured), or ``None``.
            rng: Generator for any random choice the protocol makes. In a
                program's pipeline it is the program's own, seeded by the
                program's ``seed``. Overrides must accept it.
        """

    def dry_expand(
        self,
        dag: DAGCircuit,
        observable: Sequence[SparsePauliOp] | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[DAGCircuit, ...], QEMContext]:
        """Analytic counterpart to :meth:`expand` used by dry-run pipelines.

        Must emit the **same number of DAGs** as :meth:`expand` would on the
        same input and populate any context keys that
        :meth:`~divi.pipeline.stages.QEMStage.introspect` inspects
        (``n_rotations``, ``n_paths``, ``symbolic``) so dry-run reports
        render correctly. Implementations
        should skip any computation that only matters at reduction time —
        classical simulation, weight evaluation, deep-copying the DAG for
        each scale factor, etc.

        The default implementation falls back to :meth:`expand`, which is
        correct but not necessarily fast; override on expensive protocols
        (e.g. QuEPP's Clifford simulation).
        """
        return self.expand(dag, observable, rng=rng)

    @abstractmethod
    def reduce(
        self,
        quantum_results: Sequence[Any],
        context: QEMContext,
    ) -> list[float]:
        """Combine quantum results with classical context into mitigated values.

        Returns a ``list[float]`` of per-observable mitigated values.
        ``quantum_results`` is ordered along the QEM axis; each entry is
        itself a ``list[float]`` of per-observable expectation values from
        :class:`~divi.pipeline.stages.MeasurementStage`.
        """

    def compute_jacobian(
        self, quantum_results: Sequence[Any], context: QEMContext
    ) -> np.ndarray:
        """The derivative of each value :meth:`reduce` returns in each number of
        ``quantum_results``, shaped ``(n_values, *results.shape)``, with
        ``context`` held fixed. A protocol that does not override it is
        differentiated numerically; one that overrides :meth:`reduce` overrides
        this too."""
        raise NotImplementedError

    def compute_parameter_jacobian(
        self,
        quantum_results: Sequence[Any],
        context: QEMContext,
        parameter_values: Mapping[Parameter, float],
    ) -> np.ndarray | None:
        """The derivative of each value :meth:`reduce` returns in each of the
        circuit's parameters through ``context``, at ``parameter_values`` with
        ``quantum_results`` held fixed, shaped ``(n_values, n_parameters)`` with
        columns in the order of ``parameter_values``; ``None`` when ``context``
        does not depend on the parameters, as by default. ``context`` is the one
        :meth:`expand` returned, before :meth:`bind_parameters`. A protocol that
        overrides :meth:`bind_parameters` overrides this and
        :meth:`compute_jacobian` too."""
        return None

    def bind_parameters(
        self, context: QEMContext, parameter_values: Mapping[Parameter, float]
    ) -> QEMContext:
        """``context`` with whatever depends on the circuit's parameters
        evaluated at ``parameter_values``, as :meth:`reduce` takes it; unchanged
        by default. Must not modify ``context``."""
        return context

    def reject_curvature(self) -> None:
        """Refuse second derivatives; never by default.

        Raises:
            ValueError: If the protocol has no Hessian.
        """

    def reject_derivative(self) -> None:
        """Refuse to be differentiated: by default when :attr:`requires_bound_params`,
        since the circuits then change with the parameters.

        Raises:
            ValueError: If the protocol cannot be differentiated.
        """
        if self.requires_bound_params:
            raise ValueError(
                f"{type(self).__name__} needs bound parameters, so its circuits "
                "change with the parameters and it cannot be differentiated."
            )

    def applies_to(self, result_format: ResultFormat) -> bool:
        """Whether this protocol is applicable to ``result_format`` (``True`` for
        every format by default; protocols meaningful only for some override).

        Applicability is distinct from doing work: a no-op protocol is vacuously
        applicable, while pipeline assembly decides whether a protocol requires
        a QEM stage.
        """
        return True


class _NoMitigation(QEMProtocol):
    """A dummy default mitigation protocol — pass the circuit through."""

    @property
    def name(self) -> str:
        return "NoMitigation"

    def expand(
        self,
        dag: DAGCircuit,
        observable: Sequence[SparsePauliOp] | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[DAGCircuit, ...], QEMContext]:
        return (dag,), {}

    def reduce(
        self,
        quantum_results: Sequence[Any],
        context: QEMContext,
    ) -> list[float]:
        if len(quantum_results) == 0:
            raise RuntimeError("NoMitigation received an empty results sequence.")
        if len(quantum_results) > 1:
            raise RuntimeError("NoMitigation class received multiple partial results.")
        only = quantum_results[0]
        if np.ndim(only) > 0:
            return [float(v) for v in only]
        return [float(only)]
