# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QAOAProblem protocol — base class for all QAOA-compatible problems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Any, Literal
from warnings import warn

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.hamiltonians import x_mixer
from divi.hamiltonians._term_ops import (
    _require_qiskit_num_qubits,
    _spo_to_qiskit_basis_gates,
    to_spo,
)
from divi.qprog.initial_states import InitialState, SuperpositionState
from divi.qprog.mixins import SolutionEntry


def place_by_coupling(
    prog_ids: Sequence[Hashable],
    groups: Sequence[Iterable[int]],
    edges: Iterable[tuple[int, int, float]],
) -> list[Hashable]:
    """``prog_ids`` in placement order: the first, then always the one whose
    group is most strongly coupled (summed ``|w|``) to those already placed.

    ``groups[i]`` holds the variable positions of ``prog_ids[i]`` and ``edges``
    are ``(u, v, w)`` over positions; ties keep the given order.
    """
    if not groups:
        return []
    owner = {position: g for g, members in enumerate(groups) for position in members}
    link = np.zeros((len(groups), len(groups)))
    for u, v, w in edges:
        a, b = owner.get(u), owner.get(v)
        if a is not None and b is not None and a != b:
            link[a, b] += abs(w)
            link[b, a] += abs(w)
    order = [0]
    placed = np.zeros(len(groups), dtype=bool)
    placed[0] = True
    pull = link[0].copy()
    for _ in range(len(groups) - 1):
        nxt = int(np.argmax(np.where(placed, -np.inf, pull)))
        order.append(nxt)
        placed[nxt] = True
        pull += link[nxt]
    return [prog_ids[i] for i in order]


class QAOAProblem(ABC):
    """Base class for all QAOA-compatible problems.

    Subclasses must implement the abstract properties that provide
    the ingredients QAOA needs.  Default implementations of
    ``mixer_hamiltonian``, ``recommended_initial_state``, ``is_feasible``,
    ``repair_infeasible_bitstring``, and ``compute_energy`` are provided and
    can be overridden.
    """

    @property
    @abstractmethod
    def cost_hamiltonian(self) -> SparsePauliOp:
        """The cost Hamiltonian encoding the optimisation objective."""

    @property
    def mixer_hamiltonian(self) -> SparsePauliOp:
        """Mixer Hamiltonian for exploring the solution space.

        Defaults to the standard X mixer over the cost Hamiltonian qubits,
        suitable for unconstrained binary optimisation. Override this for
        constrained feasible subspaces or problem-specific mixers.
        """
        return x_mixer(_require_qiskit_num_qubits(self.cost_hamiltonian.num_qubits))

    def apply_mixer(self, circuit: QuantumCircuit, beta, qubits: Sequence[int]) -> None:
        """Append one mixer layer ``exp(-i·beta·H_M)`` to ``circuit`` on ``qubits``.

        Defaults to :attr:`mixer_hamiltonian`, one Pauli rotation per term in
        term order. Override to apply the mixer as gates without building its
        Hamiltonian.
        """
        _spo_to_qiskit_basis_gates(
            circuit, to_spo(self.mixer_hamiltonian), beta, qubits
        )

    def mixer_parameter_frequency(self) -> tuple[float, int] | None:
        """The mixer angle's ``(omega, order)``, where tighter than its gates
        show; ``None`` (default) derives it from them."""
        return None

    @property
    def _applies_mixer_as_gates(self) -> bool:
        """Whether :meth:`apply_mixer` builds its layer without :attr:`mixer_hamiltonian`."""
        return False

    @property
    @abstractmethod
    def decode_fn(self) -> Callable[[str], Any]:
        """Map a measurement bitstring to a domain-level solution.

        Bitstrings use **left-to-right** qubit ordering: the character at
        index *i* corresponds to qubit *i* of the cost Hamiltonian.
        """

    @property
    def recommended_initial_state(self) -> InitialState:
        """Recommended initial quantum state for this problem.

        Defaults to :class:`~divi.qprog.initial_states.SuperpositionState` (ground state of the
        standard X mixer).
        """
        return SuperpositionState()

    @property
    def wire_labels(self) -> tuple:
        """Qubit-position-ordered labels for the cost Hamiltonian.

        Defaults to dense ``range(num_qubits)``. Override for problems whose
        users expect domain-level identifiers (e.g. graph node names) at
        ``QAOA._circuit_wires`` and through ``decode_fn``.
        """
        return tuple(
            range(_require_qiskit_num_qubits(self.cost_hamiltonian.num_qubits))
        )

    def is_feasible(self, bitstring: str) -> bool:
        """Check whether a bitstring represents a feasible solution.

        Defaults to ``True`` (unconstrained).
        """
        return True

    def repair_infeasible_bitstring(
        self, bitstring: str
    ) -> tuple[str, Any, float | None]:
        """Repair an infeasible bitstring into a feasible one.

        Returns:
            A three-element tuple ``(repaired_bitstring, decoded, energy)``:

            - **repaired_bitstring**: The feasible bitstring after repair.
            - **decoded**: Domain-level solution (e.g. tour list, routes),
              or ``None`` if unavailable.
            - **energy**: Objective value of the repaired solution,
              or ``None`` if unknown.

        The default implementation returns the bitstring unchanged.
        """
        return bitstring, None, None

    def _solution_key(self, bitstring: str) -> Hashable:
        """Identifies ``bitstring``'s solution, ignoring auxiliary bits such as slack.

        Defaults to ``bitstring`` itself.
        """
        return bitstring

    def _feasible_solution_keys(
        self, bitstrings: Sequence[str]
    ) -> list[Hashable | None]:
        """Solution key of each feasible bitstring, ``None`` for an infeasible one.

        Override with a vectorised evaluation where the problem allows one.
        """
        return [
            self._solution_key(bitstring) if self.is_feasible(bitstring) else None
            for bitstring in bitstrings
        ]

    def _compute_energies(self, bitstrings: Sequence[str]) -> Sequence[float | None]:
        """:meth:`compute_energy` of each bitstring.

        Override with a vectorised evaluation where the problem allows one.
        """
        return [self.compute_energy(bitstring) for bitstring in bitstrings]

    def _rank_feasible(
        self,
        solutions: Iterable[tuple[str, float]],
        feasibility: Literal["filter", "repair"],
        decode: Callable[[str], Any] | None,
    ) -> list[SolutionEntry]:
        """Feasible ``(bitstring, prob)`` samples ranked by energy, then probability.

        Infeasible bitstrings are dropped (``"filter"``) or repaired
        (``"repair"``), and repairs that stay infeasible are dropped. Samples of
        the same solution are merged, summing their probabilities, under the
        most probable sample's bitstring. Ties rank by bitstring.
        """
        ordered = sorted(solutions, key=lambda s: (-s[1], s[0]))
        keys = self._feasible_solution_keys([bitstring for bitstring, _ in ordered])
        first: dict[Hashable, tuple[str, Any, float | None]] = {}
        total: defaultdict[Hashable, float] = defaultdict(float)
        unscored: list[Hashable] = []
        for (bitstring, prob), key in zip(ordered, keys):
            if key is None:
                if feasibility != "repair":
                    continue
                bitstring, repaired, energy = self.repair_infeasible_bitstring(
                    bitstring
                )
                if not self.is_feasible(bitstring):
                    continue
                key = self._solution_key(bitstring)
                first.setdefault(key, (bitstring, repaired if decode else None, energy))
            elif key not in first:
                decoded = decode(bitstring) if decode else None
                first[key] = (bitstring, decoded, None)
                unscored.append(key)
            total[key] += prob
        if ordered and not first:
            warn(
                f"feasibility={feasibility!r} kept none of the {len(ordered)} "
                "sampled solutions: none is feasible.",
                UserWarning,
                stacklevel=3,
            )
        scored = dict(
            zip(
                unscored,
                self._compute_energies([first[key][0] for key in unscored]),
                strict=True,
            )
        )
        return sorted(
            (
                SolutionEntry(bitstring, total[key], decoded, scored.get(key, energy))
                for key, (bitstring, decoded, energy) in first.items()
            ),
            key=lambda s: (
                s.energy if s.energy is not None else float("inf"),
                -s.prob,
                s.bitstring,
            ),
        )

    def compute_energy(self, bitstring: str) -> float | None:
        """Evaluate the objective energy for a bitstring.

        Defaults to ``None`` (unknown).
        """
        return None

    @property
    def _scoring_hamiltonian(self) -> SparsePauliOp:
        """The diagonal Hamiltonian that scores solutions."""
        return self.cost_hamiltonian

    # ------------------------------------------------------------------
    # Decomposition hooks (override to enable partitioned workflows)
    # ------------------------------------------------------------------

    def decompose(self) -> dict[Hashable, QAOAProblem]:
        """Decompose this problem into sub-problems for partitioned solving.

        Returns a dict mapping program IDs to sub-problems. Program IDs must
        be hashable and stable because later partitioning hooks receive the
        same IDs when extending candidates into a global solution.

        Raises:
            NotImplementedError: If the subclass does not support decomposition.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support decomposition. "
            "Override decompose() to enable partitioning workflows."
        )

    def _has_reproducible_decomposition(self) -> bool:
        """Whether repeated decomposition preserves program-slot meaning."""
        return True

    candidate_feasibility: Literal["ignore", "filter", "repair"] = "ignore"
    """``feasibility`` that partition aggregation passes to each partition
    program's ``get_top_solutions``; ``"ignore"`` passes none, so candidates
    rank by probability."""

    def order_partitions(self, prog_ids: Sequence[Hashable]) -> list[Hashable]:
        """Order in which aggregation places the partitions.

        Defaults to ``prog_ids`` as given.
        """
        return list(prog_ids)

    def initial_solution_size(self) -> int:
        """Size of the global solution vector (e.g. number of graph nodes)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement initial_solution_size()."
        )

    def extend_solution(
        self,
        current_solution: Sequence[int],
        prog_id: Hashable,
        candidate_decoded: Sequence[int],
    ) -> list[int]:
        """Map a sub-solution's decoded bits into the global solution vector.

        ``prog_id`` is one of the keys returned by :meth:`decompose`.
        Must return a **new** list — do not mutate *current_solution*.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement extend_solution()."
        )

    def evaluate_global_solution(self, solution: Sequence[int]) -> float:
        """Score a complete global solution for beam search.

        Lower scores are better. Problems with maximisation objectives should
        usually return a negated score here, then expose the natural objective
        value from :meth:`postprocess_candidates`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement evaluate_global_solution()."
        )

    def postprocess_candidates(
        self, candidates: Sequence[tuple[float, list[int]]], *, strict: bool = False
    ) -> list[tuple[Any, float]]:
        """Post-process raw partition-aggregation candidates.

        Args:
            candidates: Beam-search ``(score, solution)`` pairs, where
                ``score`` is the value returned by
                :meth:`evaluate_global_solution` and lower is better.
            strict: If supported by a constrained problem, reject invalid raw
                solutions instead of repairing them. The default implementation
                ignores this flag.

        Returns:
            Problem-specific ``(result, objective_value)`` tuples ready to
            return from partitioned aggregation APIs. The objective value uses
            the problem's public convention, which may differ from the
            beam-search score. Default: ``(solution, score)``.
        """
        return [(solution, score) for score, solution in candidates]
