# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QAOAProblem protocol — base class for all QAOA-compatible problems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from heapq import nsmallest
from typing import Any, Literal
from warnings import warn

import numpy as np
import numpy.typing as npt
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi._warnings import find_outside_divi_stacklevel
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


def _build_rank_key(
    energy: float | None, prob: float, bitstring: str
) -> tuple[float, float, str]:
    """Sort key ranking by energy (unknown last), then probability, then bitstring."""
    return (energy if energy is not None else float("inf"), -prob, bitstring)


def _build_selection_bitstring(selected: Iterable[int], n_bits: int) -> str:
    """Bitstring of ``n_bits`` with a ``1`` at each position in ``selected``."""
    chosen = set(selected)
    return "".join("1" if i in chosen else "0" for i in range(n_bits))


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

        Defaults to :attr:`~divi.qprog.problems.QAOAProblem.mixer_hamiltonian`, one Pauli rotation per term in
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
        """Whether :meth:`apply_mixer` builds its layer without :attr:`~divi.qprog.problems.QAOAProblem.mixer_hamiltonian`."""
        return False

    @property
    @abstractmethod
    def decode_fn(self) -> Callable[[str], Any]:
        """Map an assignment bitstring to a domain-level solution.

        An assignment holds one bit per decision variable, left to right; see
        :meth:`extract_assignments`.
        """

    def extract_assignments(self, bitstrings: Sequence[str]) -> list[str]:
        """The decision-variable assignment of each measured bitstring.

        Feasibility, energy, repair and :attr:`~divi.qprog.problems.QAOAProblem.decode_fn` all take assignments.
        Defaults to the measured bitstrings themselves, one bit per qubit;
        override when qubits also carry auxiliary bits such as slack.
        """
        return list(bitstrings)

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
        """Check whether an assignment bitstring is a feasible solution.

        Defaults to ``True`` (unconstrained).
        """
        return True

    def repair_infeasible_bitstring(
        self, bitstring: str
    ) -> tuple[str, Any, float | None]:
        """Repair an infeasible assignment bitstring into a feasible one.

        Returns:
            A three-element tuple ``(repaired_bitstring, decoded, energy)``:

            - **repaired_bitstring**: The feasible assignment after repair.
            - **decoded**: Domain-level solution (e.g. tour list, routes),
              or ``None`` if unavailable.
            - **energy**: Objective value of the repaired solution,
              or ``None`` if unknown.

        The default implementation returns the bitstring unchanged.
        """
        return bitstring, None, None

    def _solution_key(self, bitstring: str) -> Hashable:
        """Identifies the domain solution of an assignment, for merging samples.

        Defaults to ``bitstring`` itself.
        """
        return bitstring

    def _feasible_mask(
        self, bitstrings: Sequence[str]
    ) -> Sequence[bool] | npt.NDArray[np.bool_]:
        """Whether each assignment is feasible.

        Override with a vectorised evaluation where the problem allows one.
        """
        if type(self).is_feasible is QAOAProblem.is_feasible:
            return [True] * len(bitstrings)
        return [self.is_feasible(bitstring) for bitstring in bitstrings]

    def _compute_energies(
        self, bitstrings: Sequence[str], n: int | None = None
    ) -> Sequence[float | None]:
        """:meth:`compute_energy` of each bitstring.

        Only the ``n`` lowest (all for ``None``) must be exact; an override may
        estimate the others, provided each estimate stays above them. Override
        with a vectorised evaluation where the problem allows one.
        """
        return [self.compute_energy(bitstring) for bitstring in bitstrings]

    def _rank_feasible(
        self,
        solutions: Iterable[tuple[str, float]],
        feasibility: Literal["filter", "repair"],
        decode: Callable[[str], Any] | None,
        n: int | None = None,
    ) -> list[SolutionEntry]:
        """The ``n`` best feasible ``(bitstring, prob)`` samples (all for
        ``None``), ranked by energy, then probability.

        Infeasible bitstrings are dropped (``"filter"``) or repaired
        (``"repair"``), and repairs that stay infeasible are dropped. Samples of
        the same solution are merged, summing their probabilities, under the
        most probable sample's bitstring. Ties rank by bitstring.
        """
        ordered = sorted(solutions, key=lambda s: (-s[1], s[0]))
        bitstrings = [bitstring for bitstring, _ in ordered]
        feasible = self._feasible_mask(bitstrings)
        repairs: dict[int, tuple[str, Any, float | None]] = {}
        if feasibility == "repair" and (
            type(self).repair_infeasible_bitstring
            is not QAOAProblem.repair_infeasible_bitstring
        ):
            infeasible = [i for i, ok in enumerate(feasible) if not ok]
            attempts = [
                self.repair_infeasible_bitstring(bitstrings[i]) for i in infeasible
            ]
            kept = self._feasible_mask([attempt[0] for attempt in attempts])
            repairs = {i: a for i, a, ok in zip(infeasible, attempts, kept) if ok}

        first: dict[Hashable, tuple[str, Any, float | None]] = {}
        total: defaultdict[Hashable, float] = defaultdict(float)
        unscored: list[Hashable] = []
        for i, (bitstring, prob) in enumerate(ordered):
            if feasible[i]:
                key = self._solution_key(bitstring)
                if key not in first:
                    first[key] = (bitstring, None, None)
                    unscored.append(key)
            elif i in repairs:
                bitstring, repaired, energy = repairs[i]
                key = self._solution_key(bitstring)
                first.setdefault(key, (bitstring, repaired, energy))
            else:
                continue
            total[key] += prob
        if ordered and not first:
            warn(
                f"feasibility={feasibility!r} kept none of the {len(ordered)} "
                "sampled solutions: none is feasible.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        scored = dict(
            zip(
                unscored,
                self._compute_energies([first[key][0] for key in unscored], n),
                strict=True,
            )
        )
        candidates = [
            (scored.get(key, energy), key, bitstring)
            for key, (bitstring, _, energy) in first.items()
        ]
        ranked = nsmallest(
            len(candidates) if n is None else n,
            candidates,
            key=lambda c: _build_rank_key(c[0], total[c[1]], c[2]),
        )
        entries = []
        for energy, key, bitstring in ranked:
            if decode is None:
                decoded = None
            elif key in scored:
                decoded = decode(bitstring)
            else:
                decoded = first[key][1]
            entries.append(SolutionEntry(bitstring, total[key], decoded, energy))
        return entries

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
        self,
        candidates: Sequence[tuple[float, list[int], float]],
        *,
        strict: bool = False,
    ) -> list[SolutionEntry]:
        """Post-process raw partition-aggregation candidates.

        Args:
            candidates: ``(score, solution, prob)`` triples from aggregation;
                ``score`` is :meth:`evaluate_global_solution`, lower is better.
            strict: If supported by a constrained problem, reject invalid raw
                solutions instead of repairing them. The default implementation
                ignores this flag.

        Returns:
            One :class:`~divi.qprog.mixins.SolutionEntry` per distinct
            solution, as :meth:`_merge_entries` builds them. Default: the
            vector as bitstring and decoded value, the score as energy.
        """
        return self._merge_entries(
            (
                ("".join(map(str, solution)), prob, score)
                for score, solution, prob in candidates
            ),
            decode=lambda bitstring: list(map(int, bitstring)),
        )

    def _merge_entries(
        self,
        samples: Iterable[tuple[str, float, float | None]],
        decode: Callable[[str], Any],
    ) -> list[SolutionEntry]:
        """Entries from ``(bitstring, prob, energy)`` samples, merged by
        :meth:`_solution_key` with summed probabilities, ranked by energy then
        probability."""
        probs: defaultdict[str, float] = defaultdict(float)
        energies: dict[str, float | None] = {}
        for bitstring, prob, energy in samples:
            probs[bitstring] += prob
            energies.setdefault(bitstring, energy)
        first: dict[Hashable, str] = {}
        total: defaultdict[Hashable, float] = defaultdict(float)
        for bitstring in sorted(probs, key=lambda b: (-probs[b], b)):
            key = self._solution_key(bitstring)
            first.setdefault(key, bitstring)
            total[key] += probs[bitstring]
        entries = [
            SolutionEntry(bitstring, total[key], decode(bitstring), energies[bitstring])
            for key, bitstring in first.items()
        ]
        return sorted(
            entries, key=lambda e: _build_rank_key(e.energy, e.prob, e.bitstring)
        )
