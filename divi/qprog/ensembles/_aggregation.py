# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Strategies for aggregating per-partition solutions into a global solution.

A :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` solves a decomposed
problem by running one
quantum program per partition. Each program yields a ranked list of candidate
bitstrings for its own variables; an :class:`AggregationStrategy` stitches those
per-partition candidates into scored global solutions.

Two strategies are provided:

- :class:`BeamSearchStrategy` — left-to-right beam search over partitions.
- :class:`HierarchicalStrategy` — divide-and-conquer beam that delays cross-group
  commitment via a pairwise merge tree.
"""

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from heapq import nsmallest
from operator import itemgetter
from typing import Any

from divi._warnings import find_outside_divi_stacklevel
from divi.qprog.mixins import SolutionEntry, SolutionSamplingMixin

ExtendFn = Callable[[list[int], Any, SolutionEntry], list[int]]
EvaluateFn = Callable[[list[int]], float]

_score = itemgetter(0)


def _distinct(entries):
    """Yield entries whose solution has not appeared yet, so repeats take no beam slots."""
    seen = set()
    for entry in entries:
        key = tuple(entry[1])
        if key not in seen:
            seen.add(key)
            yield entry


def _fetch_candidates(
    prog_id: Any,
    program: SolutionSamplingMixin,
    n: int,
    candidate_kwargs: Mapping[str, Any],
) -> list[SolutionEntry]:
    """The top ``n`` decoded candidates of ``program``; warns when there are none."""
    candidates = program.get_top_solutions(
        n=n, include_decoded=True, **candidate_kwargs
    )
    if not candidates:
        warnings.warn(
            f"Partition {prog_id!r} returned no candidates; its variables keep "
            "their initial values in every aggregated solution.",
            UserWarning,
            stacklevel=find_outside_divi_stacklevel(),
        )
    return candidates


class AggregationStrategy(ABC):
    """Combines per-partition candidates into scored global solutions."""

    def aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        **candidate_kwargs: Any,
    ) -> list[tuple[float, list[int], float]]:
        """Aggregate per-partition candidates into scored global solutions.

        Args:
            programs: Mapping of program IDs to executed solution-sampling
                programs.
            initial_solution: Starting global solution vector (typically all zeros).
            extend_fn: ``(current_solution, prog_id, candidate) -> extended_solution``;
                splices a partition's candidate into the global vector.
            evaluate_fn: ``(solution) -> float``. Lower is better.
            **candidate_kwargs: Passed to every program's ``get_top_solutions``.

        Returns:
            Retained ``(score, solution, prob)`` triples, best first; ``prob``
            multiplies the chosen candidates' probabilities.
        """
        return self._aggregate(
            programs, initial_solution, extend_fn, evaluate_fn, candidate_kwargs
        )

    @abstractmethod
    def _aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int], float]]:
        """Aggregate as :meth:`aggregate` describes."""


@dataclass(frozen=True)
class BeamSearchStrategy(AggregationStrategy):
    """Left-to-right beam search over partitions.

    At each partition step, every retained partial solution is extended by every
    fetched candidate, all extensions are scored, and only the best ``beam_width``
    are kept. ``beam_width=1`` is greedy. Setting both ``beam_width`` and
    ``n_partition_candidates`` to ``None`` disables beam pruning and requests up to
    :math:`2^{20}` candidates from each partition.

    Args:
        beam_width: Partial solutions kept per step, which bounds the solutions
            returned. ``None`` keeps all. Defaults to 256.
        n_partition_candidates: Candidates to fetch from each partition. Defaults
            to 6. ``None`` fetches
            ``beam_width`` candidates when the beam is bounded; when both settings
            are ``None``, it requests up to :math:`2^{20}` measured candidates.
            When set explicitly, this value is independent of ``beam_width``: the
            beam retains *combinations* of per-partition choices, so over ``P``
            partitions it can hold up to ``n_partition_candidates ** P`` entries.
            Pinning this below a wide beam is the cheap way to widen the search,
            since it keeps the branching factor small.
        allow_skip: Also keep each partial solution unchanged at every partition
            step, so a partition may stay at its value in ``initial_solution``
            instead of taking one of its candidates. Useful when leaving a
            partition untouched is often best (e.g. an all-zero portfolio
            partition). Defaults to False.
    """

    beam_width: int | None = 256
    n_partition_candidates: int | None = 6
    allow_skip: bool = False

    def __post_init__(self):
        if self.beam_width is not None and self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1 or None, got {self.beam_width}")
        if self.n_partition_candidates is not None and self.n_partition_candidates < 1:
            raise ValueError(
                "n_partition_candidates must be >= 1 or None, got "
                f"{self.n_partition_candidates}"
            )

    def _aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int], float]]:
        beam_width = self.beam_width
        n_fetch = self.n_partition_candidates or beam_width or 2**20

        initial_list = list(initial_solution)
        beam: list[tuple[float, list[int], float]] = [
            (evaluate_fn(initial_list), initial_list, 1.0)
        ]

        for prog_id, program in programs.items():
            candidates = _fetch_candidates(prog_id, program, n_fetch, candidate_kwargs)
            if not candidates:
                continue

            def extensions():
                for score, partial_solution, partial_prob in beam:
                    if self.allow_skip:
                        yield score, partial_solution, partial_prob
                    for candidate in candidates:
                        extended = extend_fn(partial_solution, prog_id, candidate)
                        yield (
                            evaluate_fn(extended),
                            extended,
                            partial_prob * candidate.prob,
                        )

            step = _distinct(extensions()) if self.allow_skip else extensions()
            if beam_width is None:
                beam = sorted(step, key=_score)
            else:
                beam = nsmallest(beam_width, step, key=_score)

        return beam


# (score, solution, prob, selections) — selections records the (prog_id, candidate)
# choices that built the solution, so a merge can rebuild it through extend_fn
# rather than assuming anything about how candidates map onto the solution vector.
_PoolEntry = tuple[float, list[int], float, list[tuple[Any, SolutionEntry]]]


@dataclass(frozen=True)
class HierarchicalStrategy(AggregationStrategy):
    """Divide-and-conquer beam that delays cross-group commitment.

    Partitions are split into groups of ``group_size``. Each group is solved
    independently with a beam of width ``max_per_group`` (so within a group this is
    *not* an exhaustive product — it is a pruned beam). The resulting group pools are
    then combined in a pairwise merge tree, re-scoring and pruning at each level. A
    merge rebuilds each combined solution by replaying both groups' candidate
    selections through ``extend_fn``, so combination semantics stay entirely with
    the problem (any ``extend_fn`` encoding works; nothing here assumes a particular
    "unset" value or that partitions own disjoint indices).

    Compared to a single left-to-right beam, deferring cross-group commitment lets
    each group retain prefixes that a global beam would prune early.

    Cost: a merge scores every pair of participating pool entries, so its work
    grows with the *square* of the per-merge fan-in. Use ``merge_width`` to cap
    it below ``max_per_group``.

    Limitations:

    - Groups take consecutive programs in the order they are given;
      :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` passes them in
      the problem's ``order_partitions`` order, which places coupled partitions
      next to each other. Coupling outside a group only counts at merge time.
    - Cross-group interactions in ``evaluate_fn`` (e.g. penalties spanning
      partitions in different groups) are invisible during per-group pruning and
      only surface at merge time.

    The output format matches :class:`BeamSearchStrategy`:
    ``(score, solution, prob)`` triples sorted ascending by score (lower is
    better).

    Args:
        group_size: Maximum partitions per group.
        k_per_partition: Candidates to fetch from each partition.
        max_per_group: Solutions kept per group and merge level, which bounds
            the solutions returned; the main quality/cost dial.
        merge_width: Maximum entries from each pool that participate in a merge's
            Cartesian product, bounding per-merge cost to ``merge_width`` squared.
            ``None`` (default) uses all ``max_per_group`` entries.
    """

    group_size: int = 4
    k_per_partition: int = 20
    max_per_group: int = 200
    merge_width: int | None = None

    def __post_init__(self):
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")
        if self.k_per_partition < 1:
            raise ValueError(
                f"k_per_partition must be >= 1, got {self.k_per_partition}"
            )
        if self.max_per_group < 1:
            raise ValueError(f"max_per_group must be >= 1, got {self.max_per_group}")
        if self.merge_width is not None and self.merge_width < 1:
            raise ValueError(
                f"merge_width must be >= 1 or None, got {self.merge_width}"
            )

    def _aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int], float]]:
        cap = self.max_per_group
        merge_width = self.merge_width
        initial_list = list(initial_solution)

        prog_ids = list(programs.keys())
        if not prog_ids:
            return [(evaluate_fn(initial_list), initial_list, 1.0)]

        candidates_by_prog: dict[Any, list[SolutionEntry]] = {
            pid: _fetch_candidates(
                pid, programs[pid], self.k_per_partition, candidate_kwargs
            )
            for pid in prog_ids
        }

        groups = [
            prog_ids[i : i + self.group_size]
            for i in range(0, len(prog_ids), self.group_size)
        ]

        def _extend_pool(
            base_pool: list[_PoolEntry], pid: Any, cap: int
        ) -> list[_PoolEntry]:
            """Extend each base entry with every candidate from *pid*."""
            cands = candidates_by_prog[pid]
            if not cands:
                return base_pool

            def extensions():
                for _, solution, prob, selections in base_pool:
                    for candidate in cands:
                        new_sol = extend_fn(solution, pid, candidate)
                        yield (
                            evaluate_fn(new_sol),
                            new_sol,
                            prob * candidate.prob,
                            selections + [(pid, candidate)],
                        )

            return nsmallest(cap, extensions(), key=_score)

        group_pools: list[list[_PoolEntry]] = []
        for group in groups:
            pool: list[_PoolEntry] = [
                (evaluate_fn(initial_list), initial_list, 1.0, [])
            ]
            for pid in group:
                pool = _extend_pool(pool, pid, cap)
            group_pools.append(pool)

        # Pairwise merge tree. A merge rebuilds each combined solution by replaying
        # pool B's selections through `extend_fn` onto each of pool A's solutions,
        # so the combination obeys whatever encoding `extend_fn` uses rather than a
        # hardcoded bit overlay. (Overlapping indices, if a problem ever produces
        # them, resolve to last-writer-wins in merge order.) Only the top
        # `merge_width` entries from each pool enter the Cartesian product.
        while len(group_pools) > 1:
            next_level: list[list[_PoolEntry]] = []
            for i in range(0, len(group_pools), 2):
                if i + 1 >= len(group_pools):
                    next_level.append(group_pools[i])
                    continue

                pool_a, pool_b = group_pools[i], group_pools[i + 1]

                def merged_entries():
                    for _, sol_a, prob_a, sel_a in pool_a[:merge_width]:
                        for _, _, prob_b, sel_b in pool_b[:merge_width]:
                            combined = list(sol_a)
                            for pid, candidate in sel_b:
                                combined = extend_fn(combined, pid, candidate)
                            yield (
                                evaluate_fn(combined),
                                combined,
                                prob_a * prob_b,
                                sel_a + sel_b,
                            )

                next_level.append(nsmallest(cap, merged_entries(), key=_score))

            group_pools = next_level

        return [(score, solution, prob) for score, solution, prob, _ in group_pools[0]]
