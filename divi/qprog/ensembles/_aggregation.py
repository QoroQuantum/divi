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

from divi.qprog.mixins import SolutionEntry, SolutionSamplingMixin

ExtendFn = Callable[[list[int], Any, SolutionEntry], list[int]]
EvaluateFn = Callable[[list[int]], float]

_score = itemgetter(0)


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
            stacklevel=3,
        )
    return candidates


class AggregationStrategy(ABC):
    """Combines per-partition candidates into scored global solutions.

    Subclasses implement the abstract aggregation step, which receives the
    executed programs plus the problem-specific hooks needed to build and
    score global solutions, and returns ``(score, solution)`` pairs best
    first; ``top_n`` is validated before it is called.
    """

    def aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        top_n: int | None = 1,
        **candidate_kwargs: Any,
    ) -> list[tuple[float, list[int]]]:
        """Aggregate per-partition candidates into the top-N global solutions.

        Args:
            programs: Mapping of program IDs to executed solution-sampling
                programs.
            initial_solution: Starting global solution vector (typically all zeros).
            extend_fn: ``(current_solution, prog_id, candidate) -> extended_solution``;
                splices a partition's candidate into the global vector.
            evaluate_fn: ``(solution) -> float``. Lower is better.
            top_n: Maximum number of solutions to return. ``None`` returns every
                solution the strategy retains; ``0`` returns an empty list.
            **candidate_kwargs: Passed to every program's ``get_top_solutions``.

        Returns:
            List of ``(score, solution)`` tuples sorted ascending by score
            (best first), with at most ``top_n`` entries.

        Raises:
            ValueError: If ``top_n`` is negative.
        """
        if top_n is not None and top_n < 0:
            raise ValueError(f"top_n must be non-negative, got {top_n}")
        return self._aggregate(
            programs, initial_solution, extend_fn, evaluate_fn, top_n, candidate_kwargs
        )

    @abstractmethod
    def _aggregate(
        self,
        programs: Mapping[Any, SolutionSamplingMixin],
        initial_solution: Sequence[int],
        extend_fn: ExtendFn,
        evaluate_fn: EvaluateFn,
        top_n: int | None,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int]]]:
        """Aggregate as :meth:`aggregate` describes, for a validated ``top_n``."""


@dataclass(frozen=True)
class BeamSearchStrategy(AggregationStrategy):
    """Left-to-right beam search over partitions.

    At each partition step, every retained partial solution is extended by every
    fetched candidate, all extensions are scored, and only the best ``beam_width``
    are kept. ``beam_width=1`` is greedy. Setting both ``beam_width`` and
    ``n_partition_candidates`` to ``None`` disables beam pruning and requests up to
    :math:`2^{20}` candidates from each partition.

    Args:
        beam_width: Maximum candidates to retain per partition step. ``None`` keeps
            all extensions formed from the fetched partition candidates. Defaults to
            256 and is internally bumped to at least ``top_n`` so the beam can return
            enough solutions.
        n_partition_candidates: Candidates to fetch from each partition. Defaults to
            6 and is internally bumped to at least ``top_n``. ``None`` fetches
            ``beam_width`` candidates when the beam is bounded; when both settings
            are ``None``, it requests up to :math:`2^{20}` measured candidates.
            When set explicitly, this value is independent of ``beam_width``: the
            beam retains *combinations* of per-partition choices, so over ``P``
            partitions it can hold up to ``n_partition_candidates ** P`` entries.
            Pinning this below a wide beam is the cheap way to widen the search,
            since it keeps the branching factor small.
    """

    beam_width: int | None = 256
    n_partition_candidates: int | None = 6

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
        top_n: int | None,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int]]]:
        # Ensure the beam retains enough candidates for top_n.
        wanted = top_n or 0
        beam_width = self.beam_width
        if beam_width is not None:
            beam_width = max(beam_width, wanted)

        n_partition_candidates = self.n_partition_candidates
        if n_partition_candidates is not None:
            n_fetch = max(n_partition_candidates, wanted)
        elif beam_width is not None:
            n_fetch = beam_width
        else:
            n_fetch = 2**20  # exhaustive

        initial_list = list(initial_solution)
        beam: list[tuple[float, list[int]]] = [
            (evaluate_fn(initial_list), initial_list)
        ]

        for prog_id, program in programs.items():
            candidates = _fetch_candidates(prog_id, program, n_fetch, candidate_kwargs)
            if not candidates:
                continue

            def extensions():
                for _, partial_solution in beam:
                    for candidate in candidates:
                        extended = extend_fn(partial_solution, prog_id, candidate)
                        yield evaluate_fn(extended), extended

            if beam_width is None:
                beam = sorted(extensions(), key=_score)
            else:
                beam = nsmallest(beam_width, extensions(), key=_score)

        return beam[:top_n]


# (score, solution, selections) — selections records the (prog_id, candidate)
# choices that built the solution, so a merge can rebuild it through extend_fn
# rather than assuming anything about how candidates map onto the solution vector.
_PoolEntry = tuple[float, list[int], list[tuple[Any, SolutionEntry]]]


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
    grows with the *square* of the per-merge fan-in. ``max_per_group`` is held
    fixed across all stages and is **not** inflated by ``top_n`` — ``top_n`` only
    widens the final slice, which adds no extra scoring. Use ``merge_width`` to cap
    the per-merge fan-in below ``max_per_group``.

    Limitations:

    - Groups take consecutive programs in the order they are given;
      :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` passes them in
      the problem's ``order_partitions`` order, which places coupled partitions
      next to each other. Coupling outside a group only counts at merge time.
    - Cross-group interactions in ``evaluate_fn`` (e.g. penalties spanning
      partitions in different groups) are invisible during per-group pruning and
      only surface at merge time.

    The output format matches :class:`BeamSearchStrategy`: ``(score, solution)``
    pairs sorted ascending (lower is better).

    Args:
        group_size: Maximum partitions per group.
        k_per_partition: Candidates to fetch from each partition.
        max_per_group: Maximum solutions retained per group and per merge level;
            the main quality/cost dial. Drives the per-merge cost; not inflated by
            ``top_n``.
        merge_width: Maximum entries from each pool that participate in a merge's
            Cartesian product, bounding per-merge cost to ``merge_width`` squared.
            ``None`` (default) uses all ``max_per_group`` entries. Setting it below
            ``top_n`` can limit how many distinct solutions are returnable.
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
        top_n: int | None,
        candidate_kwargs: Mapping[str, Any],
    ) -> list[tuple[float, list[int]]]:
        # Search width is fixed; top_n only widens the *final* pool (a sort+slice
        # that adds no scoring), so it never inflates the per-stage cost.
        search_cap = self.max_per_group
        result_cap = max(self.max_per_group, top_n or 0)
        merge_width = self.merge_width
        initial_list = list(initial_solution)

        prog_ids = list(programs.keys())
        if not prog_ids:
            return [(evaluate_fn(initial_list), initial_list)][:top_n]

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
                for _, solution, selections in base_pool:
                    for candidate in cands:
                        new_sol = extend_fn(solution, pid, candidate)
                        yield (
                            evaluate_fn(new_sol),
                            new_sol,
                            selections + [(pid, candidate)],
                        )

            return nsmallest(cap, extensions(), key=_score)

        # Solve each group independently with a beam of width `search_cap`. When a
        # single group produces the final result (no merges), its last step keeps
        # `result_cap` so the call can still serve `top_n`.
        single_group = len(groups) == 1
        group_pools: list[list[_PoolEntry]] = []
        for group in groups:
            pool: list[_PoolEntry] = [(evaluate_fn(initial_list), initial_list, [])]
            for step, pid in enumerate(group):
                last_step = single_group and step == len(group) - 1
                pool = _extend_pool(pool, pid, result_cap if last_step else search_cap)
            group_pools.append(pool)

        # Pairwise merge tree. A merge rebuilds each combined solution by replaying
        # pool B's selections through `extend_fn` onto each of pool A's solutions,
        # so the combination obeys whatever encoding `extend_fn` uses rather than a
        # hardcoded bit overlay. (Overlapping indices, if a problem ever produces
        # them, resolve to last-writer-wins in merge order.) Only the top
        # `merge_width` entries from each pool enter the Cartesian product; the
        # final level retains `result_cap` so the call can serve `top_n`.
        while len(group_pools) > 1:
            final_level = len(group_pools) <= 2
            out_cap = result_cap if final_level else search_cap
            next_level: list[list[_PoolEntry]] = []
            for i in range(0, len(group_pools), 2):
                if i + 1 >= len(group_pools):
                    next_level.append(group_pools[i])
                    continue

                pool_a, pool_b = group_pools[i], group_pools[i + 1]

                def merged_entries():
                    for _, sol_a, sel_a in pool_a[:merge_width]:
                        for _, _, sel_b in pool_b[:merge_width]:
                            combined = list(sol_a)
                            for pid, candidate in sel_b:
                                combined = extend_fn(combined, pid, candidate)
                            yield evaluate_fn(combined), combined, sel_a + sel_b

                next_level.append(nsmallest(out_cap, merged_entries(), key=_score))

            group_pools = next_level

        return [(score, solution) for score, solution, _ in group_pools[0][:top_n]]
