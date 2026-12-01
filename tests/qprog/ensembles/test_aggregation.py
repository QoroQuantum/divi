# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from divi.qprog.ensembles import BeamSearchStrategy, HierarchicalStrategy
from divi.qprog.mixins import SolutionEntry
from tests._helpers import exact_match

# ──────────────────────────────────────────────────────────────────────
#  Helpers: lightweight mock VQA programs for testing
# ──────────────────────────────────────────────────────────────────────


_NO_CANDIDATES_WARNING = "Partition 'A' returned no candidates"


class _MockProgram:
    """Minimal mock that implements get_top_solutions."""

    def __init__(self, candidates: list[SolutionEntry]):
        self._candidates = candidates

    def get_top_solutions(self, n=10, *, include_decoded=False, **kwargs):
        return self._candidates[:n]


# ──────────────────────────────────────────────────────────────────────
#  Simple extend / evaluate functions for testing
# ──────────────────────────────────────────────────────────────────────


def _sum_evaluate(solution):
    """Simple evaluator: sum of the solution vector (lower is better)."""
    return sum(solution)


def _neg_sum_evaluate(solution):
    """Evaluator where higher sums are better: returns -sum (lower is better)."""
    return -sum(solution)


def _write_extend(variable_maps):
    """Returns an extend_fn that writes decoded bits into global positions."""

    def extend(current, prog_id, candidate):
        result = list(current)
        for local_idx, global_idx in enumerate(variable_maps[prog_id]):
            result[global_idx] = int(candidate.decoded[local_idx])
        return result

    return extend


class _CountingEval:
    """Wraps an evaluate_fn and counts how many times it is called."""

    def __init__(self, fn):
        self._fn = fn
        self.calls = 0

    def __call__(self, solution):
        self.calls += 1
        return self._fn(solution)


# ──────────────────────────────────────────────────────────────────────
#  Program / candidate builders
# ──────────────────────────────────────────────────────────────────────


def _mock_programs(candidates_by_id):
    """Build a ``{id: _MockProgram(candidates)}`` mapping from candidate lists."""
    return {
        pid: _MockProgram(candidates) for pid, candidates in candidates_by_id.items()
    }


def _binary_candidates(prob_one=0.9, prob_zero=0.1):
    """Two single-bit candidates: decoded ``[1]`` (prob_one) and ``[0]`` (prob_zero)."""
    return [
        SolutionEntry(bitstring="1", prob=prob_one, decoded=[1]),
        SolutionEntry(bitstring="0", prob=prob_zero, decoded=[0]),
    ]


def _single_var_programs(n):
    """``n`` single-variable partitions, each offering candidates [1] and [0]."""
    programs = _mock_programs({f"P{i}": _binary_candidates(0.6, 0.4) for i in range(n)})
    var_maps = {f"P{i}": [i] for i in range(n)}
    return programs, var_maps


# ──────────────────────────────────────────────────────────────────────
#  Strategy wrappers: drive a strategy's ``aggregate`` from test inputs
# ──────────────────────────────────────────────────────────────────────


def beam_search_top_n(
    programs,
    initial_solution,
    extend_fn,
    evaluate_fn,
    beam_width=None,
    n_partition_candidates=None,
    top_n=1,
):
    """Test-local shorthand wrapping BeamSearchStrategy.aggregate."""
    strategy = BeamSearchStrategy(
        beam_width=beam_width, n_partition_candidates=n_partition_candidates
    )
    return strategy.aggregate(
        programs, initial_solution, extend_fn, evaluate_fn, top_n=top_n
    )


def beam_search_aggregate(*args, **kwargs):
    """``beam_search_top_n`` reduced to the single best solution vector."""
    return beam_search_top_n(*args, **kwargs)[0][1]


def hierarchical_top_n(
    programs,
    initial_solution,
    extend_fn,
    evaluate_fn,
    top_n=1,
    group_size=4,
    k_per_partition=20,
    max_per_group=200,
    merge_width=None,
):
    """Test-local shorthand wrapping HierarchicalStrategy.aggregate."""
    strategy = HierarchicalStrategy(
        group_size=group_size,
        k_per_partition=k_per_partition,
        max_per_group=max_per_group,
        merge_width=merge_width,
    )
    return strategy.aggregate(
        programs, initial_solution, extend_fn, evaluate_fn, top_n=top_n
    )


def hierarchical_aggregate(*args, **kwargs):
    """``hierarchical_top_n`` reduced to the single best solution vector."""
    return hierarchical_top_n(*args, **kwargs)[0][1]


# ──────────────────────────────────────────────────────────────────────
#  Tests
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"beam_width": 0}, "beam_width must be >= 1"),
        ({"beam_width": -1}, "beam_width must be >= 1"),
        (
            {"beam_width": 1, "n_partition_candidates": 0},
            "n_partition_candidates must be >= 1",
        ),
        (
            {"beam_width": 1, "n_partition_candidates": -3},
            "n_partition_candidates must be >= 1",
        ),
    ],
    ids=[
        "beam_width_zero",
        "beam_width_negative",
        "n_partition_candidates_zero",
        "n_partition_candidates_negative",
    ],
)
def test_beam_search_invalid_params_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        beam_search_aggregate(
            programs={},
            initial_solution=[0],
            extend_fn=lambda c, p, s: c,
            evaluate_fn=lambda s: 0.0,
            **kwargs,
        )


def _three_var_cost_table():
    """Objective whose optimum hides behind a prefix a width-2 beam prunes.

    Prefix scores (third variable still at 0) rank ``(1,1)`` third, so a beam of
    width 2 discards it, yet ``(1,1,1)`` is the global minimum.
    """
    return {
        (0, 0, 0): 0.0,
        (1, 0, 0): -5.0,
        (0, 1, 0): -4.0,
        (1, 1, 0): -3.0,
        (0, 0, 1): 1.0,
        (1, 0, 1): -6.0,
        (0, 1, 1): -5.0,
        (1, 1, 1): -20.0,
    }


def test_beam_width_above_n_partition_candidates_is_allowed():
    """A beam wider than the per-partition candidate pool is a valid search."""
    programs, var_maps = _single_var_programs(3)

    results = beam_search_top_n(
        programs=programs,
        initial_solution=[0, 0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_sum_evaluate,
        beam_width=8,
        n_partition_candidates=2,
    )

    assert results and len(results[0][1]) == 3


def test_wide_beam_over_narrow_candidate_pool_beats_matched_width():
    """Beam capacity is ``n_partition_candidates ** partitions``, so widening the
    beam alone — without fetching more candidates — finds strictly better solutions."""
    cost_table = _three_var_cost_table()

    def evaluate(solution):
        return cost_table[tuple(solution)]

    programs, var_maps = _single_var_programs(3)
    kwargs = dict(
        programs=programs,
        initial_solution=[0, 0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=evaluate,
        n_partition_candidates=2,
    )

    matched = beam_search_aggregate(**kwargs, beam_width=2)
    wide = beam_search_aggregate(**kwargs, beam_width=8)

    assert evaluate(wide) < evaluate(matched)
    assert wide == [1, 1, 1]


def test_fetch_count_follows_n_partition_candidates_not_beam_width(mocker):
    """The branching factor stays ``n_partition_candidates`` when the beam is wider."""
    programs, var_maps = _single_var_programs(2)
    spies = {
        pid: mocker.spy(program, "get_top_solutions")
        for pid, program in programs.items()
    }

    beam_search_aggregate(
        programs=programs,
        initial_solution=[0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_sum_evaluate,
        beam_width=16,
        n_partition_candidates=2,
    )

    for spy in spies.values():
        spy.assert_called_once_with(n=2, include_decoded=True)


def test_beam_wider_than_reachable_returns_only_reachable_solutions():
    """Unreachable beam slots stay empty rather than being padded."""
    programs, var_maps = _single_var_programs(1)

    results = beam_search_top_n(
        programs=programs,
        initial_solution=[0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_sum_evaluate,
        beam_width=100,
        n_partition_candidates=2,
        top_n=100,
    )

    assert len(results) == 2


def test_default_strategy_uses_balanced_search(mocker):
    """The shipped defaults pin the balanced quality/runtime configuration."""
    strategy = BeamSearchStrategy()
    assert strategy.beam_width == 256
    assert strategy.n_partition_candidates == 6

    candidates_a = [
        SolutionEntry(bitstring="10", prob=0.6, decoded=[1, 0]),
        SolutionEntry(bitstring="01", prob=0.4, decoded=[0, 1]),
    ]
    programs = _mock_programs({"A": candidates_a})
    get_top_solutions = mocker.spy(programs["A"], "get_top_solutions")
    var_maps = {"A": [0, 1]}

    result = strategy.aggregate(
        programs=programs,
        initial_solution=[0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_neg_sum_evaluate,
    )

    get_top_solutions.assert_called_once_with(n=6, include_decoded=True)
    assert result == [(pytest.approx(-1.0), [1, 0])]


@pytest.mark.parametrize(
    "candidates_by_id, var_maps, initial_solution, evaluate_fn, beam_width, expected",
    [
        pytest.param(
            {"A": [SolutionEntry(bitstring="10", prob=0.8, decoded=[1, 0])]},
            {"A": [0, 1]},
            [0, 0],
            _neg_sum_evaluate,
            1,
            [1, 0],
            id="greedy_single_partition_single_candidate",
        ),
        pytest.param(
            {
                "A": [SolutionEntry(bitstring="10", prob=0.9, decoded=[1, 0])],
                "B": [SolutionEntry(bitstring="11", prob=0.7, decoded=[1, 1])],
            },
            {"A": [0, 1], "B": [2, 3]},
            [0, 0, 0, 0],
            _neg_sum_evaluate,
            1,
            [1, 0, 1, 1],
            id="greedy_picks_best_per_partition",
        ),
        pytest.param(
            {
                "A": [
                    SolutionEntry(bitstring="01", prob=0.9, decoded=[0, 1]),
                    SolutionEntry(bitstring="10", prob=0.1, decoded=[1, 0]),
                ]
            },
            {"A": [0, 1]},
            [0, 0],
            _neg_sum_evaluate,
            2,
            [0, 1],
            id="single_partition_beam_2",
        ),
        pytest.param(
            {"A": _binary_candidates()},
            {"A": [0]},
            [0],
            _sum_evaluate,
            1,
            [1],
            id="beam_width_limits_extraction",
        ),
        pytest.param(
            {"A": [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])]},
            {"A": [1]},
            [1, 0, 1],
            _neg_sum_evaluate,
            1,
            [1, 1, 1],
            id="untouched_initial_positions_preserved",
        ),
    ],
)
def test_beam_search_aggregate_known_solution(
    candidates_by_id, var_maps, initial_solution, evaluate_fn, beam_width, expected
):
    """Greedy (``beam_width=1``) takes the single best candidate per partition,
    a wider beam sees more candidates, and positions no partition maps keep their
    initial values."""
    result = beam_search_aggregate(
        programs=_mock_programs(candidates_by_id),
        initial_solution=initial_solution,
        extend_fn=_write_extend(var_maps),
        evaluate_fn=evaluate_fn,
        beam_width=beam_width,
    )

    assert result == expected


class TestBeamSearchAggregateBeam:
    """Test standard beam search (beam_width > 1)."""

    def test_beam_width_2_explores_combinations(self):
        """Beam width 2 keeps two partial solutions and finds the best."""
        # Partition A (vars 0,1):
        candidates_a = [
            SolutionEntry(bitstring="10", prob=0.6, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.4, decoded=[0, 1]),
        ]
        # Partition B (vars 2,3):
        candidates_b = [
            SolutionEntry(bitstring="10", prob=0.7, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.3, decoded=[0, 1]),
        ]
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0, 1], "B": [2, 3]}

        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_neg_sum_evaluate,
            beam_width=2,
        )

        # With beam_width=2, both A candidates are kept.
        # Expanding B: 4 combinations. All have sum=2, so any is optimal.
        assert sum(result) == 2

    def test_beam_finds_better_than_greedy(self):
        """Beam search can find a solution that greedy misses."""
        weights = [10, 1, 1, 10]

        def weighted_evaluate(solution):
            return sum(s * w for s, w in zip(solution, weights))

        # Partition A (vars 0,1): beam_width=1 only sees first candidate
        candidates_a = [
            SolutionEntry(bitstring="10", prob=0.9, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.1, decoded=[0, 1]),
        ]
        # Partition B (vars 2,3):
        candidates_b = [
            SolutionEntry(bitstring="01", prob=0.9, decoded=[0, 1]),
            SolutionEntry(bitstring="10", prob=0.1, decoded=[1, 0]),
        ]
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0, 1], "B": [2, 3]}

        # Greedy (beam_width=1): only sees 1 candidate per partition
        greedy_result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=weighted_evaluate,
            beam_width=1,
        )

        # Beam (beam_width=2): sees 2 candidates per partition
        beam_result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=weighted_evaluate,
            beam_width=2,
        )

        greedy_cost = weighted_evaluate(greedy_result)
        beam_cost = weighted_evaluate(beam_result)

        # Beam should find an equal or better solution
        assert beam_cost <= greedy_cost


class TestBeamSearchAggregateExhaustive:
    """Test exhaustive mode (beam_width=None)."""

    def test_exhaustive_explores_all_combinations(self):
        """With beam_width=None, all combinations are evaluated."""
        candidates_a = _binary_candidates(0.6, 0.4)
        candidates_b = _binary_candidates(0.7, 0.3)
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0], "B": [1]}

        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=None,
        )

        # _sum_evaluate minimizes sum → best is [0, 0]
        assert result == [0, 0]

    def test_exhaustive_finds_global_optimum(self):
        """Exhaustive must find the true global optimum."""

        def tricky_evaluate(solution):
            """Only [0,1,0] has cost -100, everything else is >= 0."""
            if solution == [0, 1, 0]:
                return -100.0
            return sum(solution)

        programs = _mock_programs(
            {pid: _binary_candidates() for pid in ("A", "B", "C")}
        )
        var_maps = {"A": [0], "B": [1], "C": [2]}

        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=tricky_evaluate,
            beam_width=None,
        )

        assert result == [0, 1, 0]


class TestBeamSearchAggregateEdgeCases:
    """Test edge cases."""

    def test_empty_programs_returns_initial(self):
        """No programs at all returns the initial solution."""
        result = beam_search_aggregate(
            programs={},
            initial_solution=[0, 0, 0],
            extend_fn=lambda c, p, s: c,
            evaluate_fn=_sum_evaluate,
            beam_width=1,
        )

        assert result == [0, 0, 0]

    def test_program_with_no_candidates_skipped(self):
        """A program returning no candidates is skipped with a warning."""
        programs = _mock_programs({"A": []})

        with pytest.warns(UserWarning, match=_NO_CANDIDATES_WARNING):
            result = beam_search_aggregate(
                programs=programs,
                initial_solution=[0, 0],
                extend_fn=lambda c, p, s: c,
                evaluate_fn=_sum_evaluate,
                beam_width=1,
            )

        assert result == [0, 0]

    def test_overlapping_partitions(self):
        """Partitions writing to overlapping global positions work correctly."""
        # Both partitions write to position 0; partition B overwrites A's value
        candidates_a = [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])]
        candidates_b = [SolutionEntry(bitstring="0", prob=0.9, decoded=[0])]
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0], "B": [0]}

        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=1,
        )

        # B runs after A and overwrites position 0 → final value is 0
        assert result == [0]

    def test_tie_breaking_is_stable(self):
        """When candidates have identical scores, a valid result is returned."""
        candidates_a = _binary_candidates(0.5, 0.5)
        programs = _mock_programs({"A": candidates_a})
        var_maps = {"A": [0]}

        # Both candidates have |sum|=1 or 0 under _sum_evaluate — either is valid
        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=2,
        )

        assert result in ([0], [1])


class TestBeamSearchAggregatePruning:
    """Test that beam pruning behaves correctly."""

    def test_beam_prunes_to_width(self):
        """After each partition step, at most beam_width solutions are kept."""
        # 3 partitions × 3 candidates each.  With beam_width=2, the beam
        # should never exceed 2 partial solutions between steps, which limits
        # the total work and may exclude some global combinations.
        candidates = [
            SolutionEntry(bitstring="1", prob=0.5, decoded=[1]),
            SolutionEntry(bitstring="0", prob=0.3, decoded=[0]),
            SolutionEntry(bitstring="1", prob=0.2, decoded=[1]),
        ]
        programs = _mock_programs({pid: candidates for pid in ("A", "B", "C")})
        var_maps = {"A": [0], "B": [1], "C": [2]}

        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=2,
        )

        # With _sum_evaluate (minimize sum), the optimal is [0,0,0]
        assert result == [0, 0, 0]

    def test_monotonicity_exhaustive_leq_beam_leq_greedy(self):
        """Wider beam should always find equal or better solutions.

        Verifies the invariant: cost(exhaustive) <= cost(beam) <= cost(greedy).
        """
        weights = [10, 1, 1, 10, 5, 2]

        def weighted_evaluate(solution):
            return sum(s * w for s, w in zip(solution, weights))

        candidates_a = [
            SolutionEntry(bitstring="10", prob=0.8, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.15, decoded=[0, 1]),
            SolutionEntry(bitstring="00", prob=0.05, decoded=[0, 0]),
        ]
        candidates_b = [
            SolutionEntry(bitstring="01", prob=0.7, decoded=[0, 1]),
            SolutionEntry(bitstring="10", prob=0.2, decoded=[1, 0]),
            SolutionEntry(bitstring="00", prob=0.1, decoded=[0, 0]),
        ]
        candidates_c = [
            SolutionEntry(bitstring="11", prob=0.6, decoded=[1, 1]),
            SolutionEntry(bitstring="10", prob=0.3, decoded=[1, 0]),
            SolutionEntry(bitstring="00", prob=0.1, decoded=[0, 0]),
        ]
        programs = _mock_programs(
            {"A": candidates_a, "B": candidates_b, "C": candidates_c}
        )
        var_maps = {"A": [0, 1], "B": [2, 3], "C": [4, 5]}

        kwargs = dict(
            programs=programs,
            initial_solution=[0] * 6,
            extend_fn=_write_extend(var_maps),
            evaluate_fn=weighted_evaluate,
        )

        greedy_cost = weighted_evaluate(beam_search_aggregate(**kwargs, beam_width=1))
        beam_cost = weighted_evaluate(beam_search_aggregate(**kwargs, beam_width=2))
        exhaustive_cost = weighted_evaluate(
            beam_search_aggregate(**kwargs, beam_width=None)
        )

        assert exhaustive_cost <= beam_cost <= greedy_cost

    def test_n_partition_candidates_widens_search(self):
        """More candidates per partition can find better solutions with narrow beam."""

        def weighted_evaluate(solution):
            return sum(solution) * 10

        # 3 candidates; greedy (beam_width=1) only sees the first one ([1])
        candidates = [
            SolutionEntry(bitstring="1", prob=0.6, decoded=[1]),
            SolutionEntry(bitstring="0", prob=0.3, decoded=[0]),
            SolutionEntry(bitstring="1", prob=0.1, decoded=[1]),
        ]
        programs = _mock_programs({"A": candidates})
        var_maps = {"A": [0]}

        # beam_width=1, default n_partition_candidates (=1): only sees [1]
        greedy_result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=weighted_evaluate,
            beam_width=1,
        )

        # beam_width=1, n_partition_candidates=3: sees all 3, picks best ([0])
        wider_result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=weighted_evaluate,
            beam_width=1,
            n_partition_candidates=3,
        )

        assert weighted_evaluate(wider_result) <= weighted_evaluate(greedy_result)


class TestBeamSearchAggregateTopN:
    """Test BeamSearchStrategy returning multiple ranked solutions."""

    def _make_two_partition_setup(self):
        candidates_a = [
            SolutionEntry(bitstring="10", prob=0.6, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.3, decoded=[0, 1]),
            SolutionEntry(bitstring="00", prob=0.1, decoded=[0, 0]),
        ]
        candidates_b = [
            SolutionEntry(bitstring="10", prob=0.7, decoded=[1, 0]),
            SolutionEntry(bitstring="01", prob=0.2, decoded=[0, 1]),
            SolutionEntry(bitstring="00", prob=0.1, decoded=[0, 0]),
        ]
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0, 1], "B": [2, 3]}
        return programs, var_maps

    def test_top_n_returns_n_results(self):
        programs, var_maps = self._make_two_partition_setup()
        results = beam_search_top_n(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=3,
            top_n=3,
        )
        assert len(results) == 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_top_n_sorted_ascending(self):
        programs, var_maps = self._make_two_partition_setup()
        results = beam_search_top_n(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=3,
            top_n=3,
        )
        scores = [score for score, _sol in results]
        assert scores == sorted(scores)

    def test_top_n_1_matches_original(self):
        programs, var_maps = self._make_two_partition_setup()
        kwargs = dict(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=2,
        )
        original = beam_search_aggregate(**kwargs)
        top_1 = beam_search_top_n(**kwargs, top_n=1)
        assert top_1[0][1] == original

    def test_beam_width_bumped_to_n(self):
        """top_n=3 with beam_width=1 still returns 3 results."""
        programs, var_maps = self._make_two_partition_setup()
        results = beam_search_top_n(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=1,
            top_n=3,
        )
        assert len(results) == 3

    def test_top_n_greater_than_beam_capped(self):
        """When fewer solutions exist than top_n, returns all available."""
        candidates = [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])]
        programs = _mock_programs({"A": candidates})
        var_maps = {"A": [0]}
        results = beam_search_top_n(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=1,
            top_n=10,
        )
        # 1 candidate × 1 partition = exactly 1 reachable solution, even though
        # beam_width is bumped to top_n=10.
        assert len(results) == 1

    def test_top_n_bump_with_explicit_n_partition_candidates(self):
        """An explicit n_partition_candidates does not interfere with the top_n
        bump: the call still returns top_n solutions."""
        programs, var_maps = self._make_two_partition_setup()
        results = beam_search_top_n(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=2,
            n_partition_candidates=5,  # >= bumped beam_width (top_n=5)
            top_n=5,
        )
        assert len(results) == 5

    def test_default_fetch_is_bumped_to_top_n(self, mocker):
        """The default candidate cap does not under-fill a top-N request."""
        candidates = [
            SolutionEntry(
                bitstring=f"{value:04b}",
                prob=1.0 / 10,
                decoded=[int(bit) for bit in f"{value:04b}"],
            )
            for value in range(10)
        ]
        programs = _mock_programs({"A": candidates})
        get_top_solutions = mocker.spy(programs["A"], "get_top_solutions")

        results = BeamSearchStrategy().aggregate(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend({"A": [0, 1, 2, 3]}),
            evaluate_fn=_sum_evaluate,
            top_n=10,
        )

        get_top_solutions.assert_called_once_with(n=10, include_decoded=True)
        assert len(results) == 10


# ──────────────────────────────────────────────────────────────────────
#  Hierarchical aggregation tests
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"group_size": 0}, "group_size must be >= 1"),
        ({"k_per_partition": 0}, "k_per_partition must be >= 1"),
        ({"max_per_group": 0}, "max_per_group must be >= 1"),
    ],
)
def test_hierarchical_invalid_params_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        hierarchical_top_n(
            programs={},
            initial_solution=[0],
            extend_fn=lambda c, p, s: c,
            evaluate_fn=lambda s: 0.0,
            **kwargs,
        )


class TestHierarchicalAggregateBasic:
    """Test basic hierarchical aggregation functionality."""

    @pytest.mark.parametrize(
        "candidates_by_id, var_maps, initial_solution, group_size, expected",
        [
            pytest.param(
                {"A": [SolutionEntry(bitstring="10", prob=0.8, decoded=[1, 0])]},
                {"A": [0, 1]},
                [0, 0],
                4,
                [1, 0],
                id="single_partition_single_candidate",
            ),
            pytest.param(
                {
                    "A": [SolutionEntry(bitstring="10", prob=0.9, decoded=[1, 0])],
                    "B": [SolutionEntry(bitstring="11", prob=0.7, decoded=[1, 1])],
                },
                {"A": [0, 1], "B": [2, 3]},
                [0, 0, 0, 0],
                4,
                [1, 0, 1, 1],
                id="two_partitions_picks_best",
            ),
            pytest.param(
                {
                    "A": [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])],
                    "B": [SolutionEntry(bitstring="1", prob=0.7, decoded=[1])],
                },
                {"A": [0], "B": [1]},
                [0, 0],
                1,
                [1, 1],
                id="group_size_1_merges_pairwise",
            ),
            pytest.param(
                {
                    "A": [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])],
                    "B": [SolutionEntry(bitstring="1", prob=0.7, decoded=[1])],
                },
                {"A": [0], "B": [1]},
                [0, 0],
                100,
                [1, 1],
                id="group_size_larger_than_partitions",
            ),
            pytest.param(
                {
                    "A": [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])],
                    "B": [SolutionEntry(bitstring="1", prob=0.7, decoded=[1])],
                    "C": [SolutionEntry(bitstring="1", prob=0.5, decoded=[1])],
                },
                {"A": [0], "B": [1], "C": [2]},
                [0, 0, 0],
                1,
                [1, 1, 1],
                id="odd_number_of_groups_last_carried_forward",
            ),
            pytest.param(
                {
                    "A": [SolutionEntry(bitstring="1", prob=1.0, decoded=[1])],
                    "B": [SolutionEntry(bitstring="1", prob=1.0, decoded=[1])],
                },
                {"A": [1], "B": [2]},
                [1, 0, 0, 0],
                1,
                [1, 1, 1, 0],
                id="unowned_initial_bit_survives_merge",
            ),
        ],
    )
    def test_combines_best_candidates(
        self, candidates_by_id, var_maps, initial_solution, group_size, expected
    ):
        """Partitions combine to the best solution for any ``group_size``: one group
        per partition merges pairwise, an odd group count carries the last group
        forward unpaired, and an initial bit owned by no partition survives a
        multi-group merge."""
        result = hierarchical_aggregate(
            programs=_mock_programs(candidates_by_id),
            initial_solution=initial_solution,
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_neg_sum_evaluate,
            group_size=group_size,
        )

        assert result == expected

    def test_empty_programs_returns_initial(self):
        """No programs returns the initial solution."""
        result = hierarchical_aggregate(
            programs={},
            initial_solution=[0, 0, 0],
            extend_fn=lambda c, p, s: c,
            evaluate_fn=_sum_evaluate,
        )

        assert result == [0, 0, 0]

    def test_program_with_no_candidates_skipped(self):
        """A program returning no candidates is skipped with a warning."""
        programs = _mock_programs({"A": []})

        with pytest.warns(UserWarning, match=_NO_CANDIDATES_WARNING):
            result = hierarchical_aggregate(
                programs=programs,
                initial_solution=[0, 0],
                extend_fn=lambda c, p, s: c,
                evaluate_fn=_sum_evaluate,
            )

        assert result == [0, 0]


class TestHierarchicalAggregateFindsOptimal:
    """Test that hierarchical aggregation finds global optima."""

    def test_finds_global_optimum(self):
        """Should find the true global optimum across all combinations."""

        def tricky_evaluate(solution):
            if solution == [0, 1, 0]:
                return -100.0
            return sum(solution)

        programs = _mock_programs(
            {pid: _binary_candidates() for pid in ("A", "B", "C")}
        )
        var_maps = {"A": [0], "B": [1], "C": [2]}

        result = hierarchical_aggregate(
            programs=programs,
            initial_solution=[0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=tricky_evaluate,
            group_size=4,
        )

        assert result == [0, 1, 0]

    def test_finds_better_than_greedy_beam(self):
        """Hierarchical finds optima that beam_width=1 misses.

        With a *coupled* objective (not separable across partitions) greedy beam
        commits to the locally-cheapest A prefix ``[1, 0]`` and is stuck; the full
        per-group enumeration reaches the global optimum ``[0, 1]``.
        """
        # Objective couples the two partitions: A=1 looks best in isolation,
        # but the global optimum needs A=0.
        cost_table = {(0, 0): 5.0, (1, 0): 0.0, (0, 1): -10.0, (1, 1): 4.0}

        def coupled_evaluate(solution):
            return cost_table[tuple(solution)]

        candidates_a = _binary_candidates()
        candidates_b = _binary_candidates(0.5, 0.5)
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0], "B": [1]}

        greedy_result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=coupled_evaluate,
            beam_width=1,
            n_partition_candidates=2,
        )

        hierarchical_result = hierarchical_aggregate(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=coupled_evaluate,
        )

        assert greedy_result == [1, 0]
        assert hierarchical_result == [0, 1]
        assert coupled_evaluate(hierarchical_result) < coupled_evaluate(greedy_result)


class TestHierarchicalAggregateTopN:
    """Test HierarchicalStrategy returning multiple ranked solutions."""

    def test_returns_multiple_solutions(self):
        """Should return up to top_n solutions."""
        candidates = _binary_candidates(0.6, 0.4)
        programs = _mock_programs({"A": candidates})
        var_maps = {"A": [0]}

        results = hierarchical_top_n(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            top_n=3,
        )

        assert len(results) >= 1
        assert len(results) <= 3
        # Results sorted ascending (best first)
        for i in range(len(results) - 1):
            assert results[i][0] <= results[i + 1][0]

    def test_top_n_caps_output(self):
        """Even with many combinations, only top_n are returned."""
        candidates_a = _binary_candidates(0.6, 0.4)
        candidates_b = _binary_candidates(0.7, 0.3)
        programs = _mock_programs({"A": candidates_a, "B": candidates_b})
        var_maps = {"A": [0], "B": [1]}

        results = hierarchical_top_n(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            top_n=2,
        )

        assert len(results) == 2
        # Best (lowest sum) first
        assert results[0][0] <= results[1][0]

    def test_non_zero_initial_solution_preserved(self):
        """Positions not touched by any partition keep initial values."""
        candidates = [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])]
        programs = _mock_programs({"A": candidates})
        var_maps = {"A": [1]}

        result = hierarchical_aggregate(
            programs=programs,
            initial_solution=[1, 0, 1],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_neg_sum_evaluate,
        )

        assert result == [1, 1, 1]


def test_hierarchical_merge_overlapping_maps_later_group_wins():
    """On a shared index, the later group's value wins (incl. an explicit 0).

    The merge primitive rebuilds combined solutions by replaying selections
    through ``extend_fn`` rather than overlaying bits. A sets index 1 to 1; B owns
    the same index 1 and assigns it 0. A bit-OR merge would keep A's 1; replaying
    B's selection correctly overwrites it. ``group_size=1`` forces the two
    partitions into separate groups so the merge path runs. divi's own decomposers
    always produce disjoint partitions, so this guards the merge logic rather than
    covering a reachable overlapping decomposition.
    """
    programs = _mock_programs(
        {
            "A": [SolutionEntry(bitstring="11", prob=1.0, decoded=[1, 1])],
            "B": [SolutionEntry(bitstring="01", prob=1.0, decoded=[0, 1])],
        }
    )
    var_maps = {"A": [0, 1], "B": [1, 2]}

    result = hierarchical_aggregate(
        programs=programs,
        initial_solution=[0, 0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_sum_evaluate,
        group_size=1,
    )

    assert result == [1, 0, 1]


class TestHierarchicalAggregateCost:
    """Search cost is driven by max_per_group / merge_width, not by top_n."""

    def test_merge_width_zero_raises(self):
        with pytest.raises(ValueError, match="merge_width must be >= 1"):
            HierarchicalStrategy(merge_width=0)

    def test_top_n_does_not_inflate_search_cost(self):
        """A larger top_n must not increase the number of evaluate_fn calls.

        ``top_n`` only widens the final slice (a sort+slice), so the scoring work
        is identical whether the caller asks for 1 solution or 50. With
        ``group_size=3`` the third step of each group extends the pool that
        ``max_per_group=2`` pruned, so letting ``top_n`` widen any intermediate
        pool would change the count.
        """
        programs, var_maps = _single_var_programs(6)

        def calls_for(top_n):
            ev = _CountingEval(_sum_evaluate)
            HierarchicalStrategy(
                group_size=3, k_per_partition=2, max_per_group=2
            ).aggregate(programs, [0] * 6, _write_extend(var_maps), ev, top_n)
            return ev.calls

        assert calls_for(1) == calls_for(50)

    def test_top_n_exceeds_max_per_group_returns_more(self):
        """``top_n`` larger than ``max_per_group`` still returns ``top_n`` results.

        The final stage retains ``max(max_per_group, top_n)``, so asking for more
        solutions than the search width widens the *returned* set even though it
        does not widen the search.
        """
        programs, var_maps = _single_var_programs(2)

        results = hierarchical_top_n(
            programs,
            [0, 0],
            _write_extend(var_maps),
            _sum_evaluate,
            top_n=3,
            group_size=2,
            max_per_group=2,
        )

        # 4 combinations exist; max_per_group=2 would cap at 2 without the
        # top_n-driven final widening.
        assert len(results) == 3
        scores = [score for score, _ in results]
        assert scores == sorted(scores)

    def test_merge_width_reduces_evaluate_calls(self):
        """Capping the per-merge fan-in lowers the evaluate_fn call count."""
        programs, var_maps = _single_var_programs(4)

        def calls_for(merge_width):
            ev = _CountingEval(_sum_evaluate)
            HierarchicalStrategy(
                group_size=1,
                k_per_partition=2,
                max_per_group=5,
                merge_width=merge_width,
            ).aggregate(programs, [0, 0, 0, 0], _write_extend(var_maps), ev, top_n=1)
            return ev.calls

        assert calls_for(1) < calls_for(None)

    def test_merge_width_trades_quality_for_cost(self):
        """merge_width caps the merge fan-in, which can miss the global optimum.

        Coupled cost (optimum ``[0, 1]`` = -10) is reachable only if each group's
        *non-greedy* prefix survives into the merge. Full fan-in finds it; a
        ``merge_width=1`` merge keeps only each group's local best and misses it —
        confirming the knob changes *which* solution is found, not just the count.
        """
        cost_table = {(0, 0): 5.0, (1, 0): 0.0, (0, 1): -10.0, (1, 1): 4.0}

        def coupled_evaluate(solution):
            return cost_table[tuple(solution)]

        programs, var_maps = _single_var_programs(2)
        kwargs = dict(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=coupled_evaluate,
            group_size=1,
            max_per_group=2,
        )

        full = hierarchical_aggregate(**kwargs, merge_width=2)
        narrow = hierarchical_aggregate(**kwargs, merge_width=1)

        assert full == [0, 1]  # global optimum, cost -10
        assert narrow == [1, 1]  # local-best prefixes only, cost 4

    def test_top_n_exceeds_max_per_group_across_a_merge(self):
        """The final merge level, not only a lone group, widens to ``top_n``."""
        programs, var_maps = _single_var_programs(2)

        results = hierarchical_top_n(
            programs,
            [0, 0],
            _write_extend(var_maps),
            _sum_evaluate,
            top_n=3,
            group_size=1,
            max_per_group=2,
        )

        assert len(results) == 3


_single_candidate_strategies = pytest.mark.parametrize(
    "strategy",
    [
        BeamSearchStrategy(beam_width=1, n_partition_candidates=1),
        HierarchicalStrategy(k_per_partition=1, max_per_group=1),
    ],
    ids=["beam", "hierarchical"],
)


@_single_candidate_strategies
def test_minimum_widths_are_accepted(strategy):
    programs, var_maps = _single_var_programs(2)

    results = strategy.aggregate(
        programs, [0, 0], _write_extend(var_maps), _neg_sum_evaluate
    )

    assert results == [(-2, [1, 1])]


def test_beam_width_below_top_n_prunes_at_top_n():
    """A beam bumped to ``top_n`` still prunes, so it misses an optimum a wider
    beam would find."""
    cost_table = _three_var_cost_table()
    programs, var_maps = _single_var_programs(3)

    results = beam_search_top_n(
        programs=programs,
        initial_solution=[0, 0, 0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=lambda solution: cost_table[tuple(solution)],
        beam_width=1,
        top_n=2,
    )

    assert results == [(-6.0, [1, 0, 1]), (-5.0, [1, 0, 0])]


def test_beam_continues_past_a_partition_without_candidates():
    programs = _mock_programs({"A": [], "B": _binary_candidates()})
    var_maps = {"B": [1]}

    with pytest.warns(UserWarning, match=_NO_CANDIDATES_WARNING):
        result = beam_search_aggregate(
            programs=programs,
            initial_solution=[0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_neg_sum_evaluate,
            beam_width=1,
        )

    assert result == [0, 1]


def test_hierarchical_default_top_n_returns_one_solution():
    programs, var_maps = _single_var_programs(2)

    results = HierarchicalStrategy().aggregate(
        programs, [0, 0], _write_extend(var_maps), _sum_evaluate
    )

    assert results == [(0, [0, 0])]


def test_hierarchical_fetches_k_per_partition_candidates(mocker):
    programs, var_maps = _single_var_programs(2)
    spies = [mocker.spy(program, "get_top_solutions") for program in programs.values()]

    hierarchical_aggregate(
        programs, [0, 0], _write_extend(var_maps), _sum_evaluate, k_per_partition=1
    )

    for spy in spies:
        spy.assert_called_once_with(n=1, include_decoded=True)


@_single_candidate_strategies
def test_candidate_kwargs_reach_every_program(mocker, strategy):
    programs, var_maps = _single_var_programs(2)
    spies = [mocker.spy(program, "get_top_solutions") for program in programs.values()]

    strategy.aggregate(
        programs,
        [0, 0],
        _write_extend(var_maps),
        _sum_evaluate,
        feasibility="repair",
    )

    for spy in spies:
        spy.assert_called_once_with(n=1, include_decoded=True, feasibility="repair")


_default_strategies = pytest.mark.parametrize(
    "strategy",
    [BeamSearchStrategy(), HierarchicalStrategy()],
    ids=["beam", "hierarchical"],
)


def _aggregate_two_partitions(strategy, top_n):
    programs, var_maps = _single_var_programs(2)
    return strategy.aggregate(
        programs, [0, 0], _write_extend(var_maps), _sum_evaluate, top_n=top_n
    )


@_default_strategies
@pytest.mark.parametrize("top_n, n_expected", [(None, 4), (0, 0)], ids=["all", "none"])
def test_top_n_bounds_the_returned_solutions(strategy, top_n, n_expected):
    scores = [score for score, _ in _aggregate_two_partitions(strategy, top_n)]

    assert len(scores) == n_expected
    assert scores == sorted(scores)


@_default_strategies
def test_a_negative_top_n_is_rejected(strategy):
    with pytest.raises(
        ValueError, match=exact_match("top_n must be non-negative, got -1")
    ):
        _aggregate_two_partitions(strategy, -1)
