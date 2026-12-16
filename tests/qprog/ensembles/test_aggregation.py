# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from divi.qprog.ensembles import BeamSearchStrategy, HierarchicalStrategy
from divi.qprog.mixins import SolutionEntry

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


def _coupled_evaluate(solution):
    """Score x + y - 3xy: only the pair [1, 1] beats the empty solution."""
    x, y = solution
    return x + y - 3 * x * y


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


def run_beam_search(
    programs,
    initial_solution,
    extend_fn,
    evaluate_fn,
    beam_width=None,
    n_partition_candidates=None,
):
    """Test-local shorthand wrapping BeamSearchStrategy.aggregate."""
    strategy = BeamSearchStrategy(
        beam_width=beam_width, n_partition_candidates=n_partition_candidates
    )
    return strategy.aggregate(programs, initial_solution, extend_fn, evaluate_fn)


def beam_search_aggregate(*args, **kwargs):
    """``run_beam_search`` reduced to the single best solution vector."""
    return run_beam_search(*args, **kwargs)[0][1]


def run_hierarchical(
    programs,
    initial_solution,
    extend_fn,
    evaluate_fn,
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
    return strategy.aggregate(programs, initial_solution, extend_fn, evaluate_fn)


def hierarchical_aggregate(*args, **kwargs):
    """``run_hierarchical`` reduced to the single best solution vector."""
    return run_hierarchical(*args, **kwargs)[0][1]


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

    results = run_beam_search(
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

    results = run_beam_search(
        programs=programs,
        initial_solution=[0],
        extend_fn=_write_extend(var_maps),
        evaluate_fn=_sum_evaluate,
        beam_width=100,
        n_partition_candidates=2,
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
    assert result == [
        (pytest.approx(-1.0), [1, 0], pytest.approx(0.6)),
        (pytest.approx(-1.0), [0, 1], pytest.approx(0.4)),
    ]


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

    def test_allow_skip_keeps_initial_value(self):
        """With allow_skip, a partition whose candidates all raise the score stays put."""
        programs = _mock_programs(
            {
                "A": [SolutionEntry(bitstring="1", prob=1.0, decoded=[1])],
                "B": [SolutionEntry(bitstring="1", prob=1.0, decoded=[1])],
            }
        )
        extend = _write_extend({"A": [0], "B": [1]})

        forced = BeamSearchStrategy(beam_width=4).aggregate(
            programs, [0, 0], extend, _sum_evaluate
        )
        skipped = BeamSearchStrategy(beam_width=4, allow_skip=True).aggregate(
            programs, [0, 0], extend, _sum_evaluate
        )

        assert [entry[:2] for entry in forced] == [(2, [1, 1])]
        assert skipped[0][:2] == (0, [0, 0])

    def test_allow_skip_does_not_repeat_a_candidate_equal_to_the_skip(self):
        """A candidate equal to the skipped value takes one beam slot, not two."""
        programs = _mock_programs(
            {
                "A": [
                    SolutionEntry(bitstring="0", prob=0.5, decoded=[0]),
                    SolutionEntry(bitstring="1", prob=0.5, decoded=[1]),
                ],
                "B": [
                    SolutionEntry(bitstring="0", prob=0.5, decoded=[0]),
                    SolutionEntry(bitstring="1", prob=0.5, decoded=[1]),
                ],
            }
        )
        extend = _write_extend({"A": [0], "B": [1]})

        results = BeamSearchStrategy(
            beam_width=2, n_partition_candidates=2, allow_skip=True
        ).aggregate(programs, [0, 0], extend, _coupled_evaluate)

        assert results[0][:2] == (-1, [1, 1])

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


class TestBeamSearchAggregateRanked:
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

    def _run(self, beam_width, **kwargs):
        programs, var_maps = self._make_two_partition_setup()
        return run_beam_search(
            programs=programs,
            initial_solution=[0, 0, 0, 0],
            extend_fn=_write_extend(var_maps),
            evaluate_fn=_sum_evaluate,
            beam_width=beam_width,
            **kwargs,
        )

    def test_returns_beam_width_results_sorted_ascending(self):
        results = self._run(beam_width=3)
        assert len(results) == 3
        assert all(isinstance(r, tuple) and len(r) == 3 for r in results)
        scores = [score for score, *_ in results]
        assert scores == sorted(scores)

    def test_beam_width_bounds_the_results(self):
        assert len(self._run(beam_width=1)) == 1

    def test_fewer_reachable_solutions_than_beam_width_returns_all_available(self):
        candidates = [SolutionEntry(bitstring="1", prob=0.9, decoded=[1])]
        programs = _mock_programs({"A": candidates})
        results = run_beam_search(
            programs=programs,
            initial_solution=[0],
            extend_fn=_write_extend({"A": [0]}),
            evaluate_fn=_sum_evaluate,
            beam_width=10,
        )
        assert len(results) == 1

    def test_default_fetch_follows_n_partition_candidates(self, mocker):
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
        )

        get_top_solutions.assert_called_once_with(n=6, include_decoded=True)
        assert len(results) == 6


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
        run_hierarchical(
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


class TestHierarchicalAggregateInitialSolution:
    """Test HierarchicalStrategy starting from a non-zero solution."""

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
    """Search cost and result size are driven by max_per_group / merge_width."""

    def test_merge_width_zero_raises(self):
        with pytest.raises(ValueError, match="merge_width must be >= 1"):
            HierarchicalStrategy(merge_width=0)

    @pytest.mark.parametrize("group_size", [1, 2], ids=["merged", "single_group"])
    def test_max_per_group_bounds_the_returned_solutions(self, group_size):
        """Four combinations exist; the final pool keeps ``max_per_group`` of them."""
        programs, var_maps = _single_var_programs(2)

        results = run_hierarchical(
            programs,
            [0, 0],
            _write_extend(var_maps),
            _sum_evaluate,
            group_size=group_size,
            max_per_group=2,
        )

        assert [score for score, *_ in results] == [0, 1]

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
            ).aggregate(programs, [0, 0, 0, 0], _write_extend(var_maps), ev)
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


# ──────────────────────────────────────────────────────────────────────
#  allow_skip: shared by both strategies
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture(
    params=[
        pytest.param(
            lambda allow_skip: BeamSearchStrategy(beam_width=4, allow_skip=allow_skip),
            id="beam",
        ),
        pytest.param(
            lambda allow_skip: HierarchicalStrategy(
                group_size=1, allow_skip=allow_skip
            ),
            id="hierarchical_merging",
        ),
        pytest.param(
            lambda allow_skip: HierarchicalStrategy(
                group_size=4, allow_skip=allow_skip
            ),
            id="hierarchical_single_group",
        ),
    ]
)
def make_strategy(request):
    return request.param


class TestAllowSkip:
    """``allow_skip`` lets a partition keep its ``initial_solution`` values."""

    @staticmethod
    def _aggregate(
        strategy,
        candidates_by_id,
        var_maps,
        initial_solution,
        evaluate_fn=_sum_evaluate,
    ):
        return strategy.aggregate(
            _mock_programs(candidates_by_id),
            initial_solution,
            _write_extend(var_maps),
            evaluate_fn,
        )

    def test_partition_stays_put_when_every_candidate_raises_the_score(
        self, make_strategy
    ):
        candidates = {
            "A": [SolutionEntry(bitstring="1", prob=0.5, decoded=[1])],
            "B": [SolutionEntry(bitstring="1", prob=0.5, decoded=[1])],
        }
        var_maps = {"A": [0], "B": [1]}

        forced = self._aggregate(make_strategy(False), candidates, var_maps, [0, 0])
        skipped = self._aggregate(make_strategy(True), candidates, var_maps, [0, 0])

        assert [entry[:2] for entry in forced] == [(2, [1, 1])]
        assert skipped[0] == (0, [0, 0], 1.0)

    def test_beam_keeps_a_candidate_equal_to_the_skip_with_its_own_probability(self):
        candidates = {
            "A": [
                SolutionEntry(bitstring="0", prob=0.7, decoded=[0]),
                SolutionEntry(bitstring="1", prob=0.3, decoded=[1]),
            ]
        }

        result = self._aggregate(
            BeamSearchStrategy(beam_width=4, allow_skip=True),
            candidates,
            {"A": [0]},
            [0],
        )

        assert result == [(0, [0], 0.7), (1, [1], 0.3)]

    def test_skip_survives_a_candidate_that_overwrites_another_partition(
        self, make_strategy
    ):
        candidates = {
            "A": [SolutionEntry(bitstring="1", prob=1.0, decoded=[1])],
            "B": [SolutionEntry(bitstring="0", prob=1.0, decoded=[0])],
        }
        var_maps = {"A": [0], "B": [0]}

        result = self._aggregate(
            make_strategy(True), candidates, var_maps, [0], _neg_sum_evaluate
        )

        assert result[0][:2] == (-1, [1])

    def test_skip_and_candidates_compose_across_partitions(self, make_strategy):
        candidates = {
            "A": [SolutionEntry(bitstring="1", prob=0.5, decoded=[1])],
            "B": [SolutionEntry(bitstring="0", prob=0.5, decoded=[0])],
        }
        var_maps = {"A": [0], "B": [1]}

        result = self._aggregate(make_strategy(True), candidates, var_maps, [0, 1])

        assert {tuple(solution) for _, solution, _ in result} == {
            (0, 1),
            (1, 1),
            (0, 0),
            (1, 0),
        }
        assert result[0][:2] == (0, [0, 0])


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

    assert results == [(-2, [1, 1], pytest.approx(0.36))]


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


@_default_strategies
def test_every_retained_solution_is_returned(strategy):
    programs, var_maps = _single_var_programs(2)

    results = strategy.aggregate(
        programs, [0, 0], _write_extend(var_maps), _sum_evaluate
    )

    assert [score for score, *_ in results] == [0, 1, 1, 2]


_PROB_OF_ONE = {"A": 0.7, "B": 0.6, "C": 0.9}


@pytest.mark.parametrize(
    "strategy",
    [
        BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
        HierarchicalStrategy(group_size=1),
        HierarchicalStrategy(group_size=2),
        HierarchicalStrategy(group_size=3),
    ],
    ids=["beam", "hierarchical-1", "hierarchical-2", "hierarchical-3"],
)
def test_aggregated_prob_is_the_product_of_the_chosen_candidate_probs(strategy):
    programs = _mock_programs(
        {pid: _binary_candidates(p, 1 - p) for pid, p in _PROB_OF_ONE.items()}
    )
    var_maps = {"A": [0], "B": [1], "C": [2]}

    results = strategy.aggregate(
        programs, [0, 0, 0], _write_extend(var_maps), _sum_evaluate
    )

    assert len(results) == 8
    for _score, solution, prob in results:
        expected = 1.0
        for bit, p in zip(solution, _PROB_OF_ONE.values()):
            expected *= p if bit else 1 - p
        assert prob == pytest.approx(expected)


@_default_strategies
def test_a_partition_without_candidates_leaves_the_prob_unchanged(strategy):
    programs = _mock_programs({"A": [], "B": _binary_candidates(0.7, 0.3)})

    with pytest.warns(UserWarning, match=_NO_CANDIDATES_WARNING):
        results = strategy.aggregate(
            programs, [0, 0], _write_extend({"B": [1]}), _sum_evaluate
        )

    assert results == [
        (0, [0, 0], pytest.approx(0.3)),
        (1, [0, 1], pytest.approx(0.7)),
    ]
