# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import itertools
import pickle

import dimod
import numpy as np
import pytest

from divi.qprog.problems import BinaryOptimizationProblem, LinearConstraint
from tests.qprog.problems._helpers import (
    assert_penalty_zero_iff_feasible,
    fail_after,
    iter_assignments,
    n_slack,
    penalty_at,
    polynomial_value,
)

OBJECTIVE = np.diag([-1.0, -2.0, -3.0])


def _constrained(*constraints, **kwargs) -> BinaryOptimizationProblem:
    return BinaryOptimizationProblem(OBJECTIVE, constraints=list(constraints), **kwargs)


def _fuzzed_constraints(
    n_cases: int = 200, seed: int = 0, magnitudes: bool = False
) -> list[tuple]:
    """Integer, decimal and fractional constraints of every sense, float noise included.

    With ``magnitudes``, the data is also scaled by ``10**-6`` to ``10**9`` and
    some constraints get one coefficient ``10**8`` steps wide.
    """
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n_cases):
        scale = 10.0 ** rng.integers(-6, 10) if magnitudes else 1.0
        step = rng.choice([1, 0.1, 0.01, 1 / 3, 1 / 7]) * scale
        coefficients = rng.integers(-9, 10, rng.integers(1, 5)) * step
        coefficients[0] = coefficients[0] or step
        if magnitudes and rng.random() < 0.25:
            coefficients = np.append(coefficients, rng.integers(1, 10) * 1e8 * step)
        bound = coefficients @ rng.integers(0, 2, len(coefficients))
        bound += rng.choice([0.0, step / 2, -step / 2])
        # Float noise below is_satisfied's tolerance must not change the encoding.
        magnitude = max(abs(bound), np.abs(coefficients).sum())
        bound += rng.choice([0.0, 0.3, -0.3]) * 1e-12 * magnitude
        sense = str(rng.choice(["==", "<=", ">="]))
        cases.append((coefficients.tolist(), sense, bound, magnitudes))
    return cases


class TestLinearConstraint:
    def test_sequence_coefficients_are_keyed_by_position(self):
        c = LinearConstraint([2, 0, -1], "<=", 1)
        assert dict(c.coefficients) == {0: 2.0, 2: -1.0}

    @pytest.mark.parametrize(
        "coefficients, sense, bound, match",
        [
            ([1], "<", 1, "sense"),
            ([0, 0], "==", 1, "non-zero"),
            ([np.inf], "==", 1, "finite"),
            ([1], "==", np.nan, "finite"),
        ],
    )
    def test_invalid_values_raise(self, coefficients, sense, bound, match):
        with pytest.raises(ValueError, match=match):
            LinearConstraint(coefficients, sense, bound)

    @pytest.mark.parametrize(
        "coefficients, sense, bound, assignment, expected",
        [
            ([1, 1], "==", 1, (0, 0), False),
            ([1, 1], "==", 1, (1, 0), True),
            ([1, 1], "==", 1, (1, 1), False),
            ([1, 1], ">=", 1, (1, 1), True),
            ([0.1e9, 0.2e9], "==", 0.3e9, (1, 1), True),  # float round-off
            ([1, 1], "==", 1.001, (1, 0), False),
            ([1e9, 1, 1], "<=", 1e9 + 1, (1, 1, 1), False),  # tolerance is relative
            ([1e-12] * 3, "==", 1e-12, (0, 0, 0), False),  # no absolute floor
            ([1e-12] * 3, "==", 1e-12, (1, 0, 0), True),
        ],
    )
    def test_is_satisfied(self, coefficients, sense, bound, assignment, expected):
        constraint = LinearConstraint(coefficients, sense, bound)
        assert constraint.is_satisfied(dict(enumerate(assignment))) is expected

    @pytest.mark.parametrize(
        "sense, bound", [("<=", 1 - 1e-13), (">=", 1 + 1e-13), ("==", 1 + 1e-13)]
    )
    def test_zero_tolerance_rejects_what_the_default_accepts(self, sense, bound):
        constraint = LinearConstraint([1, 1], sense, bound)
        assignment = {0: 1, 1: 0}
        assert constraint.is_satisfied(assignment)
        assert not constraint.is_satisfied(assignment, tol=0)


@pytest.mark.parametrize(
    "coefficients, sense, bound, n_slack",
    [
        ([1, 1, 1], "==", 2, 0),
        ([1, 1, 1], "<=", 1, 1),  # slack range 0..1
        ([1, 1, 1], ">=", 1, 2),  # slack range 0..2
        ([1, 1, 1], ">=", 3, 0),  # only the full set reaches 3
        ([1, 1, 1], ">=", 1.5, 1),  # the bound tightens to 2
        ([1, 1, 1], "<=", 1000, 0),  # always holds: no penalty
        ([1, 1, 1], ">=", -1000, 0),
        ([2, -1, 3], ">=", 2, 2),
        ([100, 100, 100], "<=", 250, 2),
        ([1000, 1000, 1000], ">=", 1500, 1),
        ([0.3, 0.5, 0.2], ">=", 0.5, 3),
        ([1 / 3] * 3, "==", 1, 0),
        ([1 / 3] * 3, "==", 2 / 3, 0),
        ([1 / 7, 2 / 7, 3 / 7], "<=", 3 / 7, 2),
        ([88, 17, 54, 79, 96, 18], "<=", 168, 8),
        ([0.66, 0.31, 0.09, 0.07, 0.82, 0.92], "<=", 2.5, 8),
        ([1, 1, 1], ">=", 2.0000000000000004, 1),  # float noise on the bound
        ([1, 1, 1], "<=", 0.9999999999999999, 1),
        ([0.7, 0.1], "==", 0.8, 0),  # float sum 0.7999999999999999
        ([0.1, 0.2], "<=", 0.3, 0),  # always holds; float sum overshoots 0.3
        ([-1, 0], ">=", 0, 0),  # a single negative coefficient
        ([-3, 0, 0], "<=", -1, 0),
        ([2**20, 1], "==", 2**20, 0),  # largest integer that stays exact
        ([1, 1e-6], "==", 1, 0),  # largest denominator that stays exact
    ],
)
def test_exact_data_is_encoded_exactly(coefficients, sense, bound, n_slack, recwarn):
    n = len(coefficients)
    problem = BinaryOptimizationProblem(
        np.diag(-np.ones(n)), constraints=[LinearConstraint(coefficients, sense, bound)]
    )
    assert problem.cost_hamiltonian.num_qubits == n + n_slack
    assert_penalty_zero_iff_feasible(problem, n_decision=n)
    assert not recwarn.list


@pytest.mark.parametrize(
    "coefficients, sense, bound, may_round",
    _fuzzed_constraints() + _fuzzed_constraints(seed=1, magnitudes=True),
)
def test_penalty_is_zero_exactly_where_the_constraint_holds(
    coefficients, sense, bound, may_round, recwarn
):
    n = len(coefficients)
    constraint = LinearConstraint(coefficients, sense, bound)
    objective = np.diag(np.sqrt(np.arange(2, n + 2)))
    try:
        problem = BinaryOptimizationProblem(objective, constraints=[constraint])
    except ValueError as error:
        if not (may_round and "slack bits" in str(error)):
            assignments = itertools.product((0, 1), repeat=n)
            assert not any(
                constraint.is_satisfied(dict(enumerate(x))) for x in assignments
            )
        return
    if recwarn.list:
        assert may_round
        return
    assert_penalty_zero_iff_feasible(problem, n_decision=n, require_feasible=False)


@pytest.mark.parametrize(
    "coefficients, bound, violation",
    [
        ([1, 1, 1], 2, (1, 0, 0)),
        ([0.25, 0.5, 0.75], 1, (0, 1, 0)),
        ([3e6, 1e6, 2e6], 3e6, (0, 1, 0)),
    ],
)
def test_penalty_is_the_squared_violation_in_the_constraints_units(
    coefficients, bound, violation
):
    problem = _constrained(LinearConstraint(coefficients, "==", bound))
    assignment = dict(enumerate(violation))
    missing = bound - float(np.dot(coefficients, violation))
    assert polynomial_value(
        problem.penalty_canonical_problem.terms, assignment
    ) == pytest.approx(missing**2)


def _assert_relaxed_energy_is_penalised_energy_on_assignments(problem):
    for bitstring, assignment in iter_assignments(problem):
        x = np.array([int(bit) for bit in bitstring], dtype=float)
        expected = polynomial_value(problem.canonical_problem.terms, assignment)
        assert problem.relaxed_energy(x) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "coefficients, sense, bound, may_round", _fuzzed_constraints(n_cases=50, seed=2)
)
def test_relaxed_energy_is_the_penalised_energy_on_every_assignment(
    coefficients, sense, bound, may_round
):
    n = len(coefficients)
    try:
        problem = BinaryOptimizationProblem(
            np.diag(np.sqrt(np.arange(2, n + 2))),
            constraints=[LinearConstraint(coefficients, sense, bound)],
            penalty_weight=3.0,
        )
    except ValueError:
        return
    _assert_relaxed_energy_is_penalised_energy_on_assignments(problem)


def test_relaxed_energy_keeps_a_penalty_polynomial_and_named_slack():
    problem = BinaryOptimizationProblem(
        {("a",): -1.0, ("a", "b"): 2.0, ("c",): 0.5},
        constraints=[LinearConstraint({"a": 1, "b": 2, "c": 1}, "<=", 2)],
        penalty={("b", "c"): 1.5},
        penalty_weight=2.0,
    )
    assert problem._slack_variables
    _assert_relaxed_energy_is_penalised_energy_on_assignments(problem)


def test_relaxed_energy_squares_each_constraint_violation_exactly():
    """At x = (0.5, 0.2, 0.9) the objective's multilinear extension is
    -0.5 - 0.4 - 2.7, and x0 + x1 + x2 = 1.6 misses the bound 2 by 0.4."""
    problem = _constrained(LinearConstraint([1, 1, 1], "==", 2), penalty_weight=5.0)
    energy = problem.relaxed_energy(np.array([0.5, 0.2, 0.9]))
    assert energy == pytest.approx(-3.6 + 5.0 * 0.4**2)


def test_relaxed_energy_scores_each_column_of_a_batch():
    problem = _constrained(LinearConstraint([1, 2, 1], ">=", 2), penalty_weight=2.0)
    x = np.random.default_rng(4).random((problem.canonical_problem.n_vars, 5))
    np.testing.assert_allclose(
        problem.relaxed_energy(x),
        [problem.relaxed_energy(column) for column in x.T],
        rtol=1e-12,
    )


def test_relaxed_energy_gradient_matches_central_differences():
    problem = BinaryOptimizationProblem(
        {(0,): -1.0, (0, 1): 2.0, (0, 1, 2): 1.5},
        constraints=[LinearConstraint([1, 2, 1], "<=", 2)],
        penalty={(1, 2): 0.7},
        penalty_weight=3.0,
    )
    x = np.random.default_rng(5).random(problem.canonical_problem.n_vars)
    step = 1e-6
    numeric = [
        (problem.relaxed_energy(x + step * e) - problem.relaxed_energy(x - step * e))
        / (2 * step)
        for e in np.eye(len(x))
    ]
    np.testing.assert_allclose(problem.relaxed_energy_gradient(x), numeric, rtol=1e-6)


def _least_penalty(problem, n_decision: int) -> dict[str, float]:
    """Penalty of each decision setting, minimised over the slack."""
    terms = problem.penalty_canonical_problem.terms
    least: dict[str, float] = {}
    for bitstring, assignment in iter_assignments(problem):
        head = bitstring[:n_decision]
        value = polynomial_value(terms, assignment)
        least[head] = min(least.get(head, np.inf), value)
    return least


@pytest.mark.parametrize(
    "sense, bound, decision, violation",
    [("<=", 0.5, "001", 0.25), ("<=", 0.5, "111", 1.0), (">=", 1.0, "100", 0.75)],
)
def test_inequality_penalty_is_the_squared_violation_in_the_constraints_units(
    sense, bound, decision, violation
):
    problem = _constrained(LinearConstraint([0.25, 0.5, 0.75], sense, bound))
    assert _least_penalty(problem, 3)[decision] == pytest.approx(violation**2)


def test_coarsened_slack_still_penalises_exactly_the_violations():
    # A slack range of 300 does not fit 8 bits, so the step doubles and x0's
    # coefficient rounds to zero; x0 never decides feasibility here.
    with pytest.warns(UserWarning, match="rounded to steps of 2"):
        problem = BinaryOptimizationProblem(
            -np.eye(2), constraints=[LinearConstraint([1, 600], "<=", 300)]
        )
    assert n_slack(problem, 2) == 8
    assert_penalty_zero_iff_feasible(problem, n_decision=2)


def test_two_inequalities_on_integer_labels_get_their_own_slack():
    problem = _constrained(
        LinearConstraint([1, 1, 1], "<=", 1), LinearConstraint([1, 2, 0], ">=", 1)
    )
    first, second = ([label for label, _ in slack.terms] for slack in problem._slacks)
    assert first == [3]
    assert second == [4, 5]
    assert problem.canonical_problem.variable_order == tuple(range(6))
    assert_penalty_zero_iff_feasible(problem, n_decision=3)


@pytest.mark.parametrize(
    "constraints",
    [
        [LinearConstraint([1, 1, 1], "<=", 1)],
        [LinearConstraint([2, -1, 3], ">=", 2)],
        [LinearConstraint([1, 1, 1], "<=", 2), LinearConstraint([1, 2, 0], ">=", 1)],
    ],
    ids=["leq", "geq", "two"],
)
def test_completion_zeroes_the_penalty_for_every_feasible_decision(constraints):
    problem = _constrained(*constraints)
    for bits in itertools.product((0, 1), repeat=3):
        if all(c.is_satisfied(dict(enumerate(bits))) for c in constraints):
            assignment = "".join(map(str, bits))
            completed = problem.complete_assignment(assignment)
            assert penalty_at(problem, completed) == pytest.approx(0.0, abs=1e-9)
            assert problem.is_feasible(assignment)


def test_complete_assignment_appends_slack_after_the_decision_bits():
    problem = _constrained(LinearConstraint([1, 1, 1], "<=", 2))
    completed = problem.complete_assignment("110")
    assert len(completed) == problem.canonical_problem.n_vars > 3
    assert completed.startswith("110")
    assert problem.decision_variables == (0, 1, 2)
    assert penalty_at(problem, completed) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("name", ["slack____0", "slack_divi__0"])
def test_user_labels_shaped_like_slack_names_are_kept(name):
    bqm = dimod.BinaryQuadraticModel({"a": -1.0, name: -1.0}, {}, 0.0, "BINARY")
    with fail_after(10):
        problem = BinaryOptimizationProblem(
            bqm, constraints=[LinearConstraint({"a": 1, name: 1}, "<=", 1)]
        )
    assert {"a", name} < set(problem.canonical_problem.variable_order)
    assert_penalty_zero_iff_feasible(problem, n_decision=2)


_FLOATS = [0.15763401497257323, 0.08892135493055972, 0.06583280005864131]


@pytest.mark.parametrize(
    "coefficients, sense, bound, match",
    [
        ([np.pi, np.e, np.sqrt(2)], "<=", np.pi + np.e, "rounded to steps"),
        # Exact at steps of 2.5, but a slack range of 800 there forces steps of 10.
        (2.5 * np.arange(1, 41), "<=", 2000, "rounded to steps of 10"),
        (_FLOATS, "==", _FLOATS[1] + _FLOATS[2], "rounded to steps"),
        ([3.4796921, 4.9014428], "==", 8.3811349, "rounded to steps"),
        ([1 + 2.7e-12] * 3, "==", 3, "rounded to steps"),
        ({0: 1e5, 1: 1e-7, 2: 1e-7}, "==", 1e5, "rounded to steps"),
        ([1e8, 1e8, 2e8 + 1, 1], "==", 2e8 + 1, "rounded to steps"),
        ([2**20 + 1, 1], "==", 2**20 + 1, "rounded to steps"),
        ([1, 1 / 1000003], "==", 1, "rounded to steps"),
    ],
    ids=[
        "irrational",
        "slack-too-wide",
        "float-equality",
        "seven-places",
        "off-by-noise",
        "tiny-coefficients",
        "beyond-float-precision",
        "past-integer-limit",
        "past-denominator-limit",
    ],
)
def test_inexact_encodings_warn(coefficients, sense, bound, match):
    with pytest.warns(UserWarning, match=match):
        BinaryOptimizationProblem(
            np.diag(-np.ones(len(coefficients))),
            constraints=[LinearConstraint(coefficients, sense, bound)],
        )


_NAMED = dimod.BinaryQuadraticModel(
    {"a": -1.0, "b": -1.0, ("slack", 0, 0): -1.0}, {}, 0.0, "BINARY"
)


@pytest.mark.parametrize(
    "problem, constraint, kwargs, match",
    [
        (OBJECTIVE, LinearConstraint([1, 1, 1], ">=", 4), {}, "ranges over"),
        (OBJECTIVE, LinearConstraint([1, 1, 1], "==", 4), {}, "ranges over"),
        (OBJECTIVE, LinearConstraint([2, 4, 6], "==", 5), {}, "multiple of 2"),
        (
            OBJECTIVE,
            LinearConstraint([1, 1, 1], "==", 1),
            {"decomposer": object()},
            "decomposer",
        ),
        (
            np.diag(-np.ones(300)),
            LinearConstraint([1] * 300, ">=", 1),
            {},
            "more than 8 slack bits",
        ),
        # Rounded to fit 8 slack bits, it would always hold.
        (-np.eye(4), LinearConstraint([100, 100, 56, 1], "<=", 256), {}, "always hold"),
        (_NAMED, LinearConstraint({"a": 1, "b": 1}, "<=", 1), {}, "reserved"),
        (OBJECTIVE, LinearConstraint({0: 1, 5: 1}, "<=", 1), {}, "not in the problem"),
    ],
    ids=[
        "unreachable-geq",
        "unreachable-eq",
        "no-combination",
        "decomposer",
        "slack-bits",
        "rounded-trivial",
        "reserved-label",
        "unknown-variable",
    ],
)
def test_invalid_problems_raise(problem, constraint, kwargs, match):
    with pytest.raises(ValueError, match=match):
        BinaryOptimizationProblem(problem, constraints=[constraint], **kwargs)


def test_assignments_drop_slack_before_decode_and_energy():
    problem = _constrained(LinearConstraint([1, 1, 1], "<=", 1), penalty_weight=10.0)
    slack = "0" * n_slack(problem, 3)
    assert problem.extract_assignments(["101" + slack, "111" + slack]) == [
        "101",
        "111",
    ]
    np.testing.assert_array_equal(problem.decode_fn("101"), [1, 0, 1])
    assert problem.compute_energy("111") == -6.0


class _OddParityProblem(BinaryOptimizationProblem):
    def is_feasible(self, bitstring: str) -> bool:
        return bitstring.count("1") % 2 == 1


_BATCH_HUBO = {
    ("a", "b", "c"): 2.0,
    ("b", "d"): -1.5,
    ("a",): 0.5,
    ("c", "d", "e"): 1.0,
    (): 0.7,
}
_BATCH_CONSTRAINTS = [
    LinearConstraint({"a": 1, "b": 2, "d": 1}, "<=", 2),
    LinearConstraint({"c": 1, "e": 1}, ">=", 1),
    LinearConstraint({"a": 1, "e": 1}, "==", 1),
]


@pytest.mark.parametrize(
    "hamiltonian_builder, constraints",
    [
        ("native", _BATCH_CONSTRAINTS),
        ("quadratized", _BATCH_CONSTRAINTS),
        ("native", []),
    ],
    ids=["native", "quadratized", "unconstrained"],
)
def test_batch_mask_matches_the_per_bitstring_check(hamiltonian_builder, constraints):
    problem = BinaryOptimizationProblem(
        _BATCH_HUBO, hamiltonian_builder=hamiltonian_builder, constraints=constraints
    )
    n_vars = len(problem.objective_canonical_problem.variable_order)
    bitstrings = ["".join(bits) for bits in itertools.product("01", repeat=n_vars)]

    mask = list(problem._feasible_mask(bitstrings))

    assert mask == [problem.is_feasible(b) for b in bitstrings]
    assert (not all(mask)) == bool(constraints)
    assert list(problem._feasible_mask([])) == []


def test_rank_feasible_energies_are_exactly_compute_energy():
    problem = BinaryOptimizationProblem(_BATCH_HUBO, constraints=_BATCH_CONSTRAINTS)
    n_vars = len(problem.objective_canonical_problem.variable_order)
    samples = [("".join(bits), 1.0) for bits in itertools.product("01", repeat=n_vars)]

    ranked = problem._rank_feasible(samples, "filter", None)

    assert ranked
    assert [s.energy for s in ranked] == [
        problem.compute_energy(s.bitstring) for s in ranked
    ]


@pytest.mark.parametrize("n", [0, 1, 10, 100, 4096])
def test_top_n_ranking_matches_the_fully_exact_one_on_tied_energies(n):
    """0.1-scaled weights make many energies tie only in exact arithmetic."""
    rng = np.random.default_rng(5)
    problem = BinaryOptimizationProblem(
        np.triu(np.round(rng.normal(size=(12, 12)), 1)),
        constraints=[LinearConstraint([1] * 12, "<=", 8)],
    )
    samples = [
        ("".join(bits), 1.0 / 4096) for bits in itertools.product("01", repeat=12)
    ]

    top = problem._rank_feasible(samples, "filter", None, n)
    full = problem._rank_feasible(samples, "filter", None)[:n]

    assert top == full
    assert [s.energy for s in top] == [problem.compute_energy(s.bitstring) for s in top]


def test_batch_mask_follows_a_subclass_feasibility_rule():
    problem = _OddParityProblem(OBJECTIVE)

    mask = problem._feasible_mask(["000", "100", "110", "111"])

    assert list(mask) == [False, True, False, True]


def test_constrained_variable_keeps_its_qubit_when_terms_cancel():
    problem = BinaryOptimizationProblem(
        np.diag([1.0, -1.0]), constraints=[LinearConstraint([1, 0], "==", 1)]
    )
    assert problem.cost_hamiltonian.num_qubits == 2
    assert problem.is_feasible("10")
    assert not problem.is_feasible("01")


def test_user_labels_do_not_collide_with_dimod_slack_names():
    names = ["a", "slack_slack_0", "slack_divi_0"]
    bqm = dimod.BinaryQuadraticModel({v: -1.0 for v in names}, {}, 0.0, "BINARY")
    problem = BinaryOptimizationProblem(
        bqm, constraints=[LinearConstraint(dict.fromkeys(names, 1), "<=", 2)]
    )
    assert set(names) < set(problem.canonical_problem.variable_order)
    assert_penalty_zero_iff_feasible(problem, n_decision=3)


def test_quadratized_samples_reduce_to_decision_assignments():
    hubo = {(0, 1, 2): -3.0, (0,): 1.0, (1,): 1.0, (2,): 1.0, (3,): -1.0}
    problem = BinaryOptimizationProblem(
        hubo,
        constraints=[LinearConstraint([1, 1, 1, 1], "<=", 3)],
        hamiltonian_builder="quadratized",
    )
    n_qubits = problem.cost_hamiltonian.num_qubits
    measured = ["".join(bits) for bits in itertools.product("01", repeat=n_qubits)]

    assignments = problem.extract_assignments(measured)

    assert n_qubits > 4
    assert set(assignments) == {
        "".join(bits) for bits in itertools.product("01", repeat=4)
    }


def test_numpy_integer_labels_keep_slack_after_the_decision_variables():
    bqm = dimod.BinaryQuadraticModel(
        {np.int64(i): -1.0 for i in range(3)}, {}, 0.0, "BINARY"
    )
    problem = BinaryOptimizationProblem(
        bqm, constraints=[LinearConstraint([1, 1, 1], "<=", 1)]
    )
    assert problem.canonical_problem.variable_order[:3] == (0, 1, 2)


def test_constrained_problem_survives_pickling():
    problem = _constrained(LinearConstraint([1, 1, 1], "<=", 1))
    restored = pickle.loads(pickle.dumps(problem))
    assert restored.is_feasible("100")
    assert not restored.is_feasible("110")


@pytest.mark.parametrize(
    "user_penalty, offset, scale",
    [(np.diag([5.0, 0.0, 0.0]), 0.0, 5.0), ({(): 3.0, (0,): 1.0}, 3.0, 1.0)],
    ids=["matrix", "with-offset"],
)
def test_constraints_add_to_user_penalty(user_penalty, offset, scale):
    constraint = LinearConstraint([1, 1, 1], "==", 1)
    combined = _constrained(constraint, penalty=user_penalty)
    alone = _constrained(constraint)
    for _, assignment in iter_assignments(combined):
        assert polynomial_value(
            combined.penalty_canonical_problem.terms, assignment
        ) == pytest.approx(
            polynomial_value(alone.penalty_canonical_problem.terms, assignment)
            + offset
            + scale * assignment[0]
        )


@pytest.mark.parametrize(
    "problem, constraint, decision, decoded",
    [
        (
            OBJECTIVE,
            LinearConstraint([2, -1, 3], ">=", 2),
            {0: 1, 1: 1, 2: 1},
            [1, 1, 1],
        ),
        (
            dimod.BinaryQuadraticModel({"a": -1.0, "b": -1.0}, {}, 0.0, "BINARY"),
            LinearConstraint({"a": 1, "b": 1}, "<=", 1),
            {"a": 1, "b": 0},
            {"a": 1, "b": 0},
        ),
    ],
    ids=["integer-labels", "named-labels"],
)
def test_completed_bitstring_zeroes_the_penalty(problem, constraint, decision, decoded):
    problem = BinaryOptimizationProblem(problem, constraints=[constraint])
    assignment = "".join(str(bit) for bit in decision.values())
    completed = problem.complete_assignment(assignment)
    assert penalty_at(problem, completed) == pytest.approx(0.0, abs=1e-9)
    assert problem.is_feasible(assignment)
    np.testing.assert_equal(problem.decode_fn(assignment), decoded)
