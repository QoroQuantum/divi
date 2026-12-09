# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the parameter-shift rule built from each parameter's frequencies."""

import numpy as np
import pytest

from divi.pipeline import ContractViolation
from divi.pipeline._shift_rule import build_shift_rule, require_known_frequencies
from tests._helpers import exact_match
from tests.qprog._helpers import build_unknown_frequencies_message


@pytest.mark.parametrize(
    "call", [require_known_frequencies, build_shift_rule], ids=["frequencies", "rule"]
)
def test_unknown_frequencies_are_a_contract_violation(call):
    message = build_unknown_frequencies_message([1, 3])
    with pytest.raises(ContractViolation, match=exact_match(message)):
        call(((1.0, 1), None, (1.0, 1), None))


def test_unit_frequency_reproduces_the_two_term_rule():
    shifts, weights = build_shift_rule(((1.0, 1),) * 2)
    half = np.pi / 2
    np.testing.assert_allclose(shifts, [[half, 0], [-half, 0], [0, half], [0, -half]])
    np.testing.assert_allclose(weights, [[0.5, -0.5, 0.0, 0.0], [0.0, 0.0, 0.5, -0.5]])


def test_frequencies_may_differ_between_parameters():
    """A ragged rule is one flat batch, not padded rows per parameter."""
    shifts, weights = build_shift_rule(((1.0, 1), (0.5, 4)))
    assert shifts.shape == (2 + 8, 2)
    assert np.count_nonzero(weights[0]) == 2
    assert np.count_nonzero(weights[1]) == 8
    np.testing.assert_array_equal(np.nonzero(weights[0])[0], [0, 1])
    assert np.count_nonzero(shifts[:2, 1]) == 0
    assert np.count_nonzero(shifts[2:, 0]) == 0


def test_shifts_fold_into_the_principal_interval():
    shifts, _ = build_shift_rule(((0.5, 2),))
    # Unfolded these are (2k-1) * pi/2 for k = 1..4; the period is 4 * pi.
    np.testing.assert_allclose(
        shifts[:, 0], [np.pi / 2, 3 * np.pi / 2, -3 * np.pi / 2, -np.pi / 2]
    )


@pytest.mark.parametrize("omega, order", [(1.0, 1), (2.0, 1), (1.0, 2), (0.5, 4)])
def test_shift_rule_differentiates_its_own_frequency_family_exactly(omega, order):
    """The rule is exact on any trigonometric polynomial it declares."""
    rng = np.random.default_rng(0)
    cosines = rng.normal(size=order + 1)
    sines = rng.normal(size=order + 1)

    def energy(theta):
        return sum(
            cosines[r] * np.cos(r * omega * theta)
            + sines[r] * np.sin(r * omega * theta)
            for r in range(order + 1)
        )

    def derivative(theta):
        return sum(
            r
            * omega
            * (
                -cosines[r] * np.sin(r * omega * theta)
                + sines[r] * np.cos(r * omega * theta)
            )
            for r in range(order + 1)
        )

    shifts, weights = build_shift_rule(((omega, order),))
    for theta in rng.uniform(-3.0, 3.0, 5):
        values = np.array([energy(theta + row[0]) for row in shifts])
        assert (weights @ values)[0] == pytest.approx(derivative(theta), abs=1e-9)
