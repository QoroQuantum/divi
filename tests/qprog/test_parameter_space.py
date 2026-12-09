# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ParameterSpace, the harmonic structure of a program's parameters."""

import numpy as np
import pytest

from divi.pipeline import ContractViolation
from divi.qprog import ParameterSpace
from tests._helpers import exact_match
from tests.qprog._helpers import build_unknown_frequencies_message

_TWO_PI = 2 * np.pi


@pytest.mark.parametrize(
    ("frequencies", "message"),
    [
        (((0.0, 1),), "omega must be positive; got 0.0."),
        (((np.nan, 1),), "omega must be positive; got nan."),
        (((1.0, 0),), "order must be a positive integer; got 0."),
        (((1.0, 1.5),), "order must be a positive integer; got 1.5."),
        (((1.0, True),), "order must be a positive integer; got True."),
    ],
    ids=["zero-omega", "nan-omega", "zero-order", "fractional-order", "boolean-order"],
)
def test_rejects_invalid_frequencies(frequencies, message):
    with pytest.raises(ValueError, match=exact_match(message)):
        ParameterSpace(frequencies)


def test_periods_follow_the_base_frequency():
    space = ParameterSpace(((1.0, 1), (0.5, 2), (2.0, 3), None))

    np.testing.assert_allclose(space.periods, [_TWO_PI, 4 * np.pi, np.pi, np.nan])


def test_search_widths_are_periods_up_to_four_pi():
    space = ParameterSpace(((1.0, 1), (2.0, 1), (0.5, 2), (0.25, 4), None))

    np.testing.assert_allclose(
        space.search_widths, [_TWO_PI, np.pi, 4 * np.pi, _TWO_PI, _TWO_PI]
    )


def test_wrap_moves_points_by_whole_periods_and_leaves_unknown_ones():
    space = ParameterSpace(((0.5, 1), (2.0, 1), None))

    wrapped = space.wrap(
        np.array([[4 * np.pi + 0.1, np.pi + 0.2, 9.0], [-0.1, -0.2, -9.0]]),
        np.zeros(3),
    )

    np.testing.assert_allclose(wrapped, [[0.1, 0.2, 9.0], [-0.1, -0.2, -9.0]])


def test_build_population_keeps_the_center_as_its_first_set():
    space = ParameterSpace(((1.0, 1), (0.5, 2)))
    center = np.array([0.3, -0.2])

    population = space.build_population(center, 6, np.random.default_rng(0))

    assert population.shape == (6, 2)
    np.testing.assert_array_equal(population[0], center)
    assert len(np.unique(population, axis=0)) == 6


def test_build_population_of_one_set_is_the_center():
    population = ParameterSpace(((1.0, 1),) * 3).build_population(
        np.array([0.1, 0.2, 0.3]), 1, np.random.default_rng(0)
    )

    np.testing.assert_array_equal(population, [[0.1, 0.2, 0.3]])


def test_build_population_spread_scales_with_the_search_width():
    space = ParameterSpace(((1.0, 1), (0.5, 2), (2.0, 1), None))

    population = space.build_population(np.zeros(4), 20_000, np.random.default_rng(0))

    spread = population[1:].std(axis=0)
    np.testing.assert_allclose(spread / spread[0], [1.0, 2.0, 0.5, 1.0], rtol=0.05)


def test_require_known_frequencies_narrows_a_fully_known_space():
    assert ParameterSpace(((1.0, 1), (0.5, 2))).require_known_frequencies() == (
        (1.0, 1),
        (0.5, 2),
    )


@pytest.mark.parametrize(
    "call",
    [ParameterSpace.require_known_frequencies, ParameterSpace.compute_shift_rule],
    ids=["frequencies", "rule"],
)
def test_unknown_frequencies_are_a_contract_violation(call):
    message = build_unknown_frequencies_message([1, 3])
    with pytest.raises(ContractViolation, match=exact_match(message)):
        call(ParameterSpace(((1.0, 1), None, (1.0, 1), None)))
