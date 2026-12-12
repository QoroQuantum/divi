# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_UTILS_PATH = (
    Path(__file__).resolve().parents[2]
    / "demos"
    / "portfolio_optimization"
    / "utils.py"
)
_spec = importlib.util.spec_from_file_location("portfolio_demo_utils", _UTILS_PATH)
portfolio_demo_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(portfolio_demo_utils)

single_flip_descent = portfolio_demo_utils.single_flip_descent


def _energy(qubo_matrix, x):
    return float(x @ qubo_matrix @ x)


def _random_symmetric_qubo(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return (a + a.T) / 2


class TestSingleFlipDescent:
    def test_adds_assets_that_lower_the_energy(self):
        qubo_matrix = np.diag([-1.0, 2.0, -3.0])

        result = single_flip_descent(qubo_matrix, np.zeros(3, dtype=int))

        np.testing.assert_array_equal(result, [1, 0, 1])

    def test_removes_assets_that_raise_the_energy(self):
        qubo_matrix = np.diag([1.0, -2.0, 3.0])

        result = single_flip_descent(qubo_matrix, np.ones(3, dtype=int))

        np.testing.assert_array_equal(result, [0, 1, 0])

    def test_returns_the_start_when_no_flip_helps(self):
        qubo_matrix = np.array([[1.0, -2.0], [-2.0, 1.0]])
        start = np.array([1, 1])

        result = single_flip_descent(qubo_matrix, start)

        np.testing.assert_array_equal(result, start)

    def test_does_not_modify_the_start(self):
        start = np.zeros(4, dtype=int)

        single_flip_descent(np.diag([-1.0, -1.0, -1.0, -1.0]), start)

        np.testing.assert_array_equal(start, np.zeros(4, dtype=int))

    @pytest.mark.parametrize("seed", range(5))
    def test_ends_where_no_single_flip_lowers_x_q_x(self, seed):
        qubo_matrix = _random_symmetric_qubo(8, seed)
        start = np.random.default_rng(seed).integers(0, 2, size=8)

        result = single_flip_descent(qubo_matrix, start)

        energy = _energy(qubo_matrix, result)
        assert energy <= _energy(qubo_matrix, start)
        for i in range(len(result)):
            flipped = result.copy()
            flipped[i] ^= 1
            assert _energy(qubo_matrix, flipped) >= energy - 1e-12
