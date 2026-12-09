# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.pipeline._layout."""

import numpy as np
import pytest

from divi.pipeline._layout import (
    UnflattenableError,
    build_value,
    flatten_rows,
    flatten_value,
    scan_value,
)


@pytest.mark.parametrize(
    ("value", "flat"),
    [
        pytest.param(0.5, [0.5], id="scalar"),
        pytest.param([0.5, -1.0], [0.5, -1.0], id="per-observable"),
        pytest.param({0: 0.5, 1: -1.0}, [0.5, -1.0], id="term-results"),
        pytest.param({1: [0.5], 0: [-1.0, 2.0]}, [0.5, -1.0, 2.0], id="nested"),
    ],
)
def test_a_value_flattens_in_its_own_order_and_rebuilds(value, flat):
    shape = scan_value(value, [])

    np.testing.assert_array_equal(flatten_value(value), flat)
    assert build_value(shape, iter(flat)) == value


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([{0: None}], id="none-in-a-dict"),
        pytest.param([{0: True}], id="bool-in-a-dict"),
        pytest.param([{"00": 0.5}], id="histogram"),
        pytest.param([{0: 1.0}, {"1": 2.0}], id="histogram-among-term-dicts"),
        pytest.param([[True]], id="bool-in-a-list"),
        pytest.param([["text"]], id="text"),
        pytest.param([object()], id="object"),
    ],
)
def test_values_that_are_not_numbers_in_integer_keyed_containers_do_not_flatten(
    values,
):
    with pytest.raises(UnflattenableError):
        flatten_rows(values)


def test_term_dicts_and_lists_flatten_to_one_float_array():
    x, layout = flatten_rows([{0: 1, 1: 2.5}, {0: np.float32(1.5)}, {0: 4.0, 1: 5.0}])

    assert x.dtype == np.float64
    assert x.tolist() == [1.0, 2.5, 1.5, 4.0, 5.0]
    assert layout.offsets.tolist() == [0, 2, 3, 5]
