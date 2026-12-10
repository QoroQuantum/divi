# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from divi.qprog import StopReason
from divi.qprog.optimizers import argmin_finite
from divi.qprog.optimizers._base import build_unconverged_result


@pytest.mark.parametrize(
    "values, expected",
    [
        ([np.nan, 2.0, 1.0], 2),
        ([2.0, np.nan, 1.0], 2),
        ([-np.inf, 1.0], 1),
        ([np.inf, 2.0], 1),
        ([0.5, 0.5, 1.0], 0),
        ([np.float32(1.0), np.float64(0.5)], 1),
        ([np.nan, np.inf], None),
        ([np.nan, -np.inf], None),
        ([np.inf, np.nan], None),
        ([], None),
    ],
    ids=[
        "leading-nan",
        "middle-nan",
        "neg-inf-excluded",
        "pos-inf-excluded",
        "tie-takes-first",
        "mixed-float-widths",
        "nan-and-inf",
        "nan-and-neg-inf",
        "inf-and-nan",
        "empty",
    ],
)
def test_argmin_finite_picks_the_smallest_finite_entry(values, expected):
    assert argmin_finite(values) == expected


@pytest.mark.parametrize(
    "fun, stop_reason",
    [
        (np.float64(0.5), None),
        (np.inf, StopReason.NON_FINITE),
        (None, StopReason.NON_FINITE),
    ],
    ids=["finite", "non-finite", "none-recorded"],
)
def test_build_unconverged_result_reports_a_float_fun(fun, stop_reason):
    result = build_unconverged_result([1, 2], fun, 3)

    np.testing.assert_array_equal(result.x, [1.0, 2.0])
    assert result.x.dtype == np.float64
    assert type(result.fun) is float
    np.testing.assert_equal(result.fun, np.nan if fun is None else fun)
    assert result.get("stop_reason") is stop_reason
