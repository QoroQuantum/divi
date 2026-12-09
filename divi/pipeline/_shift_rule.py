# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""The parameter-shift rule of circuits whose parameters' frequencies are known."""

from collections.abc import Sequence
from typing import cast

import numpy as np
import numpy.typing as npt

from .abc import ContractViolation

#: One parameter's ``(omega, order)``, or ``None`` when unknown.
Frequencies = Sequence[tuple[float, int] | None]


def require_known_frequencies(
    frequencies: Frequencies,
) -> tuple[tuple[float, int], ...]:
    """Every parameter's ``(omega, order)``.

    Raises:
        ContractViolation: If a parameter's frequencies are unknown.
    """
    unknown = [index for index, entry in enumerate(frequencies) if entry is None]
    if unknown:
        raise ContractViolation(
            f"Parameters {unknown} have no known frequencies: each drives a "
            "gate outside the supported rotations, enters an angle "
            "non-linearly or through another symbol, carries incommensurate "
            "frequencies, or is a cost angle under stochastic or approximate "
            "trotterisation. Use an optimizer that does not need them, such "
            "as SPSA, or adjoint differentiation for gradients."
        )
    return cast(tuple[tuple[float, int], ...], tuple(frequencies))


def build_shift_rule(
    frequencies: Frequencies,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The exact parameter-shift rule, ``2 * order`` evaluations per parameter.

    Returns:
        ``(shifts, weights)``: a ``(n_evaluations, n_params)`` array of offsets to
        add to the parameter vector, and a ``(n_params, n_evaluations)`` array
        whose product with the evaluated values is the derivative.

    Raises:
        ContractViolation: If a parameter's frequencies are unknown.
    """
    families = require_known_frequencies(frequencies)
    n_params = len(families)
    n_evaluations = sum(2 * order for _, order in families)
    shifts_out = np.zeros((n_evaluations, n_params))
    weights_out = np.zeros((n_params, n_evaluations))
    offset = 0
    for index, (omega, order) in enumerate(families):
        term = np.arange(1, 2 * order + 1)
        shifts = (2 * term - 1) * np.pi / (2 * order * omega)
        # Fold the shifts into one period, centred on zero.
        period = 2.0 * np.pi / omega
        shifts = (shifts + 0.5 * period) % period - 0.5 * period
        coefficients = (
            (-1.0) ** (term - 1)
            * omega
            / (4 * order * np.sin((2 * term - 1) * np.pi / (4 * order)) ** 2)
        )
        stop = offset + len(shifts)
        shifts_out[offset:stop, index] = shifts
        weights_out[index, offset:stop] = coefficients
        offset = stop
    return shifts_out, weights_out
