# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Cost-function domain logic: molecular Hamiltonians, mixer and driver
operators, binary-polynomial normalisation and evaluation, and QUBO/HUBO-to-Ising
conversion. Trotterization strategies live in
:mod:`divi.hamiltonians.trotterization`.
"""

from ._openfermion import qubit_operator_to_spo
from ._ising import (
    BinaryToIsingConverter,
    IsingEncoding,
    IsingResult,
    NativeIsingConverter,
    QuadratizedIsingConverter,
    qubo_to_ising,
    qubo_to_spo,
)
from ._mixers import (
    bit_driver,
    bit_flip_mixer,
    edge_driver,
    x_mixer,
    xy_mixer,
)
from ._molecular import (
    MoleculeLike,
    molecular_hamiltonian,
    molecular_hamiltonian_from_pyscf,
)
from ._polynomial import (
    compile_problem,
    hubo_to_binary_polynomial,
    normalize_binary_polynomial_problem,
    qubo_to_binary_polynomial,
    qubo_to_matrix,
)
from ._rdm import sum_spin_rdms
from ._term_ops import compute_cost_scale, to_spo
from ._types import (
    BinaryPolynomialProblem,
    CompiledBinaryPolynomial,
    HUBOProblemTypes,
    HUBOTerm,
    QUBOProblemTypes,
)

__all__ = [
    "BinaryPolynomialProblem",
    "BinaryToIsingConverter",
    "CompiledBinaryPolynomial",
    "HUBOProblemTypes",
    "HUBOTerm",
    "IsingEncoding",
    "IsingResult",
    "MoleculeLike",
    "NativeIsingConverter",
    "QUBOProblemTypes",
    "QuadratizedIsingConverter",
    "bit_driver",
    "molecular_hamiltonian",
    "molecular_hamiltonian_from_pyscf",
    "qubit_operator_to_spo",
    "to_spo",
    "bit_flip_mixer",
    "compile_problem",
    "compute_cost_scale",
    "edge_driver",
    "hubo_to_binary_polynomial",
    "normalize_binary_polynomial_problem",
    "qubo_to_binary_polynomial",
    "qubo_to_ising",
    "qubo_to_matrix",
    "qubo_to_spo",
    "sum_spin_rdms",
    "x_mixer",
    "xy_mixer",
]
