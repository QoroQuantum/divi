# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for algorithm tests (explicit import only)."""

import importlib.util

import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit

from divi.backends.characterization import CharacterizationResult
from divi.qprog.algorithms._ansatze import _rotation_schedule

needs_qiskit_nature = pytest.mark.skipif(
    importlib.util.find_spec("qiskit_nature") is None,
    reason="requires the 'chem' extra",
)

needs_pyscf = pytest.mark.skipif(
    importlib.util.find_spec("pyscf") is None,
    reason="requires the 'chem' extra",
)

needs_ffsim = pytest.mark.skipif(
    importlib.util.find_spec("ffsim") is None,
    reason="requires the 'chem' extra",
)


def compute_rotation_matrix(params, n_orb: int, depth: int | None = None) -> np.ndarray:
    """One-particle matrix one spin sector's LUCJ rotation block realises: gates
    in schedule order, composing right to left, then the per-orbital phases."""
    values = np.asarray(params, dtype=float)
    schedule = _rotation_schedule(n_orb, depth)
    n_gates = len(schedule)
    # Zero-padded, so the sandwiched layout, which has no orbital phases, works.
    orbital_phases = np.zeros(n_orb)
    supplied = values[2 * n_gates :]
    orbital_phases[: len(supplied)] = supplied
    angles = values[0 : 2 * n_gates : 2]
    gate_phases = values[1 : 2 * n_gates : 2]
    cosines, sines = np.cos(angles / 2), np.sin(angles / 2)
    upper = -1j * sines * np.exp(-1j * gate_phases)
    lower = -1j * sines * np.exp(1j * gate_phases)
    matrix = np.eye(n_orb, dtype=complex)
    for index, orbital in enumerate(schedule):
        row_a, row_b = matrix[orbital].copy(), matrix[orbital + 1].copy()
        matrix[orbital] = cosines[index] * row_a + upper[index] * row_b
        matrix[orbital + 1] = lower[index] * row_a + cosines[index] * row_b
    return np.exp(1j * orbital_phases)[:, None] * matrix


def gate_names(qc: QuantumCircuit) -> list[str]:
    return [instr.operation.name for instr in qc.data]


def gate_qubits(qc: QuantumCircuit) -> list[list[int]]:
    return [[qc.find_bit(q).index for q in instr.qubits] for instr in qc.data]


def amplitudes(t1_alpha, t1_beta, t2_opposite):
    """UCCSD amplitudes with the given singles and opposite-spin doubles, and no
    same-spin doubles."""
    t2_opposite = np.asarray(t2_opposite)
    return (
        (np.asarray(t1_alpha), np.asarray(t1_beta)),
        (np.zeros_like(t2_opposite), t2_opposite, np.zeros_like(t2_opposite)),
    )


def one_pair_amplitudes(double, single=0.0):
    """UCCSD amplitudes for one occupied and one virtual orbital per spin."""
    return amplitudes(
        np.full((1, 1), single),
        np.full((1, 1), -single),
        np.full((1, 1, 1, 1), double),
    )


#: Two layers recommended for sampling, three for the lowest energy.
TWO_LAYER_REPORT = {
    "recommended_layers": 3,
    "recommended_layers_for_sampling": 2,
    "curve": [
        {"layers": 2, "gammas": [0.1, 0.2], "betas": [0.3, 0.4]},
        {"layers": 3, "gammas": [0.1, 0.2, 0.3], "betas": [0.4, 0.5, 0.6]},
    ],
}


def make_characterization(qaoa_section: dict) -> CharacterizationResult:
    """A completed characterisation whose ``qaoa`` section is ``qaoa_section``."""
    return CharacterizationResult(
        job_id="job-1", status="COMPLETED", report={"qaoa": qaoa_section}
    )


def seed_best_probs(program, probs: dict[str, float], key=0) -> None:
    """Give ``program`` a sampled distribution, as a finished run leaves it."""
    program._results["best_probs"] = {key: probs}
    program._losses_history = [{0: -1.0}]
