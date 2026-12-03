# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared builders, constants, and cost functions for optimizer tests."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import RYGate, RZGate
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

from divi.circuits import MetaCircuit
from divi.qprog import VariationalQuantumAlgorithm
from divi.qprog.algorithms import VQE, CustomVQA, GenericLayerAnsatz
from divi.qprog.problems import HamiltonianProblem
from tests._helpers import exact_match

#: The message of a run that saw no finite cost in ``nit`` iterations.
NO_FINITE_COST = (
    "Optimisation failed: no finite cost value was observed in {nit} iterations."
)

ZERO_ITERATIONS = exact_match(
    "max_iterations must be >= 1, got 0; the optimisation loop performs no "
    "evaluation with zero steps."
)
#: Eigenvalues of the bowl the noisy contracts descend; condition number 10. Its
#: length fixes the parameter count for every ``noisy_bowl`` run.
BOWL_CURVATURE = np.logspace(0.0, 1.0, 4)


def program_with_cost_circuit(mocker, cost_circuit):
    """A ``VariationalQuantumAlgorithm`` stand-in whose cost circuit is
    ``cost_circuit``."""
    program = mocker.MagicMock(spec=VariationalQuantumAlgorithm)
    program.cost_circuit = cost_circuit
    return program


def make_one_qubit_meta(gates, order=None) -> MetaCircuit:
    """``gates`` is a sequence of ``(rotation, parameter name)``; ``order`` names
    the parameter order (defaults to first use)."""
    params = {name: Parameter(name) for _, name in gates}
    qc = QuantumCircuit(1)
    for rotation, name in gates:
        getattr(qc, rotation)(params[name], 0)
    names = order or list(params)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=tuple(params[name] for name in names),
    )


def _require_population(params: np.ndarray) -> np.ndarray:
    """``params``, which must be a 2-D array of parameter sets."""
    if params.ndim != 2:
        raise ValueError(
            "Input params for population cost function must be a 2D array."
        )
    return params


def _require_single_set(params: np.ndarray) -> np.ndarray:
    """``params`` as a one-row 2-D array; it must hold exactly one parameter set."""
    if params.ndim == 2 and params.shape[0] == 1:
        return params
    if params.ndim != 1:
        raise ValueError("Input params for single cost function must be a 1D array.")
    return params[None, :]


def _collapse_single_row(values: np.ndarray) -> float | np.ndarray:
    """``values`` for a batch, or its only entry as a float."""
    return values if len(values) > 1 else float(values[0])


def _compute_sphere_rows(rows: np.ndarray) -> np.ndarray:
    """``sum(x**2)`` of each row."""
    return np.sum(rows**2, axis=1)


def sphere_cost_fn_population(params: np.ndarray) -> np.ndarray:
    """Sphere cost function for a population of parameter sets."""
    return _compute_sphere_rows(_require_population(params))


def sphere_cost_fn_single(params: np.ndarray) -> float:
    """Sphere cost function for a single parameter set."""
    return float(_compute_sphere_rows(_require_single_set(params))[0])


def sphere_cost_fn_batch_aware(params: np.ndarray) -> float | np.ndarray:
    """Sphere cost supporting both one parameter set and a 2-D batch."""
    return _collapse_single_row(_compute_sphere_rows(np.atleast_2d(params)))


def _compute_periodic_rows(rows: np.ndarray) -> np.ndarray:
    """``sum(1 - cos(x))`` of each row: minimum 0 at ``x = 0``, period ``2pi``."""
    return np.sum(1 - np.cos(rows), axis=1)


def periodic_cost_fn_population(params: np.ndarray) -> np.ndarray:
    """Periodic cost function for a population of parameter sets."""
    return _compute_periodic_rows(_require_population(params))


def periodic_cost_fn_single(params: np.ndarray) -> float:
    """Periodic cost function for a single parameter set."""
    return float(_compute_periodic_rows(_require_single_set(params))[0])


def periodic_cost_fn_batch_aware(params: np.ndarray) -> float | np.ndarray:
    """Periodic cost supporting both one parameter set and a 2-D batch."""
    return _collapse_single_row(_compute_periodic_rows(np.atleast_2d(params)))


def noisy_bowl(rng, sigma=0.0, dropout=0.0):
    """Return a noisy quadratic cost and its noise-free scoring function."""

    def true_cost(params):
        rows = np.atleast_2d(np.asarray(params, dtype=np.float64))
        values = 0.5 * np.einsum("ij,j,ij->i", rows, BOWL_CURVATURE, rows)
        return values if rows.shape[0] > 1 else float(values[0])

    def cost_fn(params):
        rows = np.atleast_2d(np.asarray(params, dtype=np.float64))
        values = 0.5 * np.einsum("ij,j,ij->i", rows, BOWL_CURVATURE, rows)
        if sigma:
            values = values + rng.normal(0.0, sigma, size=values.shape)
        if dropout:
            values = np.where(rng.random(values.shape) < dropout, np.nan, values)
        return values if rows.shape[0] > 1 else float(values[0])

    return cost_fn, true_cost


#: QUIVER settings that pin one direction per step with no ``V``/``M`` adaptation.
FIXED_SINGLE_DIRECTION = {"V_init": 1, "V_min": 1, "adapt_V": False, "adapt_M": False}


def callback_trace(optimizer, cost_fn, initial_params, max_iterations, **kwargs):
    """Run ``optimizer`` (seeded with ``default_rng(0)`` unless ``rng`` is given)
    and return its result with every callback ``OptimizeResult``."""
    trace = []
    kwargs.setdefault("rng", np.random.default_rng(0))
    result = optimizer.optimize(
        cost_fn,
        initial_params=np.asarray(initial_params),
        max_iterations=max_iterations,
        callback_fn=trace.append,
        **kwargs,
    )
    return result, trace


def counting_cost_fn(cost_fn=sphere_cost_fn_batch_aware):
    """Wrap ``cost_fn``; returns ``(calls, wrapped)`` with ``calls["n"]`` the call count."""
    calls = {"n": 0}

    def wrapped(params):
        calls["n"] += 1
        return cost_fn(params)

    return calls, wrapped


def count_divergence_warnings(record) -> int:
    """Number of SPSA-family divergence warnings in a recorded warning list."""
    return sum("appears to be diverging" in str(w.message) for w in record)


def bowl_jac(params: np.ndarray) -> np.ndarray:
    """Exact gradient of :func:`noisy_bowl`'s noise-free quadratic."""
    return BOWL_CURVATURE * np.asarray(params, dtype=np.float64)


def bowl_metric(_params: np.ndarray) -> np.ndarray:
    """Positive-definite metric matching the bowl curvature."""
    return np.diag(BOWL_CURVATURE)


def small_vqe(backend, optimizer, **kwargs) -> VQE:
    """Two-qubit, three-term VQE with one RY-RZ layer (seed 1997 unless given)."""
    return VQE(
        HamiltonianProblem(
            SparsePauliOp.from_list([("ZI", 0.5), ("IZ", -0.3), ("XX", 0.2)])
        ),
        ansatz=GenericLayerAnsatz([RYGate, RZGate]),
        n_layers=1,
        backend=backend,
        optimizer=optimizer,
        **{"seed": 1997, **kwargs},
    )


def inject_term_expectations(monkeypatch, term_values) -> list[np.ndarray]:
    """Replace the pullback measurement seam with one branch whose per-term
    expectations and weights are ``term_values(param_sets)``; return the list
    of parameter batches it was called with."""
    calls = []

    def fake(_program, param_sets, _loss_gradient):
        calls.append(np.array(param_sets))
        return {(("circuit", 0),): term_values(param_sets)}

    monkeypatch.setattr("divi.qprog.optimizers.metrics._term_expectations", fake)
    return calls


def data_bound_custom_vqa(backend, optimizer, labels=None, **kwargs) -> CustomVQA:
    """One-qubit CustomVQA with a data angle and a weight angle; supervised when
    ``labels`` are given."""
    x = Parameter("x")
    w = Parameter("w")
    qc = QuantumCircuit(1, 1)
    qc.ry(x, 0)
    qc.rz(w, 0)
    qc.measure(0, 0)
    return CustomVQA(
        qscript=qc,
        data_param_indices=[list(qc.parameters).index(x)],
        feature_batch=np.array([[0.1], [0.3]]),
        labels=labels,
        backend=backend,
        optimizer=optimizer,
        **kwargs,
    )
