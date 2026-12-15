# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Backend submission of a traced batch."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from operator import itemgetter
from typing import Any

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag

from divi.backends import AsyncJobBackend, ExecutionResult, JobStatus
from divi.backends._cancellation import (
    _cancel_job_on_abort,
    _require_async_backend,
    raise_if_cancelled,
)
from divi.circuits._conversions import _format_bound_param, dag_to_qasm_body
from divi.circuits._core import lower_to_basis_gates
from divi.circuits._payloads import CircuitPayload, flatten_bound_payloads, is_bound
from divi.exceptions import (
    IncrementalEvolutionUnavailableError,
    VJPUnavailableError,
)
from divi.reporting._events import build_polling_event

from ._compilation import (
    _batch_has_free_parameters,
    _build_preamble,
    _collapse_to_parent_results,
    _compile_batch,
)
from .abc import (
    PARAM_SET_AXIS,
    ChildResults,
    ContractViolation,
    MetaCircuitBatch,
    NodeKey,
    PipelineEnv,
    PipelineTrace,
    ResultFormat,
    _read_param_set_index,
)
from .stages import ParameterBindingStage


def _wait_for_async_result(
    backend: AsyncJobBackend, execution_result: ExecutionResult, env: "PipelineEnv"
) -> ExecutionResult:
    """Poll an async backend until job completes, then fetch results."""
    job_id = execution_result.job_id
    if job_id is None:
        raise ValueError("ExecutionResult must have a job_id for async completion")

    # Build the poll callback when progress delivery is bound.
    progress_callback = None
    if env._progress is not None:
        emit, progress_key = env._progress

        def progress_callback(n_polls, status):
            emit(
                build_polling_event(
                    progress_key,
                    job_id=job_id,
                    status=status,
                    attempt=n_polls,
                    limit=backend.max_retries,
                )
            )

    status = backend.poll_job_status(
        execution_result,
        loop_until_complete=True,
        verbose=progress_callback is None,
        progress_callback=progress_callback,
        cancellation_event=env.cancellation_event,
        cancel_on_abort=False,
    )

    if status != JobStatus.COMPLETED:
        raise RuntimeError(
            f"Backend poll_job_status returned unexpected status {status} for job {job_id}"
        )

    return backend.get_job_results(execution_result)


def _build_shot_groups(
    circuits: Mapping[str, str], shots_by_label: Mapping[str, int]
) -> list[list[int]] | None:
    """Translate per-circuit shot allocations into backend ``shot_groups``.

    The backend interface accepts ``shot_groups`` as a list of
    ``[start, end, shots]`` triples covering the iteration order of
    ``circuits``. Consecutive circuits with identical shot counts are
    collapsed into a single range. Returns ``None`` if no circuit has an
    allocation.

    Raises:
        ValueError: If only some circuits have an allocation.
    """
    per_circuit_shots = [shots_by_label.get(label) for label in circuits]
    if all(s is None for s in per_circuit_shots):
        return None

    shot_groups: list[list[int]] = []
    for shots, run in groupby(enumerate(per_circuit_shots), key=itemgetter(1)):
        positions = [i for i, _ in run]
        if shots is None:
            raise ValueError(
                f"Circuit at position {positions[0]} has no per-group shot allocation; "
                "per_group_shots must cover every submitted circuit."
            )
        shot_groups.append([positions[0], positions[-1] + 1, int(shots)])

    return shot_groups


def _measurement_artifacts(batch: MetaCircuitBatch) -> dict[str, Any]:
    """Reconstruct measurement submission metadata from circuit metadata.

    The measurement stage records these on each :class:`MetaCircuit`; this
    gathers them back into the artifact shape used for backend submission and
    dry-run reporting: ``per_group_shots`` for nodes sharing one allocation,
    ``per_param_group_shots`` for nodes with one per parameter set.
    """
    artifacts: dict[str, Any] = {}
    per_group_shots = {
        key: meta.group_shots[0]
        for key, meta in batch.items()
        if meta.group_shots and len(meta.group_shots) == 1
    }
    if per_group_shots:
        artifacts["per_group_shots"] = per_group_shots
    per_param_group_shots = {
        key: dict(enumerate(meta.group_shots))
        for key, meta in batch.items()
        if meta.group_shots and len(meta.group_shots) > 1
    }
    if per_param_group_shots:
        artifacts["per_param_group_shots"] = per_param_group_shots
    ham_ops = next(
        (m.backend_ham_ops for m in batch.values() if m.backend_ham_ops is not None),
        None,
    )
    if ham_ops is not None:
        artifacts["ham_ops"] = ham_ops
    return artifacts


def _record_submission_resources(
    env: PipelineEnv,
    payloads: Sequence[CircuitPayload],
    submit_kwargs: Mapping[str, Any],
) -> None:
    """Add the circuits and samples of one accepted backend submission to the
    run's counts."""
    circuit_count = sum(len(payload.parameter_sets) for payload in payloads)
    env.artifacts["circuit_count"] = (
        env.artifacts.get("circuit_count", 0) + circuit_count
    )
    ham_ops = submit_kwargs.get("ham_ops")
    shot_groups = submit_kwargs.get("shot_groups")
    if ham_ops is not None:
        device_shots = 0
    elif shot_groups is not None:
        device_shots = sum((end - start) * shots for start, end, shots in shot_groups)
    else:
        device_shots = circuit_count * env.effective_shots
    env.artifacts["device_shots"] = env.artifacts.get("device_shots", 0) + device_shots

    if env.estimator_samples is not None:
        env.artifacts["estimator_samples_requested"] = sum(env.estimator_samples)


def _reset_submission_counts(env: PipelineEnv) -> None:
    """Zero the circuit, job and shot counts the submissions of one run add to."""
    env.artifacts.update(circuit_count=0, backend_jobs=0, device_shots=0)
    env.artifacts.setdefault("run_time", 0.0)


def _default_execute_fn(
    trace: PipelineTrace,
    env: PipelineEnv,
) -> ChildResults:
    """Default execute: lower MetaCircuit batch to payloads, then run."""
    backend = env.backend
    if (
        _batch_has_free_parameters(trace.final_batch)
        and not backend.resolves_parameters
    ):
        raise ContractViolation(
            "Batch still carries free parameters at execution, but this "
            "backend cannot resolve them. Ensure ParameterBindingStage ran, "
            "or use a backend that sets resolves_parameters."
        )

    payloads, lineage_by_label, submit_kwargs, copies = _lower_batch(
        trace.final_batch, env, trace.env_artifacts
    )
    result = backend.submit_circuits(
        payloads, cancellation_event=env.cancellation_event, **submit_kwargs
    )
    entries = _await_completed_entries(result, env, payloads, submit_kwargs)
    results = {entry["label"]: entry["results"] for entry in entries}
    results |= {
        label: results[source] for label, source in copies.items() if source in results
    }
    return _collapse_to_parent_results(results, lineage_by_label)


def _resolve_vjp_circuit(
    before_binding: MetaCircuitBatch,
) -> tuple[MetaCircuitBatch, dict[str, Any]]:
    """The measured nodes of the batch submitted just before parameter binding,
    and their measurement artifacts.

    Raises:
        VJPUnavailableError: If those nodes do not fit one vector-Jacobian product
            job: not one circuit, not measured by the backend as expectation
            values, or measured under per-group shot allocations.
    """
    measured = {
        key: node for key, node in before_binding.items() if not node.is_unmeasured
    }
    if not measured:
        return measured, {}
    if len(measured) != 1:
        raise VJPUnavailableError(
            "Vector-Jacobian products need exactly one measured circuit."
        )
    artifacts = _measurement_artifacts(measured)
    (node,) = measured.values()
    if artifacts.get("ham_ops") is None or node.observable is None:
        raise VJPUnavailableError(
            "Vector-Jacobian products need the backend to compute expectation values."
        )
    if node.group_shots:
        raise VJPUnavailableError(
            "Vector-Jacobian products cannot follow per-group shot allocations."
        )
    if node.result_format is not ResultFormat.EXPVALS:
        raise VJPUnavailableError("Vector-Jacobian products need expectation values.")
    return measured, artifacts


def _execute_vjp(
    trace: PipelineTrace,
    env: PipelineEnv,
    *,
    binding: ParameterBindingStage,
    circuit: tuple[MetaCircuitBatch, dict[str, Any]],
    cotangents: Mapping[NodeKey, npt.NDArray[np.float64]],
) -> tuple[ChildResults, npt.NDArray[np.float64]]:
    """Submit the traced circuits for vector-Jacobian products.

    ``circuit`` is what :func:`_resolve_vjp_circuit` gave for ``trace``.
    ``cotangents`` weighs the ``ham_ops`` terms of each circuit's expectation
    values by its branch key, zero where it has none.

    Returns:
        The raw results and the ``(n_param_sets, n_params)`` sums of the
        circuits' products by parameter set.
    """
    measured, artifacts = circuit
    ham_ops = artifacts["ham_ops"]
    payloads, lineage_by_label, submit_kwargs, _ = _lower_batch(
        binding._run_qasm_payloads(measured), env, artifacts
    )
    (node,) = measured.values()
    no_cotangent = np.zeros(len(ham_ops.split(";")))
    # Rounded as bound circuits render them, so cost and gradient share a point.
    rounded = [
        replace(
            payload,
            parameter_sets=tuple(
                (
                    label,
                    tuple(
                        float(_format_bound_param(v, node.precision)) for v in values
                    ),
                )
                for label, values in payload.parameter_sets
            ),
        )
        for payload in payloads
    ]
    result = env.backend.submit_vjp(
        rounded,
        ham_ops=ham_ops,
        cotangents={
            label: cotangents.get(branch, no_cotangent)
            for label, branch in lineage_by_label.items()
        },
        cancellation_event=env.cancellation_event,
    )
    entries = _await_completed_entries(result, env, payloads, submit_kwargs)
    # A parameter a circuit does not reference has zero derivative.
    column_of = {parameter: i for i, parameter in enumerate(node.parameters)}
    parameters_of = {
        label: payload.parameters
        for payload in payloads
        for label, _values in payload.parameter_sets
    }
    gradients = np.zeros(np.shape(env.param_sets))
    for entry in entries:
        idx = _read_param_set_index(lineage_by_label[entry["label"]])
        gradients[
            idx, [column_of[parameter] for parameter in parameters_of[entry["label"]]]
        ] += entry["metadata"]["vjp"]
    raw = _collapse_to_parent_results(
        {entry["label"]: entry["results"] for entry in entries},
        lineage_by_label,
    )
    return raw, gradients


def _execute_incremental(
    trace: PipelineTrace,
    env: PipelineEnv,
    initial_state: QuantumCircuit,
    steps: Sequence[int],
) -> list[ChildResults]:
    """Submit the traced circuit as one step repeated from ``initial_state``.

    Returns:
        The collapsed results at each entry of ``steps``, in order.

    Raises:
        IncrementalEvolutionUnavailableError: If the trace does not measure
            backend expectation values of exactly one bound circuit.
    """
    ham_ops = trace.env_artifacts.get("ham_ops")
    if ham_ops is None:
        raise IncrementalEvolutionUnavailableError(
            "Incremental evolution needs the backend to compute expectation values."
        )
    payloads, lineage_by_label, submit_kwargs, _ = _lower_batch(
        trace.final_batch, env, trace.env_artifacts
    )
    labels = [label for p in payloads for label, _values in p.parameter_sets]
    if len(labels) != 1 or not is_bound(payloads):
        raise IncrementalEvolutionUnavailableError(
            "Incremental evolution needs exactly one bound circuit."
        )
    (payload,), (label,), (node,) = payloads, labels, trace.final_batch.values()
    initial_qasm = _build_preamble(node.n_qubits) + dag_to_qasm_body(
        circuit_to_dag(lower_to_basis_gates(initial_state)),
        precision=node.precision,
    )
    result = env.backend.submit_incremental_evolution(
        initial_qasm,
        payload.circuit,
        steps=steps,
        ham_ops=ham_ops,
        cancellation_event=env.cancellation_event,
    )
    by_step = {
        int(entry["label"]): entry["results"]
        for entry in _await_completed_entries(result, env, payloads, submit_kwargs)
    }
    return [
        _collapse_to_parent_results({label: by_step[k]}, lineage_by_label)
        for k in steps
    ]


def _lower_batch(
    batch: MetaCircuitBatch,
    env: PipelineEnv,
    artifacts: Mapping[str, Any],
) -> tuple[list[CircuitPayload], dict[str, tuple], dict[str, Any], dict[str, str]]:
    """Compile ``batch`` to payloads for one backend submission, a circuit
    repeated across parameter sets once when ``env`` shares repeated circuits.

    Returns the payloads, their ``label -> branch key`` lineage, the
    ``ham_ops``/``shot_groups`` keyword arguments for the backend, and the label
    each left-out row takes its result from.

    Raises:
        ExecutionCancelledError: If the run was cancelled before dispatch.
    """
    payloads, lineage_by_label, shots_by_label = _compile_batch(batch, env.param_sets)
    copies: dict[str, str] = {}
    if env._shares_repeated_circuits:
        payloads, copies = _drop_repeated_rows(payloads, lineage_by_label)
        for label in copies:
            shots_by_label.pop(label, None)

    submit_kwargs: dict[str, Any] = {}
    ham_ops = artifacts.get("ham_ops")
    if ham_ops is not None:
        submit_kwargs["ham_ops"] = ham_ops

    shot_groups = None
    if shots_by_label:
        if not is_bound(payloads):
            raise ValueError(
                "Per-group shot allocation needs bound circuits, but the batch "
                "reached execution with free parameters for the backend to "
                "resolve. Add a ParameterBindingStage to the pipeline so each "
                "circuit is bound before its group's shots are applied."
            )
        shot_groups = _build_shot_groups(
            flatten_bound_payloads(payloads), shots_by_label
        )
        if shot_groups is not None:
            submit_kwargs["shot_groups"] = shot_groups

    raise_if_cancelled(
        env.cancellation_event, "Pipeline execution cancelled before dispatch"
    )
    return payloads, lineage_by_label, submit_kwargs, copies


def _drop_repeated_rows(
    payloads: Sequence[CircuitPayload],
    lineage_by_label: Mapping[str, NodeKey],
) -> tuple[list[CircuitPayload], dict[str, str]]:
    """``payloads`` without the rows that repeat an earlier row's circuit and
    branch but for its parameter set, and the label of the row each left-out one
    repeats."""
    first: dict[tuple, str] = {}
    copies: dict[str, str] = {}
    kept: list[CircuitPayload] = []
    for payload in payloads:
        rows = []
        for label, values in payload.parameter_sets:
            branch = tuple(
                item for item in lineage_by_label[label] if item[0] != PARAM_SET_AXIS
            )
            source = first.setdefault((payload.circuit, values, branch), label)
            if source == label:
                rows.append((label, values))
            else:
                copies[label] = source
        if rows:
            kept.append(replace(payload, parameter_sets=tuple(rows)))
    return kept, copies


def _await_completed_entries(
    result: ExecutionResult,
    env: PipelineEnv,
    payloads: Sequence[CircuitPayload],
    submit_kwargs: Mapping[str, Any],
) -> list[dict]:
    """Wait for ``result`` of the submission of ``payloads``, add its circuits,
    samples, jobs and run time to the run's counts, and return its entries."""
    _record_submission_resources(env, payloads, submit_kwargs)
    env.artifacts["backend_jobs"] = (
        env.artifacts.get("backend_jobs", 0) + result.backend_jobs
    )

    if result.is_async():
        backend = _require_async_backend(env.backend)
        with _cancel_job_on_abort(backend, result):
            result = _wait_for_async_result(backend, result, env)

    if result.results is None:
        raise RuntimeError("Backend returned no results")
    env.artifacts["run_time"] = env.artifacts.get("run_time", 0.0) + result.run_time
    return result.results
