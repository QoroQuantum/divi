# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared test helpers for pipeline tests (stages, execute fn, meta circuit factory)."""

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import RYGate, RZGate
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import PauliList, SparsePauliOp

from divi.backends import CircuitRunner, ExecutionResult
from divi.circuits import MetaCircuit
from divi.circuits._payloads import CircuitPayload, flatten_bound_payloads
from divi.circuits.zne import ZNE
from divi.pipeline import (
    CircuitPipeline,
    DiviPerformanceWarning,
    PipelineCadence,
    PipelineEnv,
    PipelineTrace,
    StageOutput,
    dry_run_pipeline,
)
from divi.pipeline._compilation import batch_lineage
from divi.pipeline._grouping import _encode_paulis
from divi.pipeline._result_table import ResultTable
from divi.pipeline.abc import (
    BundleStage,
    ChildResults,
    MetaCircuitBatch,
    SpecStage,
    Stage,
    StageToken,
    _read_param_set_index,
)
from divi.pipeline.stages import (
    CircuitSpecStage,
    MeasurementStage,
    ParameterBindingStage,
    QEMStage,
)
from divi.qprog.algorithms import VQE, GenericLayerAnsatz, HartreeFockAnsatz
from divi.qprog.problems import HamiltonianProblem


class FakeBackend(CircuitRunner):
    """Configurable :class:`CircuitRunner` double for pipeline routing tests.

    Dispatch is an error by default: compile-only tests must never reach the
    backend, and a stage bug that submits during ``expand`` should fail loudly
    rather than be recorded and ignored. Tests that *do* dispatch pass
    ``strict=False`` and read back ``calls``.
    """

    def __init__(
        self,
        *,
        resolves_parameters: bool = False,
        supports_expval: bool = True,
        strict: bool = True,
        shots: int = 100,
    ):
        super().__init__(shots=shots)
        self._resolves_parameters = resolves_parameters
        self._supports_expval = supports_expval
        self._strict = strict
        self.calls: list[tuple[list[CircuitPayload], dict]] = []

    @property
    def supports_expval(self) -> bool:
        return self._supports_expval

    @property
    def resolves_parameters(self) -> bool:
        return self._resolves_parameters

    def submit_circuits(self, payloads, **kwargs) -> ExecutionResult:
        if self._strict:
            raise AssertionError(
                "submit_circuits was called, but this FakeBackend is strict — "
                "the test was not expected to dispatch. Pass strict=False if "
                "it should."
            )
        payloads = list(payloads)
        self.calls.append((payloads, kwargs))
        return ExecutionResult(
            results=[
                {
                    "label": label,
                    "results": dict.fromkeys(kwargs["ham_ops"].split(";"), 0.42),
                }
                for payload in payloads
                for label, _values in payload.parameter_sets
            ]
        )


class DummySpecStage(SpecStage[str]):
    """Simple spec stage that emits a single logical circuit."""

    def __init__(self, meta: MetaCircuit | None = None) -> None:
        super().__init__(name=type(self).__name__)
        self._meta = meta or cast(MetaCircuit, object())

    def expand(self, items: str, env: PipelineEnv) -> StageOutput[MetaCircuitBatch]:
        return StageOutput(batch={(("spec", "circ"),): self._meta})


DROPPED_RESULT_MESSAGE = (
    "A shifted point does not hold the results of its parameter set: the backend "
    "dropped a result, or returned one of another size."
)


class AxisStage(BundleStage):
    """Stage on one axis that passes its results through (it defines no reduce)."""

    def __init__(self, axis: str = "x") -> None:
        super().__init__(name=axis)
        self._axis = axis

    @property
    def axis_name(self) -> str:
        return self._axis

    def expand(self, batch, env):
        return StageOutput(batch=batch)


class SummingStage(AxisStage):
    """Sums each group and records what its ``reduce`` was handed."""

    def __init__(self, axis: str = "x") -> None:
        super().__init__(axis)
        self.calls: list[tuple[dict, object, dict]] = []
        self.envs: list[PipelineEnv] = []

    def reduce(self, results, env, token, *, key):
        self.calls.append((dict(results), token, dict(key)))
        self.envs.append(env)
        return sum(results.values())


class ItemTokenStage(SummingStage):
    tokens_by_item = True

    def expand(self, batch, env):
        return StageOutput(batch=batch, token={})


class FanoutAndSumStage(BundleStage):
    """Fan-out stage used to validate expansion lineage and reduce fan-in."""

    def __init__(self, branch_prefix: str, n_children: int) -> None:
        super().__init__(name=f"{type(self).__name__}:{branch_prefix}")
        self._branch_prefix = branch_prefix
        self._n_children = n_children

    def expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        out: MetaCircuitBatch = {}
        for parent_key, meta in batch.items():
            for idx in range(self._n_children):
                child_key = parent_key + ((self._branch_prefix, idx),)
                out[child_key] = meta
        return StageOutput(batch=out)

    @property
    def axis_name(self) -> str:
        return self._branch_prefix

    def reduce(self, results, env, token, *, key):
        """The children's position-wise sum."""
        first, *rest = results.values()
        return {
            position: term + sum(value[position] for value in rest)
            for position, term in first.items()
        }


class StatefulFanoutStage(FanoutAndSumStage):
    """Fan-out stage whose output is keyed to one evaluation.

    Folds ``env.evaluation_counter`` into the cache key so its output is
    reused across forward passes of one evaluation, then recomputed once the
    counter advances — mirroring QDrift's per-evaluation resampling."""

    def cache_key_extras(self, env):
        return (env.evaluation_counter,)


def _build_binding_pipeline(meta: MetaCircuit) -> CircuitPipeline:
    """The canonical spec → measure → param-bind pipeline over ``meta``."""
    return CircuitPipeline(
        stages=[
            DummySpecStage(meta=meta),
            MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


def run_binding_pipeline(
    meta: MetaCircuit,
    *,
    backend,
    param_sets,
    input_key: str = "x",
) -> PipelineTrace:
    """Drive ``meta`` through the canonical spec → measure → param-bind forward
    pass and return the trace. Covers the dominant per-test pipeline shape;
    tests that vary the stage order (path-selection) build their own list."""
    env = PipelineEnv(backend=backend, param_sets=param_sets)
    return _build_binding_pipeline(meta).run_forward_pass(input_key, env)


#: More bodies than a 256-entry cache holds.
N_MANY_BODIES = 300


def build_many_body_meta() -> MetaCircuit:
    """A ``theta``/``phi`` circuit with ``N_MANY_BODIES`` bodies of distinct text."""
    theta, phi = Parameter("theta"), Parameter("phi")
    bodies = []
    for i in range(N_MANY_BODIES):
        qc = QuantumCircuit(1)
        qc.rx(theta, 0)
        qc.rz(phi, 0)
        qc.ry(0.001 * (i + 1), 0)
        bodies.append(((("body", i),), circuit_to_dag(qc)))
    return MetaCircuit(
        circuit_bodies=tuple(bodies),
        parameters=(theta, phi),
        observable=SparsePauliOp("Z"),
    )


def run_binding_pipeline_twice(backend) -> list[MetaCircuitBatch]:
    """Final batches of two forward passes of one binding pipeline over
    :func:`build_many_body_meta`, at different points."""
    pipeline = _build_binding_pipeline(build_many_body_meta())
    return [
        pipeline.run_forward_pass(
            "x", PipelineEnv(backend=backend, param_sets=[point])
        ).final_batch
        for point in ([1.5, 2.7], [0.3, 0.4])
    ]


def stage_output(trace: PipelineTrace, stage_name: str) -> MetaCircuit:
    """The single MetaCircuit that ``stage_name`` emitted during ``trace``."""
    expansion = next(
        exp for exp in trace.stage_expansions if exp.stage_name == stage_name
    )
    (node,) = expansion.batch.values()
    return node


def stage_body_tags(trace: PipelineTrace, stage_name: str) -> tuple:
    """Body tags ``stage_name`` emitted, from whichever body slot it populated."""
    node = stage_output(trace, stage_name)
    return tuple(tag for tag, _ in node.qasm_bodies or node.circuit_bodies)


def measured_qubits(qasm: str) -> set[int]:
    """Qubit indices measured by a QASM body/string (``measure q[w] -> c[k];``)."""
    return {
        int(line.split("[")[1].split("]")[0])
        for line in qasm.splitlines()
        if line.startswith("measure")
    }


def meta_from_circuit(qc: QuantumCircuit, **kwargs) -> MetaCircuit:
    """MetaCircuit wrapping ``qc`` as its single circuit body.

    ``kwargs`` carry the readout: ``observable=`` for the expval path,
    ``measured_wires=`` for the basis-sampling one.
    """
    return MetaCircuit(circuit_bodies=(((), circuit_to_dag(qc)),), **kwargs)


def two_group_meta() -> MetaCircuit:
    """MetaCircuit with 0.9*Z + 0.4*X for MeasurementStage to produce 2 groups."""
    return meta_with_observable(SparsePauliOp.from_list([("Z", 0.9), ("X", 0.4)]))


def meta_with_observable(observable: SparsePauliOp) -> MetaCircuit:
    """MetaCircuit over ``observable``'s register, carrying it as the observable."""
    qc = QuantumCircuit(observable.num_qubits)
    qc.h(range(observable.num_qubits))
    return meta_from_circuit(qc, observable=observable)


# Ising chain plus a transverse field and one pair-hopping term. The hopping
# term is what makes a width-4 basis change, so grouping has real work to do.
FOUR_QUBIT_HAMILTONIAN = SparsePauliOp.from_sparse_list(
    [("ZZ", [q, q + 1], 1.0) for q in range(3)]
    + [("X", [q], 0.5) for q in range(4)]
    + [("XXYY", [0, 1, 2, 3], 0.25)],
    num_qubits=4,
)
N_ELECTRONS = 2

#: The rounding error a reduction through the compiled chain may differ from the
#: stages' own by, in units of one rounding error of the sums it takes.
ROUNDING_UNITS = 8


def h2_vqe(backend, optimizer, **kwargs):
    """A HartreeFock VQE — the boilerplate the dry-run tests share."""
    return VQE(
        HamiltonianProblem(FOUR_QUBIT_HAMILTONIAN, n_electrons=N_ELECTRONS),
        ansatz=HartreeFockAnsatz(),
        n_layers=1,
        backend=backend,
        optimizer=optimizer,
        **kwargs,
    )


def metric_compatible_vqe(backend, optimizer, n_layers: int = 1):
    """A VQE whose GenericLayerAnsatz is compatible with all three metric
    estimators (expval cost, invertible, FS-supported RY/RZ gates)."""
    return VQE(
        HamiltonianProblem(FOUR_QUBIT_HAMILTONIAN, n_electrons=N_ELECTRONS),
        ansatz=GenericLayerAnsatz([RYGate, RZGate]),
        n_layers=n_layers,
        backend=backend,
        optimizer=optimizer,
    )


def parametric_twirlable_meta() -> MetaCircuit:
    """MetaCircuit with CX gates (twirlable) and free parameters (bindable)."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.cx(0, 1)
    qc.ry(phi, 1)
    qc.cx(1, 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(theta, phi),
        observable=SparsePauliOp.from_list([("ZZ", 0.9), ("XX", 0.4)]),
    )


def dry_run_stages(
    stages,
    env,
    *,
    dry=True,
    name="test",
    cadence=PipelineCadence.PER_EVALUATION,
    **pipeline_kwargs,
):
    """Build a pipeline over ``stages``, run one forward pass, and return
    ``(trace, report)`` for that pass.

    These are bare pipelines with no routine behind them, so ``cadence`` is the
    caller's choice rather than a declared one.

    A fresh ``CircuitPipeline`` is built per call, so a real and a dry pass over
    equivalent ``stages`` never share a forward-pass cache.
    """
    pipeline = CircuitPipeline(stages=stages, **pipeline_kwargs)
    trace = pipeline.run_forward_pass("ignored", env, dry=dry)
    report = dry_run_pipeline(name, trace, pipeline.stages, env, cadence)
    return trace, report


def assert_builds_without_performance_warning(stages, **pipeline_kwargs):
    """Construct a ``CircuitPipeline`` over ``stages``, failing on any
    :class:`DiviPerformanceWarning`."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DiviPerformanceWarning)
        CircuitPipeline(stages=stages, **pipeline_kwargs)


def assert_same_fanout(report_a, report_b):
    """Two reports agree on total circuit count and per-stage fan-out factor."""
    assert report_a.total_circuits == report_b.total_circuits
    for stage_a, stage_b in zip(report_a.stages, report_b.stages):
        assert stage_a.factor == stage_b.factor, (
            f"{stage_a.name}: {stage_a.factor} != {stage_b.factor}"
        )


def assert_report_dicts_match(reports_a, reports_b):
    """Per-pipeline report dicts (``QuantumProgram.dry_run`` output) agree
    pipeline-by-pipeline on totals and per-stage fan-out."""
    assert set(reports_a) == set(reports_b)
    for name in reports_a:
        assert_same_fanout(reports_a[name], reports_b[name])


class MisTaggedFanoutStage(BundleStage):
    """Test double: the defining bug of a hand-written fan-out stage.

    Duplicates each body without extending its tag, so execution — which keys
    circuits by tag — would collapse them back into one submission.
    """

    def __init__(self, n_copies: int = 3):
        super().__init__(name="mis-tagged")
        self._n_copies = n_copies

    @property
    def axis_name(self) -> str:
        return "replica"

    @property
    def consumes_dag_bodies(self) -> bool:
        return False

    def expand(self, batch, env):
        return StageOutput(
            batch={
                key: mc.set_circuit_bodies(
                    tuple(
                        (tag, dag)
                        for tag, dag in mc.circuit_bodies
                        for _ in range(self._n_copies)
                    )
                )
                for key, mc in batch.items()
            }
        )


def two_group_pipeline_stages(
    meta: MetaCircuit | None = None,
    fanout: tuple[str, int] | None = None,
) -> list[Stage]:
    """Stages: DummySpecStage(two_group_meta) -> MeasurementStage -> optional FanoutAndSum."""
    stages: list[Stage] = [
        DummySpecStage(meta=meta if meta is not None else two_group_meta()),
        MeasurementStage(),
    ]
    if fanout is not None:
        prefix, n = fanout
        stages.append(FanoutAndSumStage(prefix, n))
    return stages


def build_zne_pipeline(
    extrapolator, spec_stage: SpecStage | None = None
) -> CircuitPipeline:
    """Fold at scales 1, 3 and 5, extrapolate with ``extrapolator``, measure, then
    bind parameters."""
    return CircuitPipeline(
        stages=[
            spec_stage or CircuitSpecStage(),
            QEMStage(ZNE([1, 3, 5], extrapolator=extrapolator)),
            MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


#: Weights Richardson extrapolation to zero gives results at scales 1, 3 and 5.
RICHARDSON_WEIGHTS = np.array([15 / 8, -5 / 4, 3 / 8])


class MaxExtrapolator:
    """An extrapolator that is not linear in its results."""

    def extrapolate(self, scale_factors, results):
        return max(results)


def fill_measurement_groups(
    trace: PipelineTrace, value_of: Callable[[tuple], float], n_param_sets: int = 1
) -> ChildResults:
    """Every branch's result as an expectation-value backend returns it:
    ``value_of(branch_key)`` for each ``ham_ops`` term, over ``n_param_sets``
    parameter sets where the batch defers binding."""
    terms = trace.env_artifacts["ham_ops"].split(";")
    return {
        branch_key: dict.fromkeys(terms, value_of(branch_key))
        for branch_key in batch_lineage(trace.final_batch, n_param_sets).values()
    }


def encode_labels(labels: Sequence[str]) -> npt.NDArray[np.uint8]:
    """Per-term, per-qubit Pauli codes of ``labels`` (qubit 0 rightmost)."""
    return _encode_paulis(PauliList(labels))


def assert_qubit_wise_commuting(
    codes: npt.NDArray[np.uint8], members: Sequence[int]
) -> None:
    """Assert the ``members`` rows of ``codes`` use at most one Pauli per qubit."""
    for column in codes[list(members)].T:
        assert len(np.unique(column[column != 0])) <= 1


def ones_execute_fn(
    trace: PipelineTrace,
    env: PipelineEnv,
) -> ChildResults:
    """``1.0`` at every measurement-group position of every branch."""
    return fill_measurement_groups(trace, lambda _branch_key: 1.0)


def param_set_execute_fn(
    trace: PipelineTrace,
    env: PipelineEnv,
) -> ChildResults:
    """``1.0`` for parameter set 0, ``2.0`` for set 1, and so on, at every
    measurement-group position."""
    return fill_measurement_groups(
        trace, lambda branch_key: 1.0 + _read_param_set_index(branch_key)
    )


def build_measurement_pipeline(meta: MetaCircuit, **stage_kw) -> CircuitPipeline:
    """Pipeline of ``meta`` through a ``MeasurementStage`` built from ``stage_kw``."""
    return CircuitPipeline(
        stages=[DummySpecStage(meta=meta), MeasurementStage(**stage_kw)]
    )


def get_first_node(trace) -> MetaCircuit:
    """The first MetaCircuit in ``trace``'s final batch."""
    return next(iter(trace.final_batch.values()))


def reduce_table(
    stage: Stage,
    results: ChildResults,
    env: PipelineEnv,
    token: StageToken = None,
    foreign_axes: frozenset[str] = frozenset(),
) -> ChildResults:
    """``results`` reduced through ``stage`` as the pipeline does it, in a pipeline
    whose other bundle stages sit on ``foreign_axes``."""
    table = ResultTable(results)
    table.reduce_stage(env, stage, token, foreign_axes)
    return table.to_results()


def histogram_execute_fn(
    trace: PipelineTrace, env: PipelineEnv, seed: int = 0
) -> ChildResults:
    """A seeded three-outcome histogram (all zeros, all ones, alternating) of
    every branch, with counts that differ from branch to branch."""
    rng = np.random.default_rng(seed)
    width = get_first_node(trace).n_qubits
    outcomes = ("0" * width, "1" * width, ("01" * width)[:width])
    return {
        row: dict(zip(outcomes, rng.integers(5, 95, size=3).tolist()))
        for row in batch_lineage(trace.final_batch, len(env.param_sets)).values()
    }


def assert_values_close(
    actual, expected, tolerance: float, nan_ok: bool = False
) -> None:
    """``actual`` is ``expected`` in type, key order and shape, and in every number
    within ``tolerance``."""
    assert type(actual) is type(expected)
    if isinstance(expected, Mapping):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            assert_values_close(actual[key], value, tolerance, nan_ok)
    elif isinstance(expected, Sequence):
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected):
            assert_values_close(got, want, tolerance, nan_ok)
    else:
        assert actual == pytest.approx(expected, abs=tolerance, rel=0, nan_ok=nan_ok)


def run_differentially(
    mocker,
    pipeline: CircuitPipeline,
    env: PipelineEnv,
    execute_fn=histogram_execute_fn,
    *,
    scale: float,
    initial_spec: Any = "x",
    nan_ok: bool = False,
):
    """Run ``pipeline`` once, then reduce the same raw results through each stage's
    own ``reduce`` and check the chain it compiled gives the same values.

    The values agree within ``ROUNDING_UNITS`` units of the rounding error of sums
    of numbers up to ``scale``. A pipeline that fell back to the stages' own
    ``reduce`` leaves no compiled chain and fails.

    Returns:
        The run's result.
    """
    reduction = mocker.spy(CircuitPipeline, "_reduce")
    result = pipeline.run(initial_spec, env, execute_fn=execute_fn)
    _, raw, run_env, plan = reduction.call_args.args
    mocker.stop(reduction)
    assert pipeline._chain_cache
    assert_values_close(
        reduction.spy_return,
        pipeline._reduce_python(raw, run_env, plan),
        ROUNDING_UNITS * np.finfo(np.float64).eps * scale,
        nan_ok,
    )
    return result


class ExpvalBackendSpy(CircuitRunner):
    """Backend that records kwargs and returns per-Pauli expectation values."""

    def __init__(self, shots=100):
        super().__init__(shots=shots)
        self.last_ham_ops: str | None = None

    @property
    def supports_expval(self):
        return True

    def submit_circuits(self, payloads, **kwargs):
        self.last_ham_ops = kwargs.get("ham_ops")
        results = []
        if self.last_ham_ops is not None:
            terms = self.last_ham_ops.split(";")
            for label in flatten_bound_payloads(payloads):
                pauli_dict = {term: 0.1 * (i + 1) for i, term in enumerate(terms)}
                results.append({"label": label, "results": pauli_dict})
        return ExecutionResult(results=results)


class ShotsBackendSpy(CircuitRunner):
    """Shots-based backend (supports_expval=False) for probs tests."""

    @property
    def supports_expval(self):
        return False

    def submit_circuits(self, payloads, **kwargs):
        results = []
        for label, qasm in flatten_bound_payloads(payloads).items():
            match = re.search(r"qreg q\[(\d+)\]", qasm)
            n_qubits = int(match.group(1))
            results.append(
                {
                    "label": label,
                    "results": {"0" * n_qubits: 80, "1" * n_qubits: 20},
                }
            )
        return ExecutionResult(results=results)


class RecordingVJPBackend(CircuitRunner):
    """Answers ``submit_vjp`` with fixed values and records each call."""

    def __init__(self):
        super().__init__(shots=100)
        self.calls: list[tuple[list, str, dict]] = []

    @property
    def supports_expval(self) -> bool:
        return True

    @property
    def supports_vjp(self) -> bool:
        return True

    def submit_circuits(self, payloads, **kwargs):
        raise AssertionError("A VJP run must not submit circuits.")

    def submit_vjp(self, payloads, *, ham_ops, cotangents, cancellation_event=None):
        payloads = list(payloads)
        self.calls.append((payloads, ham_ops, dict(cotangents)))
        terms = ham_ops.split(";")
        return ExecutionResult(
            results=[
                {
                    "label": label,
                    "results": {term: 0.1 * (i + 1) for i, term in enumerate(terms)},
                    "metadata": {"vjp": np.full(len(payload.parameters), float(row))},
                }
                for payload in payloads
                for row, (label, _values) in enumerate(payload.parameter_sets)
            ]
        )


class RecordingBackend(CircuitRunner):
    """Captures kwargs passed to ``submit_circuits`` by ``_default_execute_fn``."""

    def __init__(self, shots: int = 1000, backend_jobs: int = 1) -> None:
        super().__init__(shots=shots)
        self.backend_jobs = backend_jobs
        self.last_circuits: dict[str, str] | None = None
        self.last_kwargs: dict = {}

    @property
    def supports_expval(self) -> bool:
        return False

    def submit_circuits(self, payloads, **kwargs):
        self.last_circuits = flatten_bound_payloads(payloads)
        self.last_kwargs = dict(kwargs)
        results = [
            {"label": label, "results": {"0": kwargs.get("shots_for_label", 100)}}
            for label in self.last_circuits
        ]
        return ExecutionResult(results=results, backend_jobs=self.backend_jobs)


class ParityBackend(RecordingBackend):
    """Reads every qubit as ``0`` at parameter set 0 and as ``1`` at every other."""

    def submit_circuits(self, payloads, **kwargs):
        result = super().submit_circuits(payloads, **kwargs)
        for item in result.results:
            if "param_set:0" not in item["label"].split("/"):
                item["results"] = {"1": sum(item["results"].values())}
        return result
