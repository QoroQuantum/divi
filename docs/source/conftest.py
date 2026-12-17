# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Sybil config for testing RST code blocks.

Replaces :class:`~divi.backends.QoroService` with a local stub (no network),
configures matplotlib for headless rendering, and injects a few shared objects
into the snippet namespace.

Run: ``cd docs && make test-snippets``
"""

import os
import shutil
from pathlib import Path

import matplotlib

# Headless backend must be selected before pyplot is imported.
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")
import maestro
import matplotlib.pyplot as plt  # noqa: E402 — after matplotlib.use
import numpy as np
import pennylane as qp
import pytest
from qiskit import QuantumCircuit
from sybil import Sybil
from sybil.parsers.rest import PythonCodeBlockParser, SkipParser
from sybil.region import Lexeme

from divi.backends import (
    AsyncJobBackend,
    ExecutionResult,
    JobConfig,
    JobStatus,
    MaestroConfig,
    MaestroSimulator,
    SimulatorCluster,
)
from divi.circuits._payloads import flatten_bound_payloads
from divi.qprog.initial_states import SuperpositionState

# ---------------------------------------------------------------------------
# Runtime patching for snippet tests
# ---------------------------------------------------------------------------
# Docs show realistic, instructive parameter values (max_iterations=25, shots=
# 10000, 5 bond modifiers, etc.).  Running all of that at full cost in CI
# makes the snippet suite take many minutes with per-test pauses that look
# like hangs.  Mirror the .github/scripts/run_examples.py approach: rewrite the
# snippet source text at exec time to reduce iteration / shot / population
# budgets before running.  The rendered HTML still shows the original values.
SNIPPET_PATCHES: list[tuple[str, str]] = [
    # Guide snippets use standardized parameter values so the patch
    # list stays small.  If you add a new snippet, match these defaults
    # rather than inventing new values.
    #   - ``shots=5000``                    → ``shots=500``
    #   - ``max_iterations=10``             → ``max_iterations=3``
    #   - ``max_iterations_per_depth=10``   → ``max_iterations_per_depth=3``
    ("shots=5000", "shots=500"),
    ("max_iterations=10", "max_iterations=3"),
    ("max_iterations_per_depth=10", "max_iterations_per_depth=3"),
    # ``optimizers.rst`` deliberately uses ``max_iterations=200`` to show
    # early-stopping; patch so CI doesn't spend the full budget if the
    # early-stopping criterion fails to trigger.
    ("max_iterations=200", "max_iterations=10"),
    # VQEHyperparameterSweep — 5 bonds x 2 ansatze collapsed to 2 bonds x 1 ansatz.
    (
        "bond_modifiers=[-0.4, -0.25, 0, 0.25, 0.4]",
        "bond_modifiers=[0, 0.25]",
    ),
    (
        "ansatze=[HartreeFockAnsatz(), UCCSDAnsatz()]",
        "ansatze=[HartreeFockAnsatz()]",
    ),
    # IterativeQAOA depth — 5 QAOA depths → 2.
    ("max_depth=5", "max_depth=2"),
    # MonteCarloOptimizer population, above its default n_best_sets=3.
    ("population_size=10", "population_size=4"),
    # ZNE: fewer scale factors → fewer circuits per iteration.
    ("scale_factors = [1.0, 1.5, 2.0]", "scale_factors = [1.0, 1.5]"),
    # TimeEvolutionTrajectory: 20 parallel time points → 3.
    (
        "np.linspace(0.01, math.pi, 20)",
        "np.linspace(0.01, math.pi, 3)",
    ),
    # Circuit depth.
    ("n_layers=2", "n_layers=1"),
]


class PatchingPythonCodeBlockParser(PythonCodeBlockParser):
    """Sybil code-block parser that rewrites snippet source before execution.

    Applies :data:`SNIPPET_PATCHES` to each region's ``parsed`` lexeme.  The
    rendered HTML is unaffected — only the source that Sybil compiles and
    executes is shrunk, so CI finishes quickly while docs stay instructive.
    """

    def __init__(self, patches, future_imports=()):
        super().__init__(future_imports=future_imports)
        self._patches = patches

    def __call__(self, document):
        for region in super().__call__(document):
            lex = region.parsed
            text = str(lex)
            for needle, replacement in self._patches:
                text = text.replace(needle, replacement)
            if text != str(lex):
                region.parsed = Lexeme(text, lex.offset, lex.line_offset)
            yield region


_QASM_STRING = (
    'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\n'
    "h q[0];\ncx q[0],q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];"
)


def _bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


class DocStubQoroService(AsyncJobBackend):
    """Stand-in for :class:`~divi.backends.QoroService` — no network, deterministic."""

    def __init__(
        self,
        auth_token=None,
        job_config=None,
        maestro_config=None,
        device_config=None,
        polling_interval=3.0,
        max_retries=5000,
        track_depth=False,
        use_saved_defaults=True,
    ):
        jc = job_config or JobConfig(shots=1000)
        if jc.simulator_cluster is None and jc.qpu_system is None:
            jc = jc.model_copy(
                update={"simulator_cluster": SimulatorCluster(name="qoro_maestro")}
            )
        super().__init__(
            shots=jc.shots,
            track_depth=track_depth,
            polling_interval=polling_interval,
            max_retries=max_retries,
        )
        self._job_config = jc
        self._maestro_config = maestro_config
        self._pending_circuits: dict[str, str] | None = None
        self._last_ham_ops: str | None = None

    @property
    def job_config(self) -> JobConfig:
        return self._job_config

    @job_config.setter
    def job_config(self, value: JobConfig) -> None:
        self._job_config = value

    @property
    def maestro_config(self) -> MaestroConfig | None:
        return self._maestro_config

    @maestro_config.setter
    def maestro_config(self, value: MaestroConfig | None) -> None:
        self._maestro_config = value

    @property
    def supports_expval(self) -> bool:
        return False

    def submit_circuits(
        self,
        payloads,
        ham_ops=None,
        circuit_ham_map=None,
        maestro_config=None,
        device_config=None,
        job_config=None,
        **kwargs,
    ) -> ExecutionResult:
        self._pending_circuits = flatten_bound_payloads(payloads)
        self._last_ham_ops = ham_ops
        return ExecutionResult(job_id="doc-sybil-qoro-job")

    def poll_job_status(self, execution_result, **kwargs):
        return JobStatus.COMPLETED

    def get_job_results(self, execution_result):
        circuits = self._pending_circuits or {}
        if self._last_ham_ops:
            rows = [
                {"label": k, "results": {"XYZ": 0.5, "XXZ": -0.3, "ZIZ": 1.0}}
                for k in circuits
            ]
        else:
            rows = [{"label": k, "results": {"0011": 2000}} for k in circuits]
        return execution_result.with_results(rows)

    def cancel_job(self, execution_result):
        class _R:
            status_code = 200

            def json(self):
                return {"status": "CANCELLED"}

        return _R()

    def get_maestro_config(self, execution_result):
        return MaestroConfig(max_bond_dimension=512)

    def get_device_config(self, execution_result):
        return None

    def fetch_vendor_blueprints(self):
        return {
            "ibm": {
                "label": "IBM",
                "credentials": {
                    "IBM_TOKEN": {
                        "kind": "text",
                        "required": True,
                        "secret": True,
                        "choices": [],
                        "default": None,
                    },
                },
                "device": {
                    "IBM_DEVICE": {
                        "kind": "text",
                        "required": True,
                        "secret": False,
                        "choices": [],
                        "default": None,
                    },
                    "TRANSPILE_OPTIMIZATION_LEVEL": {
                        "kind": "number",
                        "required": False,
                        "secret": False,
                        "choices": [],
                        "default": 2,
                    },
                    "TWIRLING_ENABLE_GATES": {
                        "kind": "toggle",
                        "required": False,
                        "secret": False,
                        "choices": ["true", "false"],
                        "default": None,
                    },
                },
            },
            "braket": {"label": "BRAKET", "credentials": {}, "device": {}},
        }


def setup(namespace):
    """Called once before each .rst document's code blocks are executed."""
    os.environ["MPLBACKEND"] = "Agg"

    _original_show = plt.show
    plt.show = lambda *_a, **_kw: None
    namespace["_original_plt_show"] = _original_show

    namespace["SuperpositionState"] = SuperpositionState
    namespace["MaestroSimulator"] = MaestroSimulator
    namespace["qasm_string"] = _QASM_STRING
    namespace["qasm_string_1"] = _QASM_STRING
    namespace["qasm_string_2"] = _QASM_STRING
    namespace["qiskit_circuit"] = _bell_circuit()
    namespace["qiskit_circuit_a"] = _bell_circuit()
    namespace["qiskit_circuit_b"] = _bell_circuit()
    namespace["circuits"] = {"c0": _QASM_STRING}
    namespace["molecule"] = qp.qchem.Molecule(
        symbols=["H", "H"],
        coordinates=np.array([[0.0, 0.0, -0.6614], [0.0, 0.0, 0.6614]]),
    )
    namespace["backend"] = MaestroSimulator()

    # Pre-built noise model for noisy-simulation snippets: uniform 1 % depolarizing
    # on a 2-qubit register.  Snippets that need a different topology should
    # construct their own, but most examples can share this fixture.
    _noise_model = maestro.NoiseModel()
    _noise_model.set_all_depolarizing(num_qubits=2, p=0.01)
    namespace["noise_model"] = _noise_model


def teardown(namespace):
    """Called once after each .rst document's code blocks finish."""
    if "_original_plt_show" in namespace:
        plt.show = namespace["_original_plt_show"]
    plt.close("all")

    for name in ("my_checkpoints", "qaoa_checkpoints"):
        p = Path(name)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    for p in Path(".").glob("checkpoint_*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)


@pytest.fixture(scope="session")
def _doc_snippet_qoro_stub(session_mocker):
    """Replace ``QoroService`` so RST snippets never hit the network."""
    session_mocker.patch("divi.backends.QoroService", DocStubQoroService)
    session_mocker.patch("divi.backends.runners._qoro.QoroService", DocStubQoroService)


pytest_collect_file = Sybil(
    parsers=[PatchingPythonCodeBlockParser(SNIPPET_PATCHES), SkipParser()],
    patterns=["*.rst"],
    setup=setup,
    teardown=teardown,
    fixtures=("_doc_snippet_qoro_stub",),
).pytest()
