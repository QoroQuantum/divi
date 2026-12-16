# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import logging
import os
import random
import re
import signal
import warnings
from pathlib import Path

# Pin BLAS and numba to one thread per process. Must be set before numpy loads, since BLAS
# reads its thread count at library load. Under ``-n auto`` each xdist worker
# would otherwise spawn one BLAS thread per core, oversubscribing the machine by
# the square of the core count and making the parallel suite slower than serial.
for _threads_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_threads_var, "1")

# PySCF reads its configuration once, on first import.
os.environ["PYSCF_CONFIG_FILE"] = str(Path(__file__).with_name("pyscf_conf.py"))

import matplotlib
import platformdirs

# Configure matplotlib to use Agg backend for testing
matplotlib.use("Agg")

# Suppress stevedore extension loading errors (Qiskit v2 compatibility issue)
# These occur when IBM backend plugins fail to load due to ProviderV1 removal.
# Must be set early, before any qiskit-ibm-runtime imports, to be effective in all test processes.
_stevedore_logger = logging.getLogger("stevedore.extension")
_stevedore_logger.setLevel(logging.CRITICAL)

import numpy as np
import pytest
from dotenv import load_dotenv

from divi.backends import (
    CircuitRunner,
    ExecutionResult,
    MaestroSimulator,
)
from divi.circuits._payloads import flatten_bound_payloads
from divi.circuits.quepp import SymbolicAngleWarning
from divi.pipeline import DiviPerformanceWarning, PipelineEnv
from divi.qprog.optimizers import MonteCarloOptimizer
from divi.reporting._session import ProgressSession
from tests._helpers import FakeAsyncBackend, RecordingProgressSession, build_route


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Suppress only Python's repeated JAX warning during worker forks."""
    config.addinivalue_line(
        "filterwarnings",
        r"ignore:os\.fork\(\) was called\. os\.fork\(\) is incompatible with "
        r"multithreaded code, and JAX is multithreaded, so this will likely "
        r"lead to a deadlock\.:RuntimeWarning",
    )


def pytest_ignore_collect(collection_path: Path, config):
    """Ignore an optional suite whose package is not installed; otherwise leave
    the decision, ``--ignore`` included, to pytest."""
    optional_suites = (
        ("ai", "bm25s"),
        ("qprog/ensembles/lassqd", "pyscf"),
    )
    for suite, package in optional_suites:
        path = Path(__file__).parent / suite
        if collection_path == path or path in collection_path.parents:
            return True if importlib.util.find_spec(package) is None else None
    return None


@pytest.fixture(autouse=True)
def defaults_file(monkeypatch, tmp_path):
    """Where the saved Qoro defaults live in this test: an empty temporary folder,
    never a developer's own."""
    folder = tmp_path / "divi"
    monkeypatch.setattr(
        platformdirs,
        "user_config_path",
        lambda appname=None, *_, **__: tmp_path / (appname or ""),
    )
    return folder / "qoro.json"


@pytest.fixture
def suppress_quepp_warnings():
    """Suppress QuEPP shallow-circuit and signal-destroyed warnings.

    Use on tests that exercise QuEPP with intentionally small circuits
    where the warnings are expected but not under test.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"QuEPP:.*shallow circuits")
        warnings.filterwarnings("ignore", message=r"QuEPP:.*signal destroyed")
        warnings.filterwarnings("ignore", message=r"QuEPP Monte Carlo:.*non-diagonal")
        warnings.filterwarnings("ignore", message=r"QuEPP:.*zero diagonal Pauli paths")
        # The η diagnostics: undefined, sign-inverted, or small enough to
        # amplify the noisy residual. Small test circuits hit all three.
        warnings.filterwarnings(
            "ignore", message=r"(?s)QuEPP:.*no Pauli path with a non-negligible"
        )
        warnings.filterwarnings("ignore", message=r"(?s)QuEPP:.*negative η")
        warnings.filterwarnings(
            "ignore", message=r"(?s)QuEPP:.*amplify the noisy residual"
        )
        warnings.filterwarnings("ignore", message=r"QuEPP Monte Carlo:.*expects only")
        # By category: a symbolic circuit is the norm in these tests, and the
        # options QuEPP disables need concrete angles.
        warnings.simplefilter("ignore", SymbolicAngleWarning)
        yield


@pytest.fixture
def suppress_pipeline_perf_warnings():
    """Suppress :class:`~divi.pipeline.DiviPerformanceWarning` during a test.

    Use when constructing a pipeline that intentionally exercises a
    legal-but-slow configuration (e.g. exhaustive QuEPP sampling or
    ParameterBindingStage placed before QEMStage).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiviPerformanceWarning)
        yield


class DummySimulator(CircuitRunner):
    def __init__(self, shots, seed=42):
        super().__init__(shots=shots)
        self._rng = random.Random(seed)

    @property
    def supports_expval(self):
        return False

    def submit_circuits(self, payloads, **kwargs):
        res = []
        for label, qasm in flatten_bound_payloads(payloads).items():
            match = re.search(r"qreg q\[(\d+)\]", qasm)
            if not match:
                raise RuntimeError("QASM missing qreg for some reason")
            n_qubits = int(match.group(1))

            res.append(
                {
                    "label": label,
                    "results": {
                        "0" * n_qubits: 50 * self._rng.randint(1, 5),
                        "1" * n_qubits: 50 * self._rng.randint(1, 5),
                    },
                }
            )

        return ExecutionResult(results=res)


class DummyExpvalBackend(CircuitRunner):
    """Backend that supports expectation values (for PCE expval-mode tests)."""

    @property
    def supports_expval(self):
        return True

    def submit_circuits(self, payloads, **kwargs):
        return ExecutionResult(results=[])


@pytest.fixture
def make_dummy_simulator():
    def _make(shots, seed=42):
        return DummySimulator(shots=shots, seed=seed)

    return _make


@pytest.fixture
def dummy_simulator(make_dummy_simulator):
    return make_dummy_simulator(1)


@pytest.fixture
def dummy_expval_backend():
    return DummyExpvalBackend(shots=100)


@pytest.fixture
def async_backend():
    """A ``FakeAsyncBackend`` that completes every job. Tests that script polling
    construct their own from ``tests._helpers``."""
    return FakeAsyncBackend()


@pytest.fixture
def sigint_handler():
    """The SIGINT handler installed at test start, restored on teardown."""
    original = signal.getsignal(signal.SIGINT)
    yield original
    signal.signal(signal.SIGINT, original)


@pytest.fixture
def recording_direct_sessions(monkeypatch):
    """Route direct ownership through real sessions exposed to the test."""
    sessions: list[RecordingProgressSession] = []

    def make_direct(state, **kwargs):
        del kwargs
        session = RecordingProgressSession(state)
        sessions.append(session)
        return session

    monkeypatch.setattr(ProgressSession, "direct", staticmethod(make_direct))
    return sessions


@pytest.fixture
def dummy_pipeline_env(dummy_expval_backend):
    """PipelineEnv with dummy expval backend (for pipeline tests)."""
    return PipelineEnv(backend=dummy_expval_backend)


@pytest.fixture
def make_sampling_env(make_dummy_simulator):
    """PipelineEnv on a DummySimulator of ``shots``, seeded when ``seed`` is given."""

    def _make(shots, seed=None, **env_kw):
        return PipelineEnv(
            backend=make_dummy_simulator(shots),
            rng=np.random.default_rng(seed),
            **env_kw,
        )

    return _make


@pytest.fixture
def dummy_sampling_pipeline_env(make_sampling_env):
    """PipelineEnv on a sampling backend, for tests that need measurement groups.

    An expval-capable backend takes the analytic ``_backend_expval`` path under
    every grouping, which submits one circuit and allocates no per-group shots —
    so a test inspecting groups or shot allocation has to ask for a backend that
    samples.
    """
    return make_sampling_env(300)


@pytest.fixture
def make_maestro_simulator():
    """Build a ``MaestroSimulator`` on the test defaults, with per-test overrides."""

    def _make(**kwargs):
        return MaestroSimulator(**{"shots": 5000, **kwargs})

    return _make


@pytest.fixture
def default_test_simulator(make_maestro_simulator):
    return make_maestro_simulator()


@pytest.fixture(params=["adjoint", "shift"])
def route_backend(request, mocker, make_maestro_simulator):
    """A :class:`~tests._helpers.DerivativeRoute` for each way a program
    differentiates, with ``submit_vjp`` and ``submit_circuits`` spied."""
    return build_route(mocker, make_maestro_simulator, request.param)


@pytest.fixture
def sampling_test_simulator(make_maestro_simulator):
    """A real backend that samples rather than evaluating observables analytically.

    Needed by tests about observable grouping or per-group shot allocation: on an
    expval-capable backend the measurement stage promotes to the analytic path,
    which submits one circuit and allocates no per-group shots.
    """
    return make_maestro_simulator(shots=1200, force_sampling=True)


@pytest.fixture
def default_optimizer():
    """A fresh ``MonteCarloOptimizer`` for tests that don't care which optimizer
    they use (``VariationalQuantumAlgorithm`` now requires one explicitly)."""
    return MonteCarloOptimizer()


@pytest.fixture(scope="session")
def qp():
    """PennyLane, skipped when the ``pennylane`` extra is not installed.

    Tests take it rather than importing PennyLane at module level, so
    collecting a module does not load PennyLane; a wholly PennyLane module
    applies it with ``pytest.mark.usefixtures("qp")``.
    """
    return pytest.importorskip("pennylane")


@pytest.fixture
def pennylane_h2(qp):
    """H2 in STO-3G at 1.3228 Bohr, as a PennyLane molecule."""
    coordinates = np.array([[0.0, 0.0, -0.6614], [0.0, 0.0, 0.6614]])
    return qp.qchem.Molecule(["H", "H"], coordinates)


@pytest.fixture
def pyscf_h2():
    """H2 in STO-3G at 0.74 Angstrom, as a PySCF molecule (``chem`` extra)."""
    gto = pytest.importorskip("pyscf.gto")
    return gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)


def is_assertion_error(err, *_) -> bool:
    return isinstance(err, AssertionError)


def pytest_addoption(parser):
    parser.addoption(
        "--api-key",
        action="store",
        default=None,
        help="API key for authentication (can also be set via QORO_API_KEY environment variable)",
    )
    parser.addoption(
        "--run-api-tests",
        action="store_true",
        default=False,
        help="Run tests that require an API key.",
    )


@pytest.fixture(scope="module")
def api_key(request):
    if not request.config.getoption("--run-api-tests"):
        pytest.skip("Skipping API tests. Use --run-api-tests to run them.")

    # Load .env file if it exists
    load_dotenv()

    # Check command line option first, then environment variable
    key = request.config.getoption("--api-key")
    if not key:
        key = os.getenv("QORO_API_KEY")

    # Skip if no key is found
    if not key:
        pytest.skip(
            "Skipping API tests: API key not provided. Set QORO_API_KEY or use --api-key option."
        )

    # Setup code
    print(f"\nSetup: Initializing resources with API key: {key[:8]}...")

    yield key

    # Teardown code
    print(f"\nTeardown: Cleaning up resources initialized with API key: {key[:8]}...")


@pytest.fixture(scope="module")
def locked_account_key(request):
    if not request.config.getoption("--run-api-tests"):
        pytest.skip("Skipping API tests. Use --run-api-tests to run them.")

    load_dotenv()

    key = os.getenv("LOCKED_ACCOUNT_KEY")

    if not key:
        pytest.skip(
            "Skipping locked account test: LOCKED_ACCOUNT_KEY not found in .env or environment."
        )

    yield key
