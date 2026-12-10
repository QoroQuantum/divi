Testing
=======

This guide explains Divi's testing framework and how to run tests.

Running Tests
-------------

**Basic Test Execution**

To run all tests:

.. code-block:: bash

   uv run pytest -n auto

To run tests with coverage:

.. code-block:: bash

   uv run pytest -n auto --cov=divi

To run specific test files:

.. code-block:: bash

   uv run pytest tests/hamiltonians/

**Parallel Testing**

Divi supports parallel test execution using `pytest-xdist <https://pytest-xdist.readthedocs.io/>`_:

.. code-block:: bash

   uv run pytest -n auto    # Auto-detect CPU cores
   uv run pytest -n 4       # Use 4 workers
   uv run pytest -n 0       # Disable parallel execution

**Test Markers**

Divi uses custom pytest markers to categorise tests:

.. code-block:: bash

   uv run pytest -m "e2e"               # End-to-end tests only

Available markers (registered in ``pytest.ini``):

- ``requires_api_key``: tests that call the Qoro cloud API
- ``e2e``: slow end-to-end integration tests; they run by default, so do not
  deselect them

**API Testing**

Tests marked ``requires_api_key`` use the ``api_key`` fixture, which skips them
unless ``--run-api-tests`` is passed and a key is available. Select them
with ``--run-api-tests``; ``-m requires_api_key`` alone only selects tests that
then skip.

.. code-block:: bash

   # Key from the QORO_API_KEY environment variable or a .env file
   uv run pytest --run-api-tests

   # Run API tests with specific key
   uv run pytest --run-api-tests --api-key your-key-here

Test Structure
--------------

Tests under ``tests/`` mirror the ``divi/`` package layout. The only
non-obvious split is within ``tests/qprog/``:

- ``tests/qprog/problems/`` - problem definitions, grouped by problem family and by shared utility
- ``tests/qprog/algorithms/`` - algorithm-generic behaviour (QAOA pipeline, QDrift, VQE, PCE)
- ``tests/qprog/optimizers/`` - optimizer behaviour and shared optimizer contracts
- ``tests/qprog/ensembles/`` - workflow orchestrators; the ``lassqd/`` and ``qsci/``
  subdirectories hold the workflow tests for those solvers

Shared test infrastructure
~~~~~~~~~~~~~~~~~~~~~~~~~~

Besides ``test_*.py`` files, packages use three supporting module types.
Keep their roles separate — do not put fixtures in ``_helpers.py`` or
import from ``conftest.py`` in test code.

``conftest.py``
   Pytest **fixtures** and hooks (``@pytest.fixture``, ``pytest_addoption``).
   Discovered automatically; scoped by directory (``tests/conftest.py`` is
   global, ``tests/backends/conftest.py`` is backend-only, etc.).

``_helpers.py``
   **Explicit-import** utilities: factories, constants, assertion helpers,
   and shared test doubles (e.g. ``DummySpecStage``, ``ExpvalBackendSpy``).
   Import with ``from tests.<pkg>._helpers import …``.

``_contracts.py`` (or ``_<domain>_contracts.py`` when more specific)
   Shared **`verify_*`** behavioural checks used across multiple test
   modules in the same package (e.g. ``verify_basic_program_ensemble_behaviour``,
   the ``depth_contracts`` factory for ``CircuitRunner``). Use a descriptive
   module name when ``_contracts.py`` would be too vague.

Fixtures that only one test file needs may stay in that file. Promote them
to ``conftest.py`` when a second consumer appears in the same subtree.

Current locations:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Role
   * - ``tests/conftest.py``
     - Global simulators, API key, warning suppression
   * - ``tests/_helpers.py``
     - Suite-wide helpers, including ``FakeAsyncBackend`` and its polling scripts
   * - ``tests/backends/conftest.py``
     - Qoro service fixtures
   * - ``tests/backends/_helpers.py``
     - Qoro mock/result factories
   * - ``tests/backends/_circuit_runner_contracts.py``
     - ``CircuitRunner`` depth-tracking ``verify_*``
   * - ``tests/pipeline/_helpers.py``
     - Stage doubles, meta builders, backend spies
   * - ``tests/qprog/_program_contracts.py``
     - ``QuantumProgram`` / VQA / ensemble behavioural contracts
   * - ``tests/qprog/optimizers/_optimizer_contracts.py``, ``_checkpointing_contracts.py``
     - Optimizer behavioural and save/load contracts
   * - ``tests/qprog/optimizers/conftest.py``
     - ``optimizer`` / ``checkpointing_optimizer`` parametrized fixtures
   * - ``tests/qprog/problems/_helpers.py``
     - Shared QUBO/graph test data
   * - ``tests/hamiltonians/_helpers.py``
     - PennyLane parity assertions
   * - ``tests/qprog/algorithms/_helpers.py``
     - Circuit gate introspection helpers
   * - ``tests/ai/conftest.py``
     - Doc/indexer/LLM fixtures

**Key Fixtures Available:**

- ``dummy_simulator``: Mock simulator returning random counts (for unit tests)
- ``dummy_expval_backend``: Mock backend that supports expectation values (for PCE tests)
- ``dummy_pipeline_env``: ``PipelineEnv`` wrapping the expval backend (for pipeline tests)
- ``async_backend``: ``FakeAsyncBackend`` that records jobs, polls and cancels, and completes every job (for tests of job handling and cancellation; script polling with ``FakeAsyncBackend(poll=...)`` from ``tests/_helpers.py``)
- ``default_test_simulator``: ``MaestroSimulator`` with 5000 shots (for integration tests)
- ``make_maestro_simulator(**overrides)``: real ``MaestroSimulator`` on the test defaults, for tests that need their own shots, seed or noise
- ``api_key``: Fixture providing API key for cloud tests (module-scoped); skips without ``--run-api-tests``
- ``qoro_service`` / ``qoro_service_factory`` / ``submit_circuits_mock`` (``tests/backends/conftest.py``): ``QoroService`` on a real key, a factory for mocked instances, and a mocked-request submission setup
- ``pyscf_h2``: H2 as a PySCF molecule; skips when the ``chem`` extra is not installed

Never construct a simulator or ``QoroService`` directly in a test; take one of
the fixtures above. The backend test files that exercise the constructors
themselves are the exception.

Problem Test Structure
~~~~~~~~~~~~~~~~~~~~~~

Test files for problem definitions under ``tests/qprog/problems/`` follow a
layered structure, from isolated units to full integration:

1. **Utility functions** — standalone helpers (QUBO construction, validation, decoding, repair)
2. **Problem class** — construction, properties, input validation, error handling
3. **QAOAProblem protocol hooks** — ``decompose``, ``extend_solution``, ``evaluate_global_solution``,
   ``initial_solution_size``, ``postprocess_candidates``
4. **QAOA integration** — Problem + QAOA together (initialisation, e2e runs, checkpointing)
5. **PartitioningProgramEnsemble integration** — Problem + ensemble (program creation, aggregation, e2e)

Example layout for a new problem:

.. skip: next

.. code-block:: python

   # tests/qprog/problems/test_my_problem.py

   # --- 1. Utility functions ---
   class TestBuildMyQubo:
       def test_returns_square_matrix(self): ...
       def test_rejects_invalid_input(self): ...

   # --- 2. Problem class ---
   class TestMyProblem:
       def test_cost_hamiltonian(self): ...
       def test_is_feasible(self): ...
       def test_compute_energy(self): ...
       def test_decode_fn(self): ...

   # --- 3. QAOAProblem protocol hooks ---
   class TestDecomposeMyProblem:
       def test_decompose_returns_subproblems(self): ...
       def test_extend_solution(self): ...

   # --- 4. QAOA integration ---
   class TestMyProblemQAOA:
       def test_runs_via_qaoa(self, default_test_simulator): ...

       @pytest.mark.e2e
       def test_e2e_solution(self, default_test_simulator): ...

   # --- 5. Ensemble integration ---
   class TestMyProblemEnsemble:
       def test_create_programs(self, dummy_simulator): ...

       @pytest.mark.e2e
       def test_partitioning_e2e(self, default_test_simulator): ...

Generic ``PartitioningProgramEnsemble`` behaviour (error handling, hook delegation) is tested
once in ``tests/qprog/ensembles/test_partitioning_ensemble.py`` using mocked problems — do
not duplicate those tests in problem-specific files.

Writing Tests
-------------

**Test Guidelines:**

1. **Follow naming convention**: ``test_*.py`` files, ``test_*`` functions
2. **Mark slow tests**: Use ``@pytest.mark.e2e`` for integration tests
3. **Keep infrastructure roles separate**: fixtures in ``conftest.py``,
   explicit helpers in ``_helpers.py``, shared ``verify_*`` in ``_contracts.py``

**Example Test with Fixtures:**

The ``dummy_simulator`` fixture is defined in ``tests/conftest.py`` and provides
a fake backend (no real circuit execution). A test that needs an optional
package skips itself when the package is missing, either through a fixture such
as ``pyscf_h2`` or with ``pytest.importorskip``:

.. code-block:: python

   import pytest
   from divi.qprog.algorithms import VQE
   from divi.qprog.algorithms import HartreeFockAnsatz
   from divi.qprog.problems import MolecularProblem

   def test_vqe_initialization(dummy_simulator):
       """Test that VQE initializes correctly with mock backend."""
       gto = pytest.importorskip("pyscf.gto")
       mol = gto.M(
           atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr"
       )
       vqe = VQE(
           MolecularProblem.from_molecule(mol),
           ansatz=HartreeFockAnsatz(),
           backend=dummy_simulator,
       )
       assert vqe.n_params_per_layer is not None
       assert vqe.n_layers is not None

   @pytest.mark.requires_api_key
   def test_cloud_backend_integration(qoro_service):
       """Test integration with cloud backend."""
       # This test only runs with --run-api-tests
       pass

**Mocking with pytest-mock**

Divi uses `pytest-mock <https://pytest-mock.readthedocs.io/>`_ for mocking in tests. The ``mocker`` fixture provides access to Python's ``unittest.mock``. For ``QoroService``, the ``submit_circuits_mock`` fixture returns a service whose requests are mocked, together with the mock:

.. code-block:: python

   from divi.backends import ExecutionResult

   def test_qoro_service_submission(submit_circuits_mock):
       """Test QoroService circuit submission with mocked API."""
       service, mock_make_request = submit_circuits_mock

       result = service.submit_circuits({"test": "mock_qasm"})

       assert isinstance(result, ExecutionResult)
       assert result.job_id == "mock_job_id"
       assert mock_make_request.call_count == 2

**Test Configuration**

Key pytest settings in ``pytest.ini``:

- Custom markers for test categorisation (``requires_api_key``, ``e2e``)
- Deprecation and syntax warning filters for cleaner output

**Coverage Reporting**

Generate detailed coverage reports:

.. code-block:: bash

   uv run pytest --cov=divi --cov-report=html --cov-report=term-missing

This generates:

- Terminal output with missing line numbers
- HTML report in ``htmlcov/index.html``
- Detailed coverage analysis by file
