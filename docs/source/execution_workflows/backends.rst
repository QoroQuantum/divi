Backends
========

Divi's execution layer is built around :class:`~divi.backends.CircuitRunner`:
every backend exposes the same submission API, so programs can change execution
targets without changing algorithm logic.

The next section is for callers using ``submit_circuits`` without a
:class:`~divi.qprog.QuantumProgram`.

Backend Architecture
--------------------

All backends in Divi implement the :class:`~divi.backends.CircuitRunner` interface, providing a consistent API regardless of the underlying execution environment.

Remote-job backends such as :class:`~divi.backends.QoroService` implement
:class:`~divi.backends.AsyncJobBackend`, a subclass of
:class:`~divi.backends.CircuitRunner`. Its ``submit_circuits`` returns a job
handle, which you pass to
:meth:`~divi.backends.AsyncJobBackend.poll_job_status`,
:meth:`~divi.backends.AsyncJobBackend.get_job_results` and
:meth:`~divi.backends.AsyncJobBackend.cancel_job`.

Direct Submission and ``ExecutionResult``
-----------------------------------------

All backend :meth:`~divi.backends.CircuitRunner.submit_circuits` methods return an :class:`~divi.backends.ExecutionResult` object, which provides a unified interface for handling both synchronous and asynchronous execution. :meth:`ExecutionResult.is_async() <divi.backends.ExecutionResult.is_async>` tells a job handle from finished results.

**Accepted Input:**
   Pass circuits as a label → circuit mapping or a bare sequence. Each circuit
   is an OpenQASM string or a Qiskit ``QuantumCircuit``:

   .. code-block:: python

      backend.submit_circuits([qiskit_circuit_a, qiskit_circuit_b])
      backend.submit_circuits({"ansatz": qiskit_circuit, "reference": qasm_string})

**Result Format:**
   The ``results`` attribute lists one dictionary per circuit, holding its
   ``label`` and its ``results`` (bitstring counts, or expectation values):

   .. code-block:: python

      [
          {"label": "circuit_0", "results": {"00": 500, "11": 500}},
          {"label": "circuit_1", "results": {"01": 1000}}
      ]

   Counts keys put classical bit ``c[0]`` leftmost, the opposite of Qiskit's
   labels: measuring ``q[0]`` after an ``x`` on qubit 0 of a three-qubit circuit
   gives ``"100"``. See :ref:`qubit-ordering`.

**For Synchronous Backends** (like :class:`~divi.backends.MaestroSimulator`, :class:`~divi.backends.QRMIBackend` and :class:`~divi.backends.QiskitSimulator`):
   Results are available immediately after submission:

   .. code-block:: python

      from divi.backends import MaestroSimulator

      backend = MaestroSimulator()
      result = backend.submit_circuits({"circuit_0": qasm_string})

      # Access results directly
      for circuit_result in result.results:
          label = circuit_result["label"]
          counts = circuit_result["results"]
          print(f"{label}: {counts}")

**For Asynchronous Backends** (like :class:`~divi.backends.QoroService`):
   For cloud-based backends, you need to wait for the job to complete and then fetch the results:

   .. code-block:: python

      from divi.backends import QoroService

      service = QoroService()
      result = service.submit_circuits({"circuit_0": qasm_string})

      # Wait for the job to complete
      service.poll_job_status(result, loop_until_complete=True)

      # Fetch the results
      completed_result = service.get_job_results(result)

      # Access the results
      for circuit_result in completed_result.results:
          label = circuit_result["label"]
          counts = circuit_result["results"]
          print(f"{label}: {counts}")

**Note:** When using high-level algorithms such as :class:`~divi.qprog.algorithms.VQE` or :class:`~divi.qprog.algorithms.QAOA`, you do not handle :class:`~divi.backends.ExecutionResult` yourself; the :doc:`circuit pipeline <pipelines>` submits circuits and collects results. The examples above are for direct :meth:`~divi.backends.CircuitRunner.submit_circuits` use.

Available Backends
------------------

Divi ships four :class:`~divi.backends.CircuitRunner` implementations:

* :class:`~divi.backends.MaestroSimulator` — A local simulator.  Supports noise via ``maestro.NoiseModel`` (see :ref:`noisy-simulation-maestro`).
* :class:`~divi.backends.QiskitSimulator` — A convenience wrapper around Qiskit's ``AerSimulator`` with thread-count control.  Supports device-calibrated noise from a Qiskit fake backend or an arbitrary ``qiskit_aer.noise.NoiseModel``.
* :class:`~divi.backends.QRMIBackend` — The quantum resources QRMI manages, for instance on an HPC cluster: the same Maestro simulator run by a Maestro server, or an IBM quantum computer (see :ref:`qrmi-backend`).
* :class:`~divi.backends.QoroService` — A cloud-based quantum computing service for accessing simulators and real quantum hardware.

MaestroSimulator
-----------------

:class:`~divi.backends.MaestroSimulator` is powered by Qoro's C++ quantum simulator (``qoro-maestro``).

.. _configuring-maestrosimulator:

Configuring MaestroSimulator
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~divi.backends.MaestroConfig` takes ``maestro.SimulatorConfig``'s own
options, documented in the
`maestro Python bindings <https://qoroquantum.github.io/maestro/api/configuration.html#all-simulatorconfig-options>`_.
A bare ``MaestroSimulator()`` runs a statevector simulation.

.. code-block:: python

   import maestro
   from divi.backends import MaestroSimulator, MaestroConfig

   # Maestro's defaults
   backend = MaestroSimulator()

   # MPS for a wide circuit
   backend = MaestroSimulator(
       shots=5000,
       maestro_config=MaestroConfig(
           simulation_type="MatrixProductState",
           max_bond_dimension=64,
       ),
   )

   # From an existing maestro.SimulatorConfig
   simulator_config = maestro.SimulatorConfig(
       simulation_type=maestro.SimulationType.MatrixProductState,
       max_bond_dimension=64,
   )
   backend = MaestroSimulator(
       maestro_config=MaestroConfig.from_simulator_config(simulator_config)
   )


.. _noisy-simulation-maestro:

Noisy simulation
^^^^^^^^^^^^^^^^

Pass a ``maestro.NoiseModel`` via
:attr:`~divi.backends.MaestroConfig.noise_model`; see the
`maestro noise guide <https://qoroquantum.github.io/maestro/user-guide/noise-and-qec.html>`_
for the channels it offers. Readout errors only show in sampled counts, so divi
warns when a model with them is used for expectation values; force sampling to
include them (see :ref:`analytic-vs-sampling`).

.. code-block:: python

   import maestro

   noise_model = maestro.NoiseModel()
   noise_model.set_all_depolarizing(num_qubits=2, p=0.01)
   noise_model.set_readout_error(qubit=0, p_meas1_prep0=0.02, p_meas0_prep1=0.05)

Shots that share a noise realisation are correlated, so a shot-noise variance
from their counts (``return_variance=True``) is optimistic; see
:attr:`~divi.backends.MaestroConfig.noise_realizations` and
:attr:`~divi.backends.MaestroConfig.noise_seed`.

.. code-block:: python

   from divi.backends import MaestroConfig, MaestroSimulator

   backend = MaestroSimulator(
       shots=5000,
       maestro_config=MaestroConfig(
           noise_model=noise_model,
           noise_realizations=20,
           noise_seed=42,
       ),
   )

For reproducibility under noisy execution see :ref:`Operational notes <operational-notes-shot-reproducibility>` below.


QiskitSimulator
------------------

:class:`~divi.backends.QiskitSimulator` wraps Qiskit's ``AerSimulator``, with
noise from a Qiskit fake backend or a ``qiskit_aer.noise.NoiseModel``.

.. note::

   Requires the ``aer`` extra: ``pip install "qoro-divi[aer]"``. The default
   local simulator, :class:`~divi.backends.MaestroSimulator`, is part of the
   core install — see :ref:`optional-extras`.

.. code-block:: python

   from divi.backends import QiskitSimulator

   # Seeded noisy simulation
   backend = QiskitSimulator(
       shots=10000,
       n_processes=8,
       qiskit_backend="auto", # Auto-select a Qiskit fake backend by qubit count
       simulation_seed=42     # Fixes the simulator seed
   )

   # Noisy simulation to mimic real hardware
   from qiskit_ibm_runtime.fake_provider import FakeManilaV2
   backend = QiskitSimulator(
       shots=5000,
       qiskit_backend=FakeManilaV2(),  # Use a fake backend's device-calibrated noise model
       n_processes=2
   )

**Controlling transpilation**

Protocols that compare circuits, such as :class:`~divi.circuits.quepp.QuEPP`,
need ``optimization_level=0`` under a noise model:

.. code-block:: python

   from qiskit_aer.noise import NoiseModel, depolarizing_error

   noise_model = NoiseModel()
   noise_model.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])

   backend = QiskitSimulator(
       shots=5000,
       noise_model=noise_model,
       optimization_level=0,  # skip the transpiler's optimisation passes
   )

.. _qrmi-backend:

QRMIBackend
-----------

:class:`~divi.backends.QRMIBackend` runs your program on a quantum resource
that `QRMI <https://github.com/qiskit-community/qrmi>`_, the interface HPC
schedulers use to allocate quantum resources, hands to your job: a
`Maestro local server <https://github.com/QoroQuantum/maestro-local-server>`_
or an IBM quantum computer (see :ref:`qrmi-ibm`).

On a Maestro server, divi runs on the server's node and reaches it over a Unix
socket. It is the same simulator, :class:`~divi.backends.MaestroConfig` and
results as :class:`~divi.backends.MaestroSimulator`, so only the backend line
changes. It adds no throughput, since the server runs one circuit at a time;
use it when your scheduler provides the server, and
:class:`~divi.backends.MaestroSimulator` otherwise.

Install
^^^^^^^

:class:`~divi.backends.QRMIBackend` needs QRMI 0.27 or later, which adds the
``maestro-local`` resource type. The ``qrmi`` extra installs it, with what IBM
resources need, on Linux:

.. code-block:: console

   $ pip install "qoro-divi[qrmi]"

First run
^^^^^^^^^

Build a ``MaestroLocal`` resource, passing the socket path your server listens
on (default ``/run/maestro.sock``) as its ``QRMI_MAESTRO_SOCKET`` setting, and
give it to the backend. ``problem`` is a
:class:`~divi.qprog.problems.MolecularProblem` built as in :doc:`../quickstart`.

.. skip: next

.. code-block:: python

   from qrmi import QuantumResource, ResourceType

   from divi.backends import MaestroConfig, QRMIBackend
   from divi.qprog.algorithms import VQE, HartreeFockAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

   resource = QuantumResource.from_config(
       "MAESTRO_LOCAL",
       ResourceType.MaestroLocal,
       {"QRMI_MAESTRO_SOCKET": "/run/maestro.sock"},
   )

   with QRMIBackend(resource, maestro_config=MaestroConfig(seed=7)) as backend:
       vqe = VQE(
           problem,
           ansatz=HartreeFockAnsatz(),
           n_layers=2,
           optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
           max_iterations=10,
           backend=backend,
       )
       vqe.run()
       print(f"Ground state energy: {vqe.best_loss:.6f} Ha")

Releasing the resource
^^^^^^^^^^^^^^^^^^^^^^

The backend holds a session on the resource from its first circuit until it is
closed, and other jobs may be waiting for it. Release it as soon as you are
done, either with a ``with`` block, as above, which closes the backend on
leaving even if the program fails, or by calling
:meth:`~divi.backends.QRMIBackend.close` yourself:

.. skip: next

.. code-block:: python

   backend = QRMIBackend(resource)
   try:
       vqe = VQE(..., backend=backend)
       vqe.run()
   finally:
       backend.close()

A closed backend can still run circuits; it opens a new session, which needs
closing in turn.

Inside a scheduled job
^^^^^^^^^^^^^^^^^^^^^^

When a scheduler launches your job, it has already acquired a server session.
Build the resource with ``QuantumResource(name, ResourceType.MaestroLocal)``
instead; it picks up that session, and the backend leaves it for the scheduler
to release. A session lost to inactivity is re-acquired automatically.

Differences from MaestroSimulator
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Configuration, results, gradients and noise work as on
:class:`~divi.backends.MaestroSimulator`, except that the server rejects a noise
model whose result depends on the order of T1 and thermal-relaxation calls.

.. _qrmi-ibm:

IBM resources
^^^^^^^^^^^^^

An on-premises IBM Quantum System, the Qiskit Runtime service or the IBM
Quantum compute service runs your program on hardware. The ``qrmi`` extra
covers these too.

The resource reads its endpoint and credentials from settings prefixed with its
name, such as ``ibm_torino_QRMI_IBM_QS_ENDPOINT``; see QRMI's documentation.

.. skip: next

.. code-block:: python

   from qrmi import QuantumResource, ResourceType

   from divi.backends import QRMIBackend

   resource = QuantumResource("ibm_torino", ResourceType.IBMQuantumSystem)

   with QRMIBackend(resource, shots=4000) as backend:
       vqe = VQE(..., backend=backend)
       vqe.run()

As on a Maestro server, close the backend when you are done, with ``with`` or
:meth:`~divi.backends.QRMIBackend.close`.

A :class:`~divi.backends.DeviceConfig` tunes compilation and error
suppression, with the IBM keys :class:`~divi.backends.QoroService` uses:

.. skip: next

.. code-block:: python

   from divi.backends import DeviceConfig

   config = DeviceConfig(
       transpile_optimization_level=3,
       dynamical_decoupling_enable=True,
       twirling_enable_gates=True,
   )
   with QRMIBackend(resource, device_config=config) as backend:
       ...

See :attr:`~divi.backends.QRMIBackend.device_config` for the keys it takes.

On IBM, observables are sampled, and jobs are deleted from the service once
read.

QoroService
------------

:class:`~divi.backends.QoroService` talks to the Qoro cloud API, giving programs access to simulators, tensor-network backends, and real QPUs. It supports two execution modes: **sampling mode** (measurement counts) and **expectation mode** (Pauli expectation values, simulation-only).

**Batching**

QPU-side circuit packing (:attr:`~divi.backends.JobConfig.use_circuit_packing`,
off by default) packs circuits together onto the target QPU. It does not change
how many cloud jobs are submitted; it can reduce the number of QPU jobs
scheduled. It composes with ensemble-level merging, which merges submissions
from multiple programs into one ``submit_circuits`` call: merging yields one
large call per flush, and packing then decides how those circuits are grouped
onto QPU jobs. See :ref:`circuit-batching` for ensemble merging.

Submitting and Monitoring Jobs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from divi.backends import QoroService

   service = QoroService()

   # Sampling mode — submit circuits, poll, fetch results
   result = service.submit_circuits({"c0": qasm_string_1, "c1": qasm_string_2})
   service.poll_job_status(result, loop_until_complete=True)
   completed = service.get_job_results(result)
   # [{'label': 'c0', 'results': {'0011': 2000}}, ...]

   # Expectation mode — pass ham_ops (semicolon-separated Pauli terms)
   result = service.submit_circuits({"c0": qasm_string}, ham_ops="XYZ;XXZ;ZIZ")
   service.poll_job_status(result, loop_until_complete=True)
   completed = service.get_job_results(result)
   # [{'label': 'c0', 'results': {'XYZ': 0.5, 'XXZ': -0.3, 'ZIZ': 1.0}}]

   # Cancel a job
   service.cancel_job(result)

.. note::

   **Bitstring Ordering**: result bitstrings put classical bit ``c[0]`` leftmost, and ``ham_ops`` operators put qubit 0 leftmost, so ``"ZIZI"`` applies Z to qubits 0 and 2. See :ref:`qubit-ordering`.

Configuring Jobs with JobConfig
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A :class:`~divi.backends.JobConfig` holds a job's settings. Set a default when you initialise the service, and pass ``job_config`` to ``submit_circuits`` for one job. Use :meth:`~divi.backends.JobConfig.override` to derive a changed copy.

.. code-block:: python

   from divi.backends import QoroService, JobConfig

   service = QoroService(
       job_config=JobConfig(
           shots=500,
           simulator_cluster="qoro_maestro",
           use_circuit_packing=True,
           tag="default_run",
       )
   )

   # One job with 2000 shots and its own tag, otherwise as the default
   high_shots = service.job_config.override(shots=2000, tag="high_shot_run")
   execution_result = service.submit_circuits(circuits, job_config=high_shots)

You can also update the service's default configuration after construction:

.. code-block:: python

   from divi.backends import JobConfig, MaestroConfig

   # Update the service's default job configuration
   service.job_config = JobConfig(shots=2000, simulator_cluster="qoro_maestro")

   # Update the service's default Maestro settings
   service.maestro_config = MaestroConfig(max_bond_dimension=512)


Maestro Configuration
^^^^^^^^^^^^^^^^^^^^^

Cloud Maestro runs take the same :class:`~divi.backends.MaestroConfig` as a
local :class:`~divi.backends.MaestroSimulator`, noise model included. Set a
default on the service, or pass ``maestro_config`` to ``submit_circuits`` for
one job.

.. code-block:: python

   from divi.backends import MaestroConfig, QoroService

   service = QoroService(
       maestro_config=MaestroConfig(
           simulator_type="QCSim",
           simulation_type="MatrixProductState",
           max_bond_dimension=256,
       )
   )

   # All submissions use the default
   result = service.submit_circuits(circuits)

   # One job with a larger bond dimension, otherwise as the default
   wider = service.maestro_config.override(max_bond_dimension=512)
   result = service.submit_circuits(circuits, maestro_config=wider)

   print(service.get_maestro_config(result).max_bond_dimension)  # 512

A job takes a :class:`~divi.backends.MaestroConfig` on a simulator target and a
:class:`~divi.backends.DeviceConfig` on a QPU target; see
:ref:`device-settings-per-job` below.

Inspecting Vendor Configuration Blueprints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each QPU vendor that Qoro can route to accepts its own configuration keys, such
as a transpilation level or an error mitigation toggle.
:meth:`~divi.backends.QoroService.fetch_vendor_blueprints` lists them per vendor,
with each key's kind, choices and default. It describes *shape only*: no stored
values and never a credential.

.. code-block:: python

   from divi.backends import QoroService

   service = QoroService()
   blueprints = service.fetch_vendor_blueprints()

   # Read one option directly
   print(blueprints["ibm"]["device"]["TRANSPILE_OPTIMIZATION_LEVEL"]["default"])  # for example 2
   print(blueprints["ibm"]["device"]["TWIRLING_ENABLE_GATES"]["choices"])         # for example ['true', 'false']

   # Or list everything one vendor exposes
   for key, spec in blueprints["ibm"]["device"].items():
       requirement = "required" if spec["required"] else f"default={spec['default']!r}"
       print(f"{key}: {spec['kind']}, {requirement}")

.. _device-settings-per-job:

Hardware Options for One Job
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~divi.backends.DeviceConfig` carries a job's execution options for QPU
hardware: the vendors' own device keys, as listed under ``device`` in the
blueprints above. Pass it to ``submit_circuits`` for a job on a QPU target:

.. code-block:: python

   from divi.backends import DeviceConfig, JobConfig

   result = service.submit_circuits(
       circuits,
       device_config=DeviceConfig(transpile_optimization_level=3, use_mitigation=True),
       job_config=JobConfig(qpu_system="my_qpu"),
   )

A QPU system can include hardware from more than one vendor; each QPU reads
only its own vendor's keys. ``QoroService(device_config=...)`` sets a default for
every QPU job.

Saving Your Defaults
^^^^^^^^^^^^^^^^^^^^

To set your target and its options once instead of in every script, run
``divi-config-helper``; see :ref:`saved-qoro-defaults`.

.. _Backend Selection Guide:
.. _analytic-vs-sampling:

Analytic vs Sampling Execution
------------------------------

A backend's ``supports_expval`` property says which path it takes. When it is
``True``, expectation values are computed analytically, and shot-based options
(``shots``, ``shot_distribution``) do not change the exact result; see
:ref:`adaptive-shot-allocation`. When it is ``False``, the backend samples and
divi estimates expectation values from counts.

Every backend that can evaluate expectation values analytically samples instead
when ``force_sampling=True`` is passed to its constructor, or set on the
:class:`~divi.backends.JobConfig` for :class:`~divi.backends.QoroService`.
:class:`~divi.backends.QiskitSimulator` also samples whenever it is given a
``qiskit_backend`` or ``noise_model``.

Backend Comparison
------------------

.. list-table::
   :header-rows: 1
   :widths: 16 21 21 21 21
   :stub-columns: 1

   * - Feature
     - :class:`~divi.backends.MaestroSimulator`
     - :class:`~divi.backends.QRMIBackend`
     - :class:`~divi.backends.QiskitSimulator`
     - :class:`~divi.backends.QoroService`
   * - **Runs where**
     - In your process
     - On a Maestro server on the same node, or an IBM quantum computer
     - In your process
     - Qoro cloud
   * - **Simulation Engine**
     - Qoro C++ (qoro-maestro)
     - Qoro C++ on a QRMI-managed Maestro server, or IBM hardware
     - Qiskit Aer
     - Cloud (Maestro / Aer / hardware)
   * - **Noise Support**
     - ``maestro.NoiseModel``
     - ``maestro.NoiseModel`` on Maestro; hardware noise on IBM
     - Qiskit fake backends & noise models
     - Hardware noise (real QPUs)

Depth Tracking
--------------

All backends accept ``track_depth=True`` to record per-batch depths; read them
with :meth:`~divi.backends.CircuitRunner.average_depth` and its siblings on
:class:`~divi.backends.CircuitRunner`.

.. code-block:: python

   backend = MaestroSimulator(track_depth=True)

Operational notes
-----------------

* **MaestroSimulator and many qubits**: Maestro's default method is statevector, whose memory doubles with every qubit.  For wide circuits set ``simulation_type="MatrixProductState"`` and a ``max_bond_dimension`` (see :ref:`Configuring MaestroSimulator <configuring-maestrosimulator>` above).

.. _operational-notes-shot-reproducibility:

* **Shot reproducibility**: ``MaestroConfig(seed=...)`` makes MaestroSimulator runs and QRMIBackend runs on a Maestro server, noisy or not, repeat exactly. Each circuit's seed is derived from its label and QASM, so circuits draw independently; a change to how the QASM is written, such as a program's ``precision``, gives different draws.  Left unset, runs draw from system entropy.

Next Steps
----------

* `tutorials/backends/qasm_thru_service.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/backends/qasm_thru_service.py>`_ and `tutorials/backends/backend_properties_conversion.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/backends/backend_properties_conversion.py>`_ — Qoro submission and backend-from-metadata workflows
* :doc:`../api_reference/backends` — full ``CircuitRunner``, ``JobConfig``, ``MaestroConfig``, and ``DeviceConfig`` reference
* :doc:`pipelines` — how programs drive backends through the pipeline
* :doc:`../algorithms/improving_results_qem` — error mitigation on noisy hardware
