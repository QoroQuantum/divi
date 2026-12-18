Hamiltonian Time Evolution
==========================

The :class:`~divi.qprog.algorithms.TimeEvolution` program performs Hamiltonian time evolution simulation — simulating real-time quantum dynamics under a given Hamiltonian. Divi supports multiple Trotterization techniques out of the box: :class:`~divi.hamiltonians.trotterization.ExactTrotterization` (full Trotter-Suzuki decomposition) and :class:`~divi.hamiltonians.trotterization.QDrift` (randomised term sampling).

It supports three output modes, each shown below: basis-state probabilities,
one expectation value, or several expectation values from a single shared
evolution.

Basic Usage
-----------

Without ``observable``, the program runs in probability mode:

.. code-block:: python

   import math
   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import TimeEvolution

   backend = MaestroSimulator(shots=5000)

   te = TimeEvolution(
       hamiltonian=SparsePauliOp.from_sparse_list(
           [("X", [0], 1.0), ("X", [1], 1.0)], num_qubits=2
       ),
       time=math.pi / 2,
       backend=backend,
   )
   te.run()

   probs = te.results
   print(probs)
   print(f"Circuits executed: {te.total_circuit_count}")

Bitstring keys put qubit 0 leftmost, the opposite of Qiskit's labels; see
:ref:`qubit-ordering`.

Observable Mode
---------------

Provide ``observable=...`` to estimate expectation values after evolution:

.. code-block:: python

   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import TimeEvolution

   backend = MaestroSimulator(shots=5000)

   te = TimeEvolution(
       hamiltonian=SparsePauliOp("X") + SparsePauliOp("Z"),
       time=0.6,
       n_steps=8,
       observable=SparsePauliOp("Z"),
       backend=backend,
   )
   te.run()
   print(f"<Z0> = {te.results:.6f}")

.. tip::

   On sampling backends, ``shot_distribution`` selects how the shot budget is
   allocated across measurement groups.  See
   :ref:`adaptive-shot-allocation` for the full list of strategies.

.. _time-evolution-multi-observable:

Multi-Observable Mode
---------------------

Pass a list of observables to estimate several expectation values from a
single evolution:

.. code-block:: python

   import math
   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import TimeEvolution

   backend = MaestroSimulator(shots=5000)

   def two_qubit(*terms):
       return SparsePauliOp.from_sparse_list(list(terms), num_qubits=2)

   te = TimeEvolution(
       hamiltonian=two_qubit(("X", [0], 1.0), ("X", [1], 1.0)),
       time=math.pi / 2,
       observable=[
           two_qubit(("Z", [0], 1.0)),
           two_qubit(("Z", [1], 1.0)),
           two_qubit(("ZZ", [0, 1], 1.0)),
       ],
       backend=backend,
   )
   te.run()

   z0, z1, zz = te.results
   print(f"<Z0>   = {z0:+.4f}")
   print(f"<Z1>   = {z1:+.4f}")
   print(f"<Z0Z1> = {zz:+.4f}")

The evolution circuit is built once per measurement group rather than once per
observable, and commuting observables share a group: in the example above all
three are diagonal in the Z basis, so they collapse into a single group. With a
quantum error mitigation protocol the savings extend further; see
:ref:`qem-multi-observable`.

Trotter Steps and Order
-----------------------

``n_steps`` sets the number of Trotter steps and ``order`` the Suzuki-Trotter
order:

.. code-block:: python

   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import TimeEvolution

   backend = MaestroSimulator(shots=5000)
   H = 0.7 * SparsePauliOp("Z") + 0.4 * SparsePauliOp("X")
   X0 = SparsePauliOp("X")

   # Compare first- and second-order Suzuki-Trotter at the same step count.
   for order in (1, 2):
       te = TimeEvolution(
           hamiltonian=H,
           time=1.0,
           n_steps=2,
           order=order,
           observable=X0,
           backend=backend,
       )
       te.run()
       print(f"order {order}: {te.expval():.4f}")

The default strategy,
:class:`~divi.hamiltonians.trotterization.ExactTrotterization`, keeps every
Hamiltonian term. Pass it explicitly to truncate small-coefficient terms:

.. code-block:: python

   from divi.hamiltonians.trotterization import ExactTrotterization

   te = TimeEvolution(
       hamiltonian=H,
       trotterization_strategy=ExactTrotterization(keep_top_n=1),
       time=1.0,
       observable=X0,
       backend=backend,
   )
   te.run()

QDrift Trotterization
---------------------

:class:`~divi.hamiltonians.trotterization.QDrift` samples terms and averages over
multiple Hamiltonian samples. Sampled evolution is first order, so it requires
``order=1``:

.. code-block:: python

   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.hamiltonians.trotterization import QDrift
   from divi.qprog.algorithms import TimeEvolution
   from divi.qprog.initial_states import SuperpositionState

   backend = MaestroSimulator(shots=5000)
   qdrift = QDrift(
       keep_fraction=0.5,
       sampling_budget=2,
       n_hamiltonians_per_iteration=4,
       sampling_strategy="weighted",
       seed=7,
   )

   te = TimeEvolution(
       hamiltonian=SparsePauliOp.from_sparse_list(
           [("Z", [0], 0.7), ("X", [0], 0.4), ("Z", [1], 0.2)], num_qubits=2
       ),
       trotterization_strategy=qdrift,
       time=0.8,
       initial_state=SuperpositionState(),
       backend=backend,
   )
   te.run()
   print(te.results)

**State-aware sampling (StateDRIFT)**

``sampling_strategy="weighted"`` picks terms by coefficient size alone. With
``sampling_strategy="state_drift"``, :class:`~divi.qprog.algorithms.TimeEvolution`
instead picks them by how strongly each term changes the measured observable in
the initial state, following StateDRIFT
(`arXiv:2610.31515 <https://arxiv.org/abs/2610.31515>`_). It needs exactly one
observable and an initial state:

.. code-block:: python

   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.hamiltonians.trotterization import QDrift
   from divi.qprog.algorithms import TimeEvolution
   from divi.qprog.initial_states import CustomPerQubitState

   hamiltonian = SparsePauliOp.from_sparse_list(
       [("ZZ", [0, 1], 1.0), ("ZZ", [1, 2], 1.0), ("X", [0], 0.7),
        ("X", [1], 0.7), ("X", [2], 0.7), ("Y", [1], 0.4)],
       num_qubits=3,
   )
   te = TimeEvolution(
       hamiltonian=hamiltonian,
       trotterization_strategy=QDrift(
           sampling_budget=4,
           n_hamiltonians_per_iteration=20,
           sampling_strategy="state_drift",
           seed=7,
       ),
       time=0.05,
       n_steps=2,
       initial_state=CustomPerQubitState("0+1"),
       observable=SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], num_qubits=3),
       backend=MaestroSimulator(),
   )
   te.run()
   print(te.results)

The strategy's expansion holds only for small rotations; when it does not, the
strategy warns and samples by weight. See
:class:`~divi.hamiltonians.trotterization.QDrift` for its requirements.

Time Evolution Trajectory
-------------------------

:class:`~divi.qprog.ensembles.TimeEvolutionTrajectory` simulates dynamics at
multiple time points, running one ``TimeEvolution`` program per point through
:class:`~divi.qprog.ensembles.ProgramEnsemble` and collecting the results into a
time-ordered mapping.

.. dashboard-example: simulation

.. code-block:: python

   import math
   import numpy as np
   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles import TimeEvolutionTrajectory

   backend = MaestroSimulator(shots=5000)

   trajectory = TimeEvolutionTrajectory(
       hamiltonian=SparsePauliOp("X"),
       time_points=np.linspace(0.01, math.pi, 20).tolist(),
       observable=SparsePauliOp("Z"),
       backend=backend,
   )
   trajectory.run()

   results = trajectory.aggregate_results()
   # results: {time: ⟨Z⟩}, one entry per time point, in time order

   trajectory.visualize_results()   # plots ⟨Z⟩ vs time

**Fixed time step**

With ``n_steps``, every time point is split into the same number of Trotter
steps, so the circuits have nothing in common. Passing ``dt`` instead fixes the
step size, and each time point's circuit is the previous one with more steps
added. A backend that supports it
(:attr:`~divi.backends.CircuitRunner.supports_incremental_evolution`, which
:class:`~divi.backends.MaestroSimulator` does for exact expectation values)
prepares the initial state once and reads the observables as it reaches each
time point, instead of re-applying every earlier step for each one.

.. code-block:: python

   from qiskit.quantum_info import SparsePauliOp
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles import TimeEvolutionTrajectory

   hamiltonian = SparsePauliOp.from_sparse_list(
       [("ZZ", [0, 1], 1.0), ("ZZ", [1, 2], 1.0)]
       + [("X", [q], 0.7) for q in range(3)],
       num_qubits=3,
   )
   trajectory = TimeEvolutionTrajectory(
       hamiltonian=hamiltonian,
       time_points=[0.1 * k for k in range(1, 51)],
       dt=0.1,
       observable=SparsePauliOp.from_sparse_list([("Z", [1], 1.0)], num_qubits=3),
       backend=MaestroSimulator(),
   )
   trajectory.run()
   results = trajectory.aggregate_results()   # ⟨Z₁⟩ at t = 0.1, 0.2, ..., 5.0

An incremental trajectory is a single simulation, so it cannot be cancelled
part-way, shows no progress between time points, and is checkpointed only once
it has finished.

**Inspecting and batching**

Otherwise each time point is its own program in a
:class:`~divi.qprog.ensembles.ProgramEnsemble` and inherits its circuit
batching; see :ref:`circuit-batching` and :ref:`ensemble-dry-run`.

Next Steps
----------

- Tutorial script: `time_evolution.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/dynamics/time_evolution.py>`_ — covers single-time-point evolution, trajectories, multi-observable groups, and QDrift.
- Learn about optimisation-based workflows in :doc:`ground_state_energy_estimation_vqe` and :doc:`combinatorial_optimisation_qaoa`
- Explore backend choices in :doc:`../execution_workflows/backends`
