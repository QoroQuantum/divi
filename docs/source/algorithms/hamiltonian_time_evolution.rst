Hamiltonian Time Evolution
==========================

The :class:`~divi.qprog.algorithms.TimeEvolution` program performs Hamiltonian time evolution simulation — simulating real-time quantum dynamics under a given Hamiltonian. Divi supports multiple Trotterization techniques out of the box: :class:`~divi.hamiltonians.trotterization.ExactTrotterization` (full Trotter-Suzuki decomposition) and :class:`~divi.hamiltonians.trotterization.QDrift` (randomised term sampling).

It supports three output modes:

- **Probability mode**: ``te.results`` contains measured basis-state probabilities (``dict[str, float]``).
- **Observable mode**: ``te.results`` contains the estimated expectation value (``float``).
- **Multi-observable mode**: ``te.results`` contains one expectation value per observable (``list[float]``), measured from a single shared evolution.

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

Pass a list (or tuple) to ``observable=`` to estimate several expectation
values from a single evolution.  ``te.results`` becomes a ``list[float]`` in
the same order as the input observables, and the cost is shared across them:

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

Two cost-saving mechanisms apply automatically:

- **Shared evolution**: the ``e^{-iHt}`` body is built and executed once per
  measurement group, not once per observable.
- **Cross-observable QWC grouping**:
  :class:`~divi.pipeline.stages.MeasurementStage` unions the Pauli terms of
  every observable and groups commuting terms into shared shot batches.  In
  the example above all three observables are diagonal in the Z basis, so
  they collapse into a single measurement group.

When a quantum error mitigation protocol is set, the savings extend further;
see :ref:`qem-multi-observable`.

Trotter Steps and Order
-----------------------

By default the evolution uses a single first-order Trotter step
(``n_steps=1``, ``order=1``).  ``order`` is the Suzuki-Trotter order and
must be ``1`` or an even integer ``>= 2`` (a non-conforming value raises
``ValueError``).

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

The default term-selection strategy is
:class:`~divi.hamiltonians.trotterization.ExactTrotterization`, which keeps every Hamiltonian
term.  Pass it explicitly to truncate small-coefficient terms — ``keep_top_n``
keeps the N largest-magnitude terms, ``keep_fraction`` keeps a fraction in
``(0, 1]`` (the two are mutually exclusive):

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

:class:`~divi.hamiltonians.trotterization.QDrift` samples terms and averages over multiple Hamiltonian samples.
Each of the ``n_steps`` Trotter steps draws its own ``sampling_budget`` terms independently.
Sampled evolution is first order, so it requires ``order=1``:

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
(`arXiv:2610.31515 <https://arxiv.org/abs/2610.31515>`_). Every term keeps at least
a fifth of its weighted probability, and the sampled Hamiltonian still equals
:math:`H` on average.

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

The strategy computes the probabilities when the program runs, from the
initial state, observable and time that ``TimeEvolution`` hands it. It needs:

- exactly one ``observable``;
- an initial state. Product states (``ZerosState``, ``OnesState``,
  ``SuperpositionState``, ``CustomPerQubitState``) are evaluated in closed
  form. Any other state is simulated once with Maestro's matrix-product-state
  simulator, which evaluates in one batch the Pauli strings of the nested
  commutators of :math:`H` with :math:`O` up to fourth order;
- ``sampling_budget`` set, and no ``keep_fraction`` or ``keep_top_n``.

The probabilities follow the paper's optimiser for the full circuit depth
(Appendices F and J). Its expansion holds only for small rotations, so the
strategy warns and samples by weight when
:math:`\lambda\,\mathrm{d}t > 0.5` (:math:`\lambda = \sum_j |c_j|`,
:math:`\mathrm{d}t` = ``time / (n_steps * sampling_budget)``), when no term
changes the observable in the initial state, or when the expansion's third- and
fourth-order corrections are too large next to the result.

The initial state and observable are evaluated once and reused for every time,
including across the programs of a
:class:`~divi.qprog.ensembles.TimeEvolutionTrajectory`. QAOA gives the strategy
no initial state or observable, so it raises an error there.

Time Evolution Trajectory
-------------------------

:class:`~divi.qprog.ensembles.TimeEvolutionTrajectory` simulates dynamics at
multiple time points.  By default it creates one ``TimeEvolution`` program
per time point, runs them via
:class:`~divi.qprog.ensembles.ProgramEnsemble` (with optional circuit batching), and
collects results into a time-ordered mapping.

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

The trajectory supports all the same options as ``TimeEvolution``
(``trotterization_strategy``, ``n_steps``, ``order``, ``initial_state``),
plus a fixed time step ``dt``.

**Fixed time step**

With ``n_steps``, every time point ``t`` is split into the same number of
Trotter steps, so each time point has its own step size ``t / n_steps`` and the
circuits have nothing in common.  Passing ``dt`` instead fixes the step size:
every time point must be a non-negative whole multiple of ``dt``, and the time
point ``k · dt`` is reached by ``k`` steps.  Each time point's circuit is then
the previous one with more steps added.

A backend that supports it uses this structure: it prepares the initial state
once, applies the same step over and over, and reads the observables whenever
it reaches a time point.  The trajectory then applies as many steps in total
as its last time point needs, instead of re-applying every earlier step for
each time point.  On :class:`~divi.backends.MaestroSimulator` this happens when:

- an ``observable`` is set; the results are exact expectation values, with no
  shot noise;
- no ``qem_protocol`` is set;
- the simulator estimates natively and has no noise model, i.e.
  ``force_sampling`` is off and its ``MaestroConfig`` has no ``noise_model``.

Otherwise each time point runs as its own program, still with steps of
``dt``.  ``dt`` requires ``ExactTrotterization`` and cannot be combined with
``n_steps``.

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

Because the whole trajectory is then a single simulation, it cannot be
cancelled part-way, shows no progress between time points, and is
checkpointed only once it has finished.  Whether it evolves incrementally is
decided when its programs are created, so a checkpoint only restores onto a
backend that makes the same choice.  Early time points get fewer
Trotter steps than ``n_steps`` would give them, so a looser Trotter error bound.

**Inspecting and batching**

Unless the trajectory evolves incrementally as above, each time point is its own
program in a :class:`~divi.qprog.ensembles.ProgramEnsemble` and inherits its
circuit batching; see :ref:`circuit-batching`. Like any ensemble,
``trajectory.dry_run()`` raises ``RuntimeError`` until ``create_programs()`` has
built the programs; see :ref:`ensemble-dry-run`.

Next Steps
----------

- Tutorial script: `time_evolution.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/dynamics/time_evolution.py>`_ — covers single-time-point evolution, trajectories, multi-observable groups, and QDrift.
- Learn about optimisation-based workflows in :doc:`ground_state_energy_estimation_vqe` and :doc:`combinatorial_optimisation_qaoa`
- Explore backend choices in :doc:`../execution_workflows/backends`
