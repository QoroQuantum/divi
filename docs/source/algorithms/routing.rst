Routing Problems (TSP & CVRP)
=============================

Divi provides specialised :class:`~divi.qprog.problems.TSPProblem` and
:class:`~divi.qprog.problems.CVRPProblem` classes for solving routing
problems with QAOA.  Both are :class:`~divi.qprog.problems.QAOAProblem`
subclasses and work with the same ``QAOA`` constructor described in
:doc:`combinatorial_optimisation_qaoa`. With the default
``encoding="one_hot"``, they implement the
**Constraint-Enhanced QAOA** (CE-QAOA) protocol [#onah2025]_, which uses
block one-hot encoding with W-state initialisation and an XY mixer, which keep
the state inside the block one-hot subspace.

CE-QAOA Components
------------------

CE-QAOA co-designs the encoding, initial state, and mixer:

- **W-state initialisation**: starts each qubit block in a uniform
  superposition over one-hot basis states (exactly one excitation per block).
- **XY mixer**: all-to-all XY coupling within each block swaps
  excitations without creating or destroying them, preserving the
  one-hot constraint of every block.
- **Reduced phase operator**: the constraint a block enforces is not
  penalised; the remaining constraints are.

Travelling Salesman Problem (TSP)
---------------------------------

Given a symmetric cost matrix, find the shortest tour visiting every city
exactly once and returning to the start.

.. dashboard-example: tsp

.. code-block:: python

   import numpy as np
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import TSPProblem
   from divi.qprog.optimizers import GridSearchOptimizer
   from divi.backends import MaestroSimulator

   cost = np.array([
       [0, 10, 15, 20],
       [10, 0, 35, 25],
       [15, 35, 0, 30],
       [20, 25, 30, 0],
   ])

   problem = TSPProblem(cost, start_city=0)
   backend = MaestroSimulator(shots=5000)

   qaoa = QAOA(
       problem,
       optimizer=GridSearchOptimizer(
           param_ranges=[(0, 3.14), (0, 3.14)],
           grid_points=10,
       ),
       max_iterations=1,
       backend=backend,
   )
   qaoa.run()
   best = qaoa.get_top_solutions(n=1, include_decoded=True, feasibility="repair")[0]
   print(best.decoded)  # decoded city sequence, returning to start_city

The ``start_city`` is fixed and excluded from the encoding, reducing the
problem from *n²* to *(n−1)²* qubits. See :class:`~divi.qprog.problems.TSPProblem`
for its arguments.

:class:`~divi.qprog.problems.TSPProblem` is a
:class:`~divi.qprog.problems.BinaryOptimizationProblem`, so
:class:`~divi.qprog.algorithms.PCE` accepts it:

.. skip: next

.. code-block:: python

   from divi.qprog.algorithms import PCE

   pce = PCE(
       TSPProblem(cost),
       optimizer=optimizer,
       backend=backend,
   )

Partitioned TSP
^^^^^^^^^^^^^^^

For instances too large for one register, set ``max_cities_per_partition``.
The cities are clustered into groups, each solved as its own
:class:`~divi.qprog.problems.TSPProblem`, and a
:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` patches their tours
into one. The cost matrix must be symmetric. ``program_factory=PCE`` runs
:class:`~divi.qprog.algorithms.PCE` on the groups.

.. warning::

   With ``max_cities_per_partition=3``, the groups can all come out smaller than
   three cities, which raises ``ValueError: No city cluster has three or more
   cities``. Use 4 or more, or solve the problem without partitioning.

.. skip: next

.. code-block:: python

   from divi.qprog.algorithms import QAOA
   from divi.qprog.ensembles import PartitioningProgramEnsemble

   problem = TSPProblem(cost, max_cities_per_partition=4)
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=1,
       optimizer=optimizer,
       backend=backend,
   )
   ensemble.run()
   bitstring, prob, tour, tour_cost = ensemble.aggregate_results()
   print(f"Tour: {tour}, cost: {tour_cost}, probability: {prob}")

Capacitated Vehicle Routing (CVRP)
----------------------------------

Route multiple vehicles from a depot to customers, respecting vehicle
capacity constraints.

Continuing with the imports and backend from the TSP example:

.. code-block:: python

   from divi.qprog.problems import CVRPProblem

   cost_matrix = np.array([
       [0, 10, 15, 20],
       [10, 0, 35, 25],
       [15, 35, 0, 30],
       [20, 25, 30, 0],
   ])
   demands = np.array([0, 3, 4, 2])  # depot demand = 0

   problem = CVRPProblem(
       cost_matrix,
       demands=demands,
       capacity=10.0,
       n_vehicles=2,
       depot=0,
   )

   qaoa = QAOA(
       problem,
       optimizer=GridSearchOptimizer(
           param_ranges=[(0, 3.14), (0, 3.14)],
           grid_points=10,
       ),
       max_iterations=1,
       backend=backend,
   )
   qaoa.run()

Capacity is not penalised in the Hamiltonian; it is enforced when solutions are
checked, filtered and repaired. See :class:`~divi.qprog.problems.CVRPProblem`
for the qubit layout and its arguments.

Binary Encoding
^^^^^^^^^^^^^^^

The ``encoding`` argument selects between the two routing encodings:

.. list-table:: One-hot versus binary routing encodings
   :header-rows: 1
   :widths: 18 28 27 27

   * - Encoding
     - Qubit scaling per slot
     - Advantage
     - Cost
   * - ``"one_hot"``
     - :math:`O(N)`
     - W-state initialisation and XY mixing preserve the one-hot constraint.
     - Larger register than binary encoding.
   * - ``"binary"``
     - :math:`O(\log N)`
     - Smaller register than one-hot encoding.
     - Produces a HUBO with higher-order interactions; it does not preserve
       feasibility through the one-hot mixer.

For example, one-hot CVRP can require 1,600 qubits for 20 customers and four
vehicles. Binary encoding reduces the register size:

.. code-block:: python

   problem = CVRPProblem(
       cost_matrix,
       demands=demands,
       capacity=10.0,
       n_vehicles=2,
       encoding="binary",   # compact binary encoding
   )

This produces a HUBO that Divi maps natively to higher-order Z interactions.
See ``compute_binary_block_config`` for qubit-count estimates.

Feasibility, Repair, and Energy
-------------------------------

Both classes provide feasibility, repair and energy checks (for CVRP, including
vehicle capacity); repair covers the one-hot encoding only. A TSP sample that is
not a valid tour decodes to ``None``. See
:meth:`~divi.qprog.problems.TSPProblem.is_feasible`,
:meth:`~divi.qprog.problems.TSPProblem.repair_infeasible_bitstring` and
:meth:`~divi.qprog.problems.TSPProblem.compute_energy`. QAOA's
``get_top_solutions`` uses them through ``feasibility``:

.. code-block:: python

   # PHQC mode (arXiv:2511.14296, Algorithm 4): keep only feasible
   # solutions, rank by objective energy (not probability).
   solutions = qaoa.get_top_solutions(n=5, feasibility="filter")

   # Repair infeasible solutions before ranking by energy.
   solutions = qaoa.get_top_solutions(n=5, feasibility="repair")

Loading Benchmark Instances
---------------------------

The ``parse_tsplib_file`` utility reads standard TSPLIB/CVRPLIB ``.vrp``
files, as used by benchmarks like QOBLIB:

.. skip: next

.. code-block:: python

   from divi.qprog.problems import parse_tsplib_file, parse_vrp_solution

   inst = parse_tsplib_file("XSH-n20-k4-01.vrp")
   # inst.cost_matrix, inst.demands, inst.capacity, inst.n_vehicles, ...

   opt_routes, opt_cost = parse_vrp_solution("XSH-n20-k4-01.opt.sol")

Qubit Scaling
-------------

.. list-table:: Qubit count by encoding
   :header-rows: 1

   * - Customers
     - Vehicles
     - One-hot
     - Binary (full)
     - Binary (tight)
   * - 3
     - 2
     - 18
     - 12
     - 12
   * - 10
     - 3
     - 300
     - 120
     - 60
   * - 20
     - 4
     - 1,600
     - 400
     - 120
   * - 50
     - 10
     - 25,000
     - 3,000
     - 360

Binary (full) uses the default ``max_steps=n_customers``; Binary (tight) uses
``max_steps ≈ customers / vehicles + 1``, and a ``max_steps`` below a vehicle's
stop count makes the instance infeasible.

Next Steps
----------

- Run the ``tutorials/routing/ce_qaoa_routing.py`` tutorial
- Explore the :doc:`../api_reference/qprog/optimizers`
- See :doc:`combinatorial_optimisation_qaoa` for general QAOA usage

References
----------

.. [#onah2025] Onah, C., Firt, R., & Michielsen, K. (2025).
   *Empirical Quantum Advantage in Constrained Optimization from Encoded
   Unitary Designs*. arXiv:2511.14296.
