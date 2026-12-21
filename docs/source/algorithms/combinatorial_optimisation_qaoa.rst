Combinatorial Optimisation with QAOA
====================================

Divi provides several routes from a graph, QUBO, or HUBO to a binary solution.
This page covers QAOA usage; PCE is in :doc:`pce`, portfolios in
:doc:`portfolio_optimisation`, and graph and QUBO partitioning in
:doc:`partitioned_optimisation`.

.. list-table:: Workflows
   :header-rows: 1
   :widths: 30 70

   * - Workflow
     - Behaviour
   * - :class:`~divi.qprog.algorithms.QAOA`
     - Standard cost/mixer construction; uses roughly one qubit per binary
       variable.
   * - :class:`~divi.qprog.algorithms.IterativeQAOA`
     - Increases QAOA depth gradually and warm-starts each depth; runs several
       optimisations.

QAOAProblem Contract and Hamiltonian Helpers
--------------------------------------------

Every problem solved with QAOA in Divi is represented as a
:class:`~divi.qprog.problems.QAOAProblem` subclass. QAOA depends only on this
interface, not on graphs, QUBOs, or routes directly.

Divi ships several concrete subclasses — graph problems,
:class:`~divi.qprog.problems.BinaryOptimizationProblem` (QUBO/HUBO), and
:class:`~divi.qprog.problems.MaxWeightMatchingProblem` — described in the
sections below, and routing problems
(:class:`~divi.qprog.problems.TSPProblem`,
:class:`~divi.qprog.problems.CVRPProblem`), described in :doc:`routing`.

Custom problems provide a ``cost_hamiltonian`` (a
:class:`~qiskit.quantum_info.SparsePauliOp`) and a ``decode_fn``; optional hooks
customise the mixer, initial state, feasibility, repair and energy. See
:class:`~divi.qprog.problems.QAOAProblem` for the full contract. Two helpers
build the cost Hamiltonian from common inputs:

* :func:`~divi.hamiltonians.to_spo` — a PennyLane operator, sparse Pauli
  operator, or ``{pauli_string: coefficient}``.
* :func:`~divi.hamiltonians.qubo_to_spo` — a QUBO/HUBO mapping, matrix, or
  :class:`~dimod.binary.BinaryQuadraticModel`.

.. code-block:: python

   from divi.hamiltonians import to_spo, qubo_to_spo

   cost_from_dict = to_spo({"XI": 1.0, "IZ": 0.5})
   cost_from_qubo = qubo_to_spo({(0,): -1.0, (1,): -1.0, (0, 1): 2.0})

Builders for ``mixer_hamiltonian`` include
:func:`~divi.hamiltonians.x_mixer`, :func:`~divi.hamiltonians.xy_mixer`,
:func:`~divi.hamiltonians.bit_flip_mixer`, and
:func:`~divi.hamiltonians.edge_driver`.

Single-Instance QAOA
--------------------

QAOA takes a :class:`~divi.qprog.problems.QAOAProblem`; its main circuit knobs
are ``initial_state`` and ``n_layers``.

Pass an :class:`~divi.qprog.initial_states.InitialState` subclass for ``initial_state``,
such as :class:`~divi.qprog.initial_states.ZerosState`,
:class:`~divi.qprog.initial_states.SuperpositionState`,
:class:`~divi.qprog.initial_states.WState` (one-hot encodings) or
:class:`~divi.qprog.initial_states.DickeState` (fixed Hamming weight). When
omitted, QAOA uses the problem's ``recommended_initial_state``.

QAOA always uses the problem's mixer, whatever the initial state. A
:class:`~divi.qprog.initial_states.WState` or
:class:`~divi.qprog.initial_states.DickeState` keeps its one-hot or fixed-weight
subspace only if that mixer conserves it, e.g. an
:func:`~divi.hamiltonians.xy_mixer`.

**Initial parameters:** ``run(initial_params=...)`` warm-starts QAOA; see
:ref:`variational-run-controls` in :doc:`../execution_workflows/core_concepts`.

**Cost angle units:** pass :func:`~divi.hamiltonians.compute_cost_scale` as
``cost_scale_fn`` to make ``gamma`` independent of the units of the
coefficients; each program, and each partition of an ensemble, gets its own
scale:

.. skip: next

.. code-block:: python

   from divi.hamiltonians import compute_cost_scale

   qaoa = QAOA(problem, n_layers=2, cost_scale_fn=compute_cost_scale, ...)

The layers are ``exp(-i · gamma / cost_scale · H)`` and ``exp(-i · beta · H_M)``,
and QAOA minimises ``H``. For an objective ``C`` to maximise, such as a cut,
``H`` is ``-C`` up to a constant, so angles published for ``exp(-i · gamma · C)``
transfer as ``(-gamma * cost_scale, beta)``.

Trotterization Strategies
-------------------------

The default :class:`~divi.hamiltonians.trotterization.ExactTrotterization` applies every cost
term. :class:`~divi.hamiltonians.trotterization.QDrift` samples terms.

See :class:`~divi.hamiltonians.trotterization.QDrift` for its arguments.
Assuming ``QAOA`` is imported and ``problem`` is defined, pass it as
``trotterization_strategy``:

.. skip: next

.. code-block:: python

   from divi.hamiltonians.trotterization import QDrift

   qdrift = QDrift(
       keep_fraction=0.2,
       sampling_budget=5,
       n_hamiltonians_per_iteration=3,
       sampling_strategy="weighted",
       seed=1997,
   )
   qaoa = QAOA(problem, trotterization_strategy=qdrift, ...)

.. note::

   Final sampling draws fresh Hamiltonian terms, so ``best_probs`` and
   ``get_top_solutions`` are stochastic; a repeatable run needs the ``QDrift``
   seed and the backend seed (see :ref:`reproducibility`).

For a full comparison of Exact Trotterization vs QDrift (including circuit depth and
count), see the `qaoa_qdrift.py
<https://github.com/QoroQuantum/divi/blob/main/tutorials/optimization/qaoa_qdrift.py>`_
tutorial.

.. _graph-problems:

Graph Problems
--------------

Built-in graph problems include:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Problem class
     - Description
   * - :class:`~divi.qprog.problems.MaxCutProblem`\ ``(graph)``
     - Objective: a split of the nodes into two subsets that maximises the total weight of
       the edges between them.
   * - :class:`~divi.qprog.problems.MaxCliqueProblem`\ ``(graph)``
     - Objective: the largest complete subgraph, where every node is connected to every other.
   * - :class:`~divi.qprog.problems.MaxIndependentSetProblem`\ ``(graph)``
     - Objective: the largest set of vertices with no edges between them.
   * - :class:`~divi.qprog.problems.MinVertexCoverProblem`\ ``(graph)``
     - Objective: the smallest set of vertices such that every edge is incident to at least one selected vertex.
   * - :class:`~divi.qprog.problems.MaxWeightCycleProblem`\ ``(graph)``
     - Objective: node-disjoint directed cycles maximising the product of their edge weights.
   * - :class:`~divi.qprog.problems.MaxWeightMatchingProblem`\ ``(graph)``
     - Objective: the set of edges with maximum total weight where no two edges share a node.

``MaxCliqueProblem``, ``MaxIndependentSetProblem`` and ``MinVertexCoverProblem`` take
``use_constrained_mixer`` (default ``True``); ``False`` uses the X mixer with
penalty terms instead. Each problem takes a ``networkx`` or ``rustworkx``
graph, and ``get_top_solutions(feasibility="filter")`` ranks samples by the
problem's energy. For cliques, independent sets, vertex covers and matchings,
``feasibility="repair"`` repairs the infeasible samples as well, then improves
every sample with a classical local search.

Example: Finding the max-clique of a graph:

.. dashboard-example: max-clique

.. code-block:: python

   import networkx as nx
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxCliqueProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   # Create a graph
   G = nx.bull_graph()

   qaoa_problem = QAOA(
       MaxCliqueProblem(G, use_constrained_mixer=True),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   qaoa_problem.run()

   # Get top-N solutions by probability
   top_solutions = qaoa_problem.get_top_solutions(n=5, include_decoded=True)
   print(f"Quantum Solution: {set(top_solutions[0].decoded)}")
   print(f"Total circuits: {qaoa_problem.total_circuit_count}")
   print("\nTop 5 solutions by probability:")
   for i, sol in enumerate(top_solutions, 1):
       print(f"{i}. Nodes: {sol.decoded} (probability: {sol.prob:.2%})")

QUBO Problems
-------------

Divi's QAOA solver also handles Quadratic Unconstrained Binary Optimisation
(QUBO) problems. A :class:`~divi.qprog.problems.BinaryOptimizationProblem`
takes a NumPy or :mod:`scipy.sparse` matrix, a nested list, or a
:class:`~dimod.binary.BinaryQuadraticModel`. Problems are minimised; negate an
objective to maximise it.

NumPy Array-based Input
^^^^^^^^^^^^^^^^^^^^^^^

.. dashboard-example: qubo-numpy

.. code-block:: python

   import numpy as np
   import dimod
   from divi.backends import MaestroSimulator
   from divi.hamiltonians import qubo_to_matrix
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import BinaryOptimizationProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

   # Generate a random QUBO; the matrix leaves out the BQM's constant offset
   bqm = dimod.generators.randint(5, vartype="BINARY", low=-10, high=10, seed=1997)
   qubo_array = qubo_to_matrix(bqm)

   qaoa_problem = QAOA(
       BinaryOptimizationProblem(qubo_array),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   qaoa_problem.run()

   # Get top-N solutions by probability
   top_solutions = qaoa_problem.get_top_solutions(n=5, include_decoded=True)
   print(f"Solution: {top_solutions[0].decoded}")
   print(f"Best loss: {qaoa_problem.best_loss}")
   print("\nTop 5 solutions by probability (energy excludes the BQM offset):")
   for i, sol in enumerate(top_solutions, 1):
       solution_array = np.array([int(bit) for bit in sol.bitstring])
       energy = bqm.energy(dict(zip(sorted(bqm.variables), solution_array))) - bqm.offset
       print(f"{i}. {sol.bitstring}: {sol.prob:.2%} (energy: {energy:.4f})")

BinaryQuadraticModel Input
^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``BINARY`` BQM keeps its labels: a solution is a mapping such as
``{"w": 0, "x": 1, "y": 0}`` that ``bqm.energy`` accepts directly. Qubits follow
the sorted label order, so an entry's ``bitstring`` reads in that order.

.. dashboard-example: bqm

.. code-block:: python

   import dimod

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import QAOA
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import BinaryOptimizationProblem

   bqm = dimod.BinaryQuadraticModel(
       {"w": 10, "x": -3, "y": 2},
       {("w", "x"): -1, ("x", "y"): 1},
       vartype=dimod.Vartype.BINARY,
   )
   qaoa = QAOA(
       BinaryOptimizationProblem(bqm),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   qaoa.run()

   entry = qaoa.get_top_solutions(n=1, include_decoded=True)[0]
   print(f"Solution: {entry.decoded}")
   print(f"BQM energy: {bqm.energy(entry.decoded)}")

.. _linear-constraints:

Linear Constraints
^^^^^^^^^^^^^^^^^^

Pass :class:`~divi.qprog.problems.LinearConstraint` objects through
``constraints=`` to add constraints :math:`\sum_i a_i x_i \;(=, \le, \ge)\; b`.
Each becomes a squared penalty scaled by ``penalty_weight``.

.. code-block:: python

   import numpy as np

   from divi.qprog.problems import BinaryOptimizationProblem, LinearConstraint

   objective = np.diag([-1.0, -2.0, -3.0])
   problem = BinaryOptimizationProblem(
       objective,
       constraints=[
           LinearConstraint([1, 1, 1], "==", 2),     # exactly two variables set
           LinearConstraint([3, 1, 2], "<=", 4),     # a weighted cap
       ],
       penalty_weight=5.0,
   )
   print(problem.cost_hamiltonian.num_qubits)       # 3 decision + 3 slack (range 0-4) = 6
   print(problem.is_feasible("011"))                # True: 1 + 2 <= 4

Inequalities add slack qubits, which ``get_top_solutions`` drops from the
returned solutions. ``get_top_solutions(feasibility="filter")`` on QAOA or PCE
returns feasible solutions ranked by objective. Slack encoding, rounding
warnings and the errors raised for unsatisfiable constraints are described in
:class:`~divi.qprog.problems.LinearConstraint`; constraints cannot be combined
with a ``decomposer``.

HUBO Problems
-------------

Divi's QAOA solver supports Higher-Order Binary Optimisation (HUBO) problems —
polynomials with cubic or higher-degree interactions.  A HUBO is passed as a
dictionary mapping variable tuples to coefficients:

.. code-block:: python

   hubo = {
       ("a",): -2.0,           # linear
       ("a", "b"): 1.5,        # quadratic
       ("a", "b", "c"): 2.0,   # cubic
   }

Variables can use any hashable labels (strings, integers, etc.).

Hamiltonian Builders
^^^^^^^^^^^^^^^^^^^^

:class:`~divi.qprog.problems.BinaryOptimizationProblem` converts a HUBO to an
Ising Hamiltonian with ``hamiltonian_builder``: ``"native"`` (default) maps each
term to a multi-Z interaction with no extra qubits, and ``"quadratized"`` adds
ancilla qubits to reduce it to two-body form.

Example
^^^^^^^

.. dashboard-example: hubo

.. code-block:: python

   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import BinaryOptimizationProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   hubo = {
       ("a",): -2.0,
       ("b",): 1.0,
       ("c",): -3.0,
       ("a", "b"): 1.5,
       ("c", "d"): -1.0,
       ("a", "b", "c"): 2.0,
   }

   qaoa = QAOA(
       BinaryOptimizationProblem(hubo, hamiltonian_builder="native"),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(shots=5000),
   )

   qaoa.run()

   # HUBO solutions are dictionaries mapping variable names to binary values.
   print(qaoa.get_top_solutions(n=1, include_decoded=True)[0].decoded)   # {label: 0 or 1} for "a" to "d"

Matching Problems
-----------------

:class:`~divi.qprog.problems.MaxWeightMatchingProblem` (see :ref:`graph-problems`)
runs directly with QAOA:

.. code-block:: python

   import networkx as nx
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxWeightMatchingProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   G = nx.Graph()
   G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 1.0), (2, 3, 5.0)])

   problem = MaxWeightMatchingProblem(G, penalty_weight=10.0)
   qaoa = QAOA(
       problem,
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   qaoa.run()
   best = qaoa.get_top_solutions(n=1, include_decoded=True, feasibility="filter")[0]
   print(f"Matching: {best.decoded}")

Edge-based partitioning is enabled with ``max_edges_per_partition``:

.. code-block:: python

   from divi.qprog.algorithms import QAOA
   from divi.qprog.ensembles import PartitioningProgramEnsemble

   problem = MaxWeightMatchingProblem(
       G,
       penalty_weight=10.0,
       max_edges_per_partition=15,
       partition_algorithm="kernighan_lin",
   )

   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   ensemble.run()
   bitstring, prob, matching, energy = ensemble.aggregate_results()
   print(f"Matching: {matching}, weight: {-energy}, probability: {prob}")
   print(f"Edge assignment: {bitstring}")

Each partition is solved independently and the candidate matchings are
combined by beam search. See
:class:`~divi.qprog.problems.MaxWeightMatchingProblem` for ``penalty_weight``,
the partitioning algorithms and the classical clean-up step.

Iterative QAOA
--------------

:class:`~divi.qprog.algorithms.IterativeQAOA` iteratively
increases the depth from 1 to ``max_depth``, warm-starting each depth with
parameters interpolated from the previous optimum.  This strategy is based on
`arXiv:2504.01694 <https://arxiv.org/abs/2504.01694>`_.

Three interpolation strategies are available via :class:`~divi.qprog.algorithms.InterpolationStrategy`:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Strategy
     - Description
   * - :attr:`~divi.qprog.algorithms.InterpolationStrategy.INTERP`
     - Linear interpolation (Zhou et al.).
   * - :attr:`~divi.qprog.algorithms.InterpolationStrategy.FOURIER`
     - Fourier parameterisation of Zhou et al. (`arXiv:1812.01041
       <https://arxiv.org/abs/1812.01041>`_): sine modes for
       :math:`\gamma`, cosine modes for :math:`\beta`.
   * - :attr:`~divi.qprog.algorithms.InterpolationStrategy.CHEBYSHEV`
     - Shifted Chebyshev polynomials on the layer grid (`arXiv:2504.01694
       <https://arxiv.org/abs/2504.01694>`_).

Example:

.. dashboard-example: iterative-qaoa

.. code-block:: python

   import networkx as nx
   from divi.qprog.algorithms import InterpolationStrategy, IterativeQAOA
   from divi.qprog.problems import MaxCutProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   graph = nx.random_regular_graph(3, 16, seed=42)

   iterative = IterativeQAOA(
       MaxCutProblem(graph),
       max_depth=5,
       strategy=InterpolationStrategy.INTERP,
       max_iterations_per_depth=10,
       backend=MaestroSimulator(shots=5000),
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
   )
   iterative.run()

   print(f"Best depth: {iterative.best_depth}")
   print(f"Best loss:  {iterative.best_loss:.6f}")
   best = iterative.get_top_solutions(n=1, include_decoded=True)[0]
   print(f"Solution:   {best.decoded}")

   # Per-depth optimization history
   for entry in iterative.depth_history:
       print(f"  p={entry['depth']}  loss={entry['best_loss']:.6f}")

``max_iterations_per_depth`` can also be a callable, and
``convergence_threshold`` stops the run early:

.. code-block:: python

   iterative = IterativeQAOA(
       MaxCutProblem(graph),
       max_depth=5,
       strategy=InterpolationStrategy.FOURIER,
       max_iterations_per_depth=lambda depth: 10 + 5 * depth,
       convergence_threshold=1e-4,  # stop early if improvement is negligible
       backend=MaestroSimulator(shots=5000),
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
   )

Spin Moments
------------

Beyond the top bitstrings, the measured distribution yields
:math:`\langle Z_i Z_j \rangle` via
:meth:`~divi.qprog.mixins.SolutionSamplingMixin.get_correlations` — how strongly wires
*i* and *j* agree (``+1``) or disagree (``-1``) — and :math:`\langle Z_i \rangle`
via :meth:`~divi.qprog.mixins.SolutionSamplingMixin.get_magnetisations`.

.. code-block:: python

   import networkx as nx
   import numpy as np
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxCutProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   qaoa_problem = QAOA(
       MaxCutProblem(nx.cycle_graph(6)),
       n_layers=1,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(shots=2000),
   )
   qaoa_problem.run()

   correlations = qaoa_problem.get_correlations()

   # Strongest pair, ignoring the unit diagonal.
   off_diagonal = np.triu(np.abs(correlations), k=1)
   i, j = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)
   print(f"Wires {i} and {j}: {correlations[i, j]:+.3f}")

Next Steps
----------

- `tutorials/optimization/ <https://github.com/QoroQuantum/divi/tree/main/tutorials/optimization>`_ — QAOA, PCE and partitioning examples
- :doc:`routing` — TSP and CVRP with constraint-preserving encodings
- :doc:`../api_reference/qprog/optimizers` — available optimizers and their parameters
- :doc:`../execution_workflows/backends` — simulators and services
- :doc:`../tools/qubo_characterization` — diagnose a QUBO and find
  ``γ`` / ``β`` before running QAOA
- :doc:`../api_reference/qprog/problems` — full :class:`~divi.qprog.problems.QAOAProblem` API
