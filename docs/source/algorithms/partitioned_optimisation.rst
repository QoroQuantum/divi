Partitioned Optimisation
========================

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` splits a graph or QUBO problem too large for one program into sub-problems, runs each as its own program, and aggregates the candidate solutions into one global solution.

Graph Partitioning QAOA
-----------------------

Configure a graph problem for partitioning with
:class:`~divi.qprog.problems.GraphPartitioningConfig`:

.. dashboard-example: optimization

.. code-block:: python

   import networkx as nx
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxCutProblem, GraphPartitioningConfig
   from divi.qprog.ensembles import PartitioningProgramEnsemble
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   # Large graph
   large_graph = nx.erdos_renyi_graph(20, 0.3)

   # Configure partitioning
   config = GraphPartitioningConfig(
       max_n_nodes_per_cluster=8,           # Maximum nodes per quantum partition
       minimum_n_clusters=3,                # Minimum number of partitions (optional)
       partitioning_algorithm="metis"       # Algorithm: "spectral", "metis", or "kernighan_lin"
   )

   # Create the problem with partitioning config
   problem = MaxCutProblem(large_graph, config=config)

   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   # Execute workflow
   ensemble.run()

   # Aggregate results from all partitions
   bitstring, prob, quantum_solution, energy = ensemble.aggregate_results()

   print(f"Cut weight: {-energy}")
   print(f"Probability: {prob}")
   print(f"Total circuits executed: {ensemble.total_circuit_count}")

``aggregate_results`` returns the best :class:`~divi.qprog.mixins.SolutionEntry`,
``get_top_solutions`` a ranked list. ``bitstring`` has one bit per node of the
full graph. A ``rustworkx`` graph partitions exactly like the ``networkx`` graph
labelled by its node indices. ``MaxWeightCycleProblem`` cannot be partitioned,
since its variables are edges.

Aggregation Strategies
^^^^^^^^^^^^^^^^^^^^^^

``aggregate_results`` and ``get_top_solutions`` combine each partition's
candidate solutions through a ``strategy``, for every partitioned problem:

- :class:`~divi.qprog.ensembles.BeamSearchStrategy` (the default) extends
  partial solutions one partition at a time and keeps the best ``beam_width``.
- :class:`~divi.qprog.ensembles.HierarchicalStrategy` solves groups of
  partitions independently, then merges the groups pairwise.

.. code-block:: python

   from divi.qprog.ensembles import BeamSearchStrategy, HierarchicalStrategy

   greedy = ensemble.aggregate_results(strategy=BeamSearchStrategy(beam_width=1))
   merged = ensemble.aggregate_results(
       strategy=HierarchicalStrategy(group_size=2, k_per_partition=5)
   )

See :doc:`../execution_workflows/program_ensembles` for all parameters.

QUBO Partitioning (QAOA or PCE)
-------------------------------

.. note::

   Everything in this section — D-Wave's ``EnergyImpactDecomposer`` and
   ``SplatComposer``, Divi's
   :class:`~divi.qprog.problems.CommunityDecomposer`, and the ``decomposer``
   argument itself — needs the D-Wave ``hybrid`` package, which the
   ``qubo-decompose`` extra installs:
   ``pip install "qoro-divi[qubo-decompose]"``. Plain QUBO and HUBO
   problems work on the core install — see :ref:`optional-extras`.

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` partitions a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` configured with D-Wave's hybrid decomposer/composer.
``program_factory`` selects the per-partition program class, and the
ensemble's remaining keyword arguments go to every partition's program. For
QAOA, ``cost_scale_fn=compute_cost_scale`` scales each partition's cost angle
separately.

The examples share one BQM and setup:

.. code-block:: python

   import dimod
   import hybrid
   from qiskit.circuit.library import RYGate, RZGate
   from divi.qprog.algorithms import (
       PCE,
       QAOA,
       DenseEncoding,
       GenericLayerAnsatz,
       InterpolationStrategy,
       IterativeQAOA,
       SoftObjective,
   )
   from divi.qprog.problems import BinaryOptimizationProblem
   from divi.qprog.ensembles import PartitioningProgramEnsemble
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   def run_partitioned(ensemble):
       ensemble.run()
       return ensemble.aggregate_results()

   large_bqm = dimod.generators.gnp_random_bqm(25, 0.5, vartype="BINARY")
   decomposer = hybrid.EnergyImpactDecomposer(size=5)
   optimizer = ScipyOptimizer(method=ScipyMethod.COBYLA)
   backend = MaestroSimulator()

   # --- QAOA partitions, with an explicit composer ---
   problem = BinaryOptimizationProblem(
       large_bqm,
       decomposer=decomposer,
       composer=hybrid.SplatComposer(),
   )
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=2,
       optimizer=optimizer,
       max_iterations=10,
       backend=backend,
   )
   best_qaoa = run_partitioned(ensemble)

   # --- PCE partitions ---
   problem = BinaryOptimizationProblem(large_bqm, decomposer=decomposer)
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=PCE,
       ansatz=GenericLayerAnsatz([RYGate, RZGate]),
       n_layers=2,
       encoding=DenseEncoding(),
       objective=SoftObjective(alpha=2.0),
       optimizer=optimizer,
       max_iterations=10,
       backend=backend,
   )
   best_pce = run_partitioned(ensemble)

   # --- Iterative QAOA partitions ---
   problem = BinaryOptimizationProblem(large_bqm, decomposer=decomposer)
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=IterativeQAOA,
       max_depth=2,
       strategy=InterpolationStrategy.INTERP,
       max_iterations_per_depth=10,
       optimizer=optimizer,
       backend=backend,
   )
   best_iter = run_partitioned(ensemble)

The ``decomposer`` and optional ``composer`` are configured on
:class:`~divi.qprog.problems.BinaryOptimizationProblem`. For progress output,
circuit batching, and Ctrl+C behaviour, see
:doc:`../execution_workflows/program_ensembles`.

Custom Partition Programs
^^^^^^^^^^^^^^^^^^^^^^^^^

This applies to every partitioned problem, not only QUBOs. ``program_factory``
can be any callable returning a solution-sampling program
(:class:`~divi.qprog.mixins.SolutionSamplingMixin`) for a partition's
``problem``:

.. code-block:: python

   from divi.qprog.algorithms import QAOA

   def build_program(problem, **kwargs):
       return QAOA(problem, n_layers=3, max_iterations=20, **kwargs)

   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=build_program,
       optimizer=optimizer,
       backend=backend,
   )

A custom program must meet the contract described in
:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble`; in particular, the
factory must build the same programs for the same partitions every time.

Structure-Aware Partitioning (Community Decomposer)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instead of the hybrid ``EnergyImpactDecomposer``, pass a
:class:`~divi.qprog.problems.CommunityDecomposer` — a drop-in ``hybrid``
decomposer that splits the QUBO by the *community structure* of its interaction
graph: it separates the graph's connected components, then clusters each one
within the size budget by the chosen ``method``.

It is configured with a :class:`~divi.qprog.problems.QUBOPartitioningConfig`
(size limits, clustering method and seed). ``local_search=True`` on
:class:`~divi.qprog.problems.BinaryOptimizationProblem` adds a greedy polish of
each aggregated solution and works with any decomposer.

.. code-block:: python

   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import CommunityDecomposer, QUBOPartitioningConfig

   problem = BinaryOptimizationProblem(
       large_bqm,
       decomposer=CommunityDecomposer(
           QUBOPartitioningConfig(max_n_variables_per_cluster=5)  # method="modularity"
       ),
       composer=hybrid.SplatComposer(),
       local_search=True,
   )
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=2,
       optimizer=optimizer,
       max_iterations=10,
       backend=backend,
   )
   best_community = run_partitioned(ensemble)
