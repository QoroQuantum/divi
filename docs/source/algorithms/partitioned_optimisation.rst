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
full graph; ``prob`` multiplies the chosen partition candidates' probabilities.

``decoded`` names nodes the same way a
problem built without ``config`` does: ``networkx`` node labels, or
``rustworkx`` node indices. A ``rustworkx`` graph and the ``networkx`` graph labelled by its node
indices are partitioned identically by every algorithm, and both read edge
weights the same way: the ``"weight"`` attribute in ``networkx``, and a numeric
payload or the ``"weight"`` entry of a dict payload in ``rustworkx``.
``MaxWeightCycleProblem`` cannot be partitioned, since its variables are edges.

Nodes without any edge belong to no partition; the global solution gives each
its trivially optimal value (selected for ``MaxIndependentSetProblem``, left out
for the other problems, except that ``MaxCliqueProblem`` selects one when the
result would otherwise be empty). ``MaxCliqueProblem``,
``MaxIndependentSetProblem`` and ``MinVertexCoverProblem`` score global
solutions with the penalised cost whatever the mixer, and repair infeasible
aggregated solutions greedily, or drop them with ``get_top_solutions(strict=True)``.

Aggregation Strategies
^^^^^^^^^^^^^^^^^^^^^^

``aggregate_results`` and ``get_top_solutions`` combine each partition's
candidate solutions through a ``strategy``, for every partitioned problem:

- :class:`~divi.qprog.ensembles.BeamSearchStrategy` (the default) extends
  partial solutions one partition at a time and keeps the best ``beam_width``.
  ``beam_width=1`` is greedy; ``n_partition_candidates`` sets how many
  candidates each partition offers.
- :class:`~divi.qprog.ensembles.HierarchicalStrategy` solves groups of
  ``group_size`` partitions independently, then merges the groups pairwise.

Raise ``beam_width`` or ``max_per_group`` for more solutions.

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
``program_factory`` is required and selects the per-partition program class.
The ensemble passes its remaining keyword arguments to every partition's
program, so give the arguments that class takes; for QAOA,
``cost_scale_fn=compute_cost_scale`` scales each partition's cost angle
separately.

The examples share one BQM and setup; only program-specific problem and
ensemble arguments change:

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

The hybrid ``decomposer`` and optional ``composer`` are configured on
:class:`~divi.qprog.problems.BinaryOptimizationProblem` (how the large BQM is split
and stitched back together; ``composer`` defaults to ``hybrid.SplatComposer``).
The helper only groups
the usual ensemble calls; for progress output, circuit batching, and Ctrl+C
behaviour, see :doc:`../execution_workflows/program_ensembles`.

Custom Partition Programs
^^^^^^^^^^^^^^^^^^^^^^^^^

This applies to every partitioned problem, not only QUBOs. ``program_factory``
can be any callable returning a new program that samples solutions
(:class:`~divi.qprog.mixins.SolutionSamplingMixin`), such as a subclass or a
function that prepares each partition's program. The ensemble calls it with
each partition's ``problem`` together with ``seed``, ``optimizer``,
``early_stopping`` and ``backend``:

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

A custom program must meet the contract aggregation relies on:

- **Decoded candidates** follow the partition's own variable order, with slack
  and ancilla qubits already dropped, as the problem's ``decode_fn`` produces
  them from an assignment.
- **Feasibility.** When the problem's ``candidate_feasibility`` is not
  ``"ignore"``, aggregation passes it as ``feasibility`` to each program's
  ``get_top_solutions``, so that method must accept it.
- **Determinism.** The factory is called again when a checkpoint is restored,
  so it must build the same programs for the same partitions.

Structure-Aware Partitioning (Community Decomposer)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instead of the hybrid ``EnergyImpactDecomposer``, pass a
:class:`~divi.qprog.problems.CommunityDecomposer` — a drop-in ``hybrid``
decomposer that splits the QUBO by the *community structure* of its interaction
graph: it separates the graph's connected components, then clusters each one
within the size budget by the chosen ``method``.

It is configured with a :class:`~divi.qprog.problems.QUBOPartitioningConfig`:

- ``max_n_variables_per_cluster`` — the maximum number of variables in any
  partition (the per-partition qubit budget), analogous to
  ``EnergyImpactDecomposer(size=...)``.
- ``minimum_n_clusters`` — a floor on the number of partitions produced. At least
  one of ``max_n_variables_per_cluster`` / ``minimum_n_clusters`` must be given.
- ``method`` — ``"modularity"`` (default: Louvain community detection) or
  ``"spectral"`` (signed multi-view spectral clustering, which respects
  coupling signs).
- ``seed`` — seed for the clustering step.

``local_search=True`` is a :class:`~divi.qprog.problems.BinaryOptimizationProblem`
option (not part of the decomposer): it adds a greedy single-bit-flip polish of each
aggregated solution and works with any decomposer, including
``EnergyImpactDecomposer``.

A partition without couplings gets no quantum program; each of its variables
takes the value that minimises the QUBO given the rest of the aggregated
solution.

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
