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
:class:`~divi.qprog.problems.BinaryOptimizationProblem` (QUBO/HUBO), routing
problems (:class:`~divi.qprog.problems.TSPProblem`,
:class:`~divi.qprog.problems.CVRPProblem`), and
:class:`~divi.qprog.problems.MaxWeightMatchingProblem` — all described in the
sections below.

Custom problems must provide ``cost_hamiltonian``, the objective operator with
any constant as an identity term, and ``decode_fn``, which maps a
decision-variable assignment to a domain solution. Optional hooks customise
the mixer, initial state, feasibility, repair, and partitioned aggregation.
The cost Hamiltonian
is a :class:`~qiskit.quantum_info.SparsePauliOp`; two helpers cover common
inputs:

* :func:`~divi.hamiltonians.to_spo` accepts a PennyLane operator, an existing
  sparse Pauli operator, or ``{pauli_string: coefficient}``. The leftmost
  character is qubit 0.
* :func:`~divi.hamiltonians.qubo_to_spo` accepts a QUBO/HUBO mapping, matrix,
  or :class:`~dimod.binary.BinaryQuadraticModel`. It folds the offset into an identity
  term; use :func:`~divi.hamiltonians.qubo_to_ising` when you also need decoder
  or encoding metadata.

.. code-block:: python

   from divi.hamiltonians import to_spo, qubo_to_spo

   cost_from_dict = to_spo({"XI": 1.0, "IZ": 0.5})
   cost_from_qubo = qubo_to_spo({(0,): -1.0, (1,): -1.0, (0, 1): 2.0})

Builders for ``mixer_hamiltonian`` include
:func:`~divi.hamiltonians.x_mixer`, :func:`~divi.hamiltonians.xy_mixer`,
:func:`~divi.hamiltonians.bit_flip_mixer`, and
:func:`~divi.hamiltonians.edge_driver`.

Override ``is_feasible``, ``compute_energy``, or
``repair_infeasible_bitstring`` as needed for feasibility-aware
post-processing. These hooks and ``decode_fn`` take assignments: by default
the measured bitstring itself, or what ``extract_assignments`` returns when the
circuit has qubits that are not decision variables. To build the mixer layer
from gates instead of a Hamiltonian, override ``apply_mixer``, and ``mixer_parameter_frequency`` if the gates
overstate the mixer angle's frequencies. See the base-class API for the full
contract.

Single-Instance QAOA
--------------------

QAOA takes a :class:`~divi.qprog.problems.QAOAProblem`; its main circuit knobs
are ``initial_state`` and ``n_layers``.

Pass an :class:`~divi.qprog.initial_states.InitialState` subclass for ``initial_state``.
Built-in options include :class:`~divi.qprog.initial_states.ZerosState`,
:class:`~divi.qprog.initial_states.OnesState`, :class:`~divi.qprog.initial_states.SuperpositionState`,
:class:`~divi.qprog.initial_states.CustomPerQubitState`\ ``("01+-")``,
:class:`~divi.qprog.initial_states.WState`\ ``(block_size, n_blocks)`` (one-hot encodings), and
:class:`~divi.qprog.initial_states.DickeState`\ ``(hamming_weight, n_qubits=None)``
(a uniform superposition over bitstrings with exactly ``hamming_weight`` ones).
When ``initial_state`` is omitted, QAOA uses the problem's
``recommended_initial_state``: a problem-specific default for graph problems and
for portfolio selection with ``use_constrained_mixer=True``,
:class:`~divi.qprog.initial_states.SuperpositionState` for other QUBO/HUBO problems.

QAOA always uses the problem's mixer, whatever the initial state. The
constrained mixers of :class:`~divi.qprog.problems.MaxIndependentSetProblem`,
:class:`~divi.qprog.problems.MinVertexCoverProblem` and
:class:`~divi.qprog.problems.MaxCliqueProblem` are applied as one ``Rx`` per
node, controlled on the nodes its constraint couples it to; assigning ``QAOA.mixer_hamiltonian`` replaces
the problem's mixer. A :class:`~divi.qprog.initial_states.WState` or
:class:`~divi.qprog.initial_states.DickeState` keeps its one-hot or fixed-weight
subspace only if that mixer conserves it, e.g. an
:func:`~divi.hamiltonians.xy_mixer`.

**Initial parameters:** ``run(initial_params=...)`` warm-starts QAOA; see
:ref:`variational-run-controls` in :doc:`../execution_workflows/core_concepts`.
Each parameter set holds ``2 * n_layers`` values, a ``(gamma, beta)`` pair per
layer.

**Cost angle units:** the cost layer applies ``gamma / cost_scale`` to the cost
Hamiltonian; :attr:`~divi.qprog.algorithms.QAOA.cost_scale` is ``1`` by default.
QAOA warns when it expects the optimal ``gamma`` outside the random starting
angles. Pass :func:`~divi.hamiltonians.compute_cost_scale` as ``cost_scale_fn``
to make ``gamma`` independent of the units of the coefficients; each program,
and each partition of an ensemble, gets its own scale:

.. skip: next

.. code-block:: python

   from divi.hamiltonians import compute_cost_scale

   qaoa = QAOA(problem, n_layers=2, cost_scale_fn=compute_cost_scale, ...)

Losses stay in the problem's units. Multiply an angle on the Hamiltonian
itself, such as a characterisation report's, by ``cost_scale`` before use.
``beta`` is not scaled.

The layers are ``exp(-i · gamma / cost_scale · H)`` and ``exp(-i · beta · H_M)``,
and QAOA minimises ``H``. For an objective ``C`` to maximise, such as a cut,
``H`` is ``-C`` up to a constant, so angles published for ``exp(-i · gamma · C)``
transfer as ``(-gamma * cost_scale, beta)``.

Trotterization Strategies
-------------------------

The default :class:`~divi.hamiltonians.trotterization.ExactTrotterization` applies every cost
term. :class:`~divi.hamiltonians.trotterization.QDrift` samples terms.

QDrift controls:

- **keep_fraction**: Deterministically keep the top fraction of terms by coefficient magnitude
- **sampling_budget**: Number of terms to sample from the remaining Hamiltonian
- **n_hamiltonians_per_iteration**: Multiple samples per cost evaluation; losses are averaged
- **sampling_strategy**: ``"uniform"``, ``"weighted"`` (by coefficient magnitude), or a mapping from Pauli label to sampling probability covering exactly the terms left to sample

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
   ``get_top_solutions`` are stochastic. The ``QDrift`` seed fixes the sampled
   terms; a repeatable run also needs the backend seed (see
   :ref:`reproducibility`). ``run()`` and a later ``sample_solution()`` still use
   different samples.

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
       the edges between them. An edge without a weight counts ``1``, a negative weight penalises cutting
       that edge, and self-loops are ignored. ``best_loss`` is minus the expected cut
       weight, and a decoded solution lists the nodes on one side of the cut.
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
``use_constrained_mixer`` (default ``True``), which selects the problem's constrained
mixer and initial state. ``False`` uses the X mixer with penalty terms instead.
``MaxCutProblem`` and ``MaxWeightCycleProblem`` ignore the flag;
``MaxWeightCycleProblem`` always uses the X mixer, with its log-weight loss plus
flow penalties weighted so that the ground state is a valid cycle selection.

The first three also implement ``is_feasible`` and ``compute_energy``, so
``get_top_solutions(feasibility="filter")`` returns only feasible node sets.
``MaxCutProblem.compute_energy`` is minus the cut weight, so on MaxCut
``feasibility="filter"`` (or ``"repair"``) ranks every sample by cut weight, largest cut first.
On ``MaxWeightCycleProblem``, ``"filter"`` keeps samples whose edges form
node-disjoint cycles (the empty selection included) and ranks them by minus
their summed log-weights; it has no repair, so ``"repair"`` behaves like
``"filter"``. Its decoded solutions are edge indices into ``problem.metadata``.

Each problem takes a ``networkx`` or ``rustworkx`` graph. A ``rustworkx`` node is
identified by its node index: qubit ``i`` is the ``i``-th index in ascending
order, and wire labels and solutions report indices, not node payloads. Read a
node's payload with ``graph[index]``.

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

Divi's QAOA solver can also handle Quadratic Unconstrained Binary Optimisation (QUBO) problems. Divi currently supports three ways to build a :class:`~divi.qprog.problems.BinaryOptimizationProblem`:

1. **NumPy array** — pass a :class:`numpy.ndarray` or a :mod:`scipy.sparse` matrix directly
2. **Dimod BQM** — use ``dimod`` to construct a :class:`~dimod.binary.BinaryQuadraticModel`
   with ``vartype=BINARY`` (a ``SPIN`` model raises ``ValueError``)
3. **Nested list** — pass a Python list (converted to a NumPy array internally)

Problems are minimised; negate an objective to maximise it. For matrix and
nested-list inputs, the solution is a binary :class:`numpy.ndarray`. A labelled
BQM preserves its labels and returns a mapping.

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

Pass a :class:`~dimod.binary.BinaryQuadraticModel` to the same
``BinaryOptimizationProblem`` constructor. Variable labels are preserved, so a
string-labelled BQM returns a mapping such as ``{"w": 0, "x": 1, "y": 0}``
instead of an array. Evaluate it directly with ``bqm.energy(entry.decoded)``.
Qubits follow the sorted order of the labels, not ``bqm.variables`` order: qubit
0 is the smallest label, and an entry's ``bitstring`` reads in that order.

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
Each becomes the squared penalty :math:`(\sum_i a_i x_i \pm s - b)^2` in the
constraint's own units (missing the bound by :math:`v` costs :math:`v^2`,
measured from the bound rounded inwards to the coefficients' common step), scaled by
``penalty_weight`` and kept apart from the objective for characterisation.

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

Slack encoding, limits and result handling:

* Equality constraints add no qubits. Inequalities add up to eight slack qubits
  :math:`s`, enough for the largest gap to the bound. With integer variable
  labels they follow the decision variables. A constraint that always holds
  adds nothing.
* Integers, decimals up to six places and simple fractions are encoded
  exactly when every value is at most :math:`2^{20}` of their common step.
  Other values, or slack that would need more than eight bits, are
  rounded and a :class:`UserWarning` says so.
* :class:`ValueError` is raised for a bound outside the left-hand side's range,
  an equality bound off the coefficients' common step, rounding that would
  leave a constraint that always holds, or a variable not in the problem.
  Other equality constraints that no assignment meets are not detected.
  Constraints cannot be combined with a ``decomposer``.
* Solutions are assignments of the decision variables:
  ``get_top_solutions`` drops the slack (and ancilla qubits) from
  every sample and merges samples with the same assignment, and
  :meth:`~divi.qprog.problems.BinaryOptimizationProblem.extract_assignments`
  does the same for measured bitstrings.
* :meth:`~divi.qprog.problems.BinaryOptimizationProblem.is_feasible` checks the
  original constraints, and a ``penalty=`` polynomial if one is given (it must
  be zero where allowed, constant term included), and
  :meth:`~divi.qprog.problems.BinaryOptimizationProblem.compute_energy` returns
  the objective without penalties, so ``get_top_solutions(feasibility="filter")``
  on QAOA or PCE returns feasible solutions ranked by objective. A plain
  :class:`~divi.qprog.problems.BinaryOptimizationProblem` has no repair, so
  ``"repair"`` behaves like ``"filter"``.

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

:class:`~divi.qprog.problems.BinaryOptimizationProblem` offers two strategies for converting a HUBO into an Ising Hamiltonian:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Builder
     - Description
   * - ``"native"`` (default)
     - Maps each polynomial term directly to a multi-Z Ising interaction.
       No ancilla qubits are added.
   * - ``"quadratized"``
     - Reduces the polynomial to quadratic form by introducing ancilla qubits
       with a configurable penalty strength (``quadratization_strength``).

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

.. note::

   When variables have non-integer labels, an entry's ``decoded`` is a
   ``dict[variable_name, int]``.  For QUBO matrices (integer-indexed), it is
   a NumPy array.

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

By default ``get_top_solutions`` ranks samples by probability, so the first entry
is the most likely sample, which need not be the lowest-energy one.
``feasibility="filter"`` keeps the feasible samples and ranks them by energy.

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

``penalty_weight`` is the cost of two selected edges sharing a node, as a
multiple of the largest edge weight magnitude, and must exceed 1.

Each positive-weight edge that shares a node with another belongs to exactly
one partition, cutting the lightest shared nodes (``partition_algorithm`` is
``"spectral"``, the default, ``"metis"`` or ``"kernighan_lin"``). Each
partition is solved independently; sampled bitstrings are repaired into
matchings, keeping the heaviest edge at each shared node, and ranked by weight.
Beam search combines the partitions and scores each combination by its weight
after the same repair. Edges that share no node with another positive-weight
edge, or with another edge of their partition, need no qubits and are added to
every combination; non-positive-weight edges are never selected. An invalid
combination is repaired, or dropped with ``get_top_solutions(strict=True)``.
Classical :func:`~rustworkx.max_weight_matching` optionally fills nodes the
result leaves unmatched. ``energy`` is the negated matching weight.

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
       <https://arxiv.org/abs/1812.01041>`_, Eq. 8): sine modes for
       :math:`\gamma`, cosine modes for :math:`\beta`.  The fitted mode
       amplitudes carry over to depth :math:`p+1`.
   * - :attr:`~divi.qprog.algorithms.InterpolationStrategy.CHEBYSHEV`
     - Shifted Chebyshev polynomials :math:`T_j(2t-1)` on the layer grid
       :math:`t_i = i/p` (`arXiv:2504.01694
       <https://arxiv.org/abs/2504.01694>`_, Eq. 7), evaluated on the finer
       grid :math:`i/(p+1)`.

FOURIER and CHEBYSHEV fit at most ``n_basis_terms`` coefficients per angle
sequence (default :math:`\min(p, 5)`) by least squares.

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

The ``max_iterations_per_depth`` parameter can also be a callable
``(depth) -> int``:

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
via :meth:`~divi.qprog.mixins.SolutionSamplingMixin.get_magnetisations`. Wires are indexed by position in the measured
bitstring, slack and ancilla qubits included.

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
