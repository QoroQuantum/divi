Combinatorial Optimisation with QAOA and PCE
============================================

Divi provides several routes from a graph, QUBO, or HUBO to a binary solution.

.. list-table:: Workflows
   :header-rows: 1
   :widths: 30 70

   * - Workflow
     - Behaviour
   * - :class:`~divi.qprog.algorithms.QAOA`
     - Standard cost/mixer construction; uses roughly one qubit per binary
       variable.
   * - :class:`~divi.qprog.algorithms.PCE`
     - Encodes the variables of a QUBO or HUBO as Pauli correlations, using
       logarithmic or square-root qubit scaling.
   * - :class:`~divi.qprog.algorithms.ProgressivePCE`
     - Runs PCE at a growing binarisation parameter, warm-starting each step,
       until every variable is binarised.
   * - :class:`~divi.qprog.algorithms.IterativeQAOA`
     - Increases QAOA depth gradually and warm-starts each depth; runs several
       optimisations.
   * - :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble`
     - Decomposes the full problem into independently executable sub-problems.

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
any constant as an identity term, and ``decode_fn``, which maps a measured
bitstring to a domain solution. Optional hooks customise the mixer, initial
state, feasibility, repair, and partitioned aggregation. The cost Hamiltonian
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
post-processing. To build the mixer layer from gates instead of a Hamiltonian,
override ``apply_mixer``, and ``mixer_parameter_frequency`` if the gates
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
:class:`~divi.qprog.problems.MaxCliqueProblem` are applied as one
multi-controlled ``Rx`` per node, so their cost grows with each node's degree
rather than exponentially in it; assigning ``QAOA.mixer_hamiltonian`` replaces
the problem's mixer. A :class:`~divi.qprog.initial_states.WState` or
:class:`~divi.qprog.initial_states.DickeState` keeps its one-hot or fixed-weight
subspace only if that mixer conserves it, e.g. an
:func:`~divi.hamiltonians.xy_mixer`.

**Initial parameters:** Pass ``initial_params`` to ``run()`` to warm-start from
known parameters or continue from another run. See
:ref:`variational-run-controls` for the shared run controls.

.. _qaoa-precompiled-circuits:

Pre-Compiled Circuits
---------------------

A QAOA circuit compiled outside Divi — routed for a device, lowered to its
native gates, or carrying ancilla qubits — can replace the built-in ansatz.
Pass it as ``circuit`` and describe it with two arguments:

* ``circuit_parameters`` lists the circuit's parameters in the order of a
  parameter set — per layer, cost angle then mixer angle. It is required,
  because a circuit does not say which of its parameters plays which role.
  ``n_layers`` follows from its length.
* ``wire_map`` gives the circuit qubit that holds each problem variable, in the
  problem's variable order. Circuit qubits it leaves out are ancillas and are
  dropped from every result. Omit it when the circuit is exactly as wide as
  the problem and variable ``k`` sits on qubit ``k``.

The problem still supplies the cost Hamiltonian and decodes solutions, and
results come back over the problem's variables, so optimisation, sampling,
error mitigation and partitioning ensembles work as they do for the built-in
ansatz. ``initial_state``, ``trotterization_strategy`` and
``mixer_hamiltonian`` do not apply, since the circuit already fixes the ansatz.

.. code-block:: python

   import networkx as nx
   from qiskit import QuantumCircuit
   from qiskit.circuit import Parameter
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxCutProblem

   problem = MaxCutProblem(nx.path_graph(3))

   # Variables 0, 1, 2 sit on circuit qubits 2, 0, 3; qubit 1 is an ancilla.
   wire_map = (2, 0, 3)
   gamma, beta = Parameter("gamma"), Parameter("beta")

   circuit = QuantumCircuit(4)
   circuit.h(wire_map)
   for u, v in problem.graph.edges:
       circuit.rzz(gamma, wire_map[u], wire_map[v])
   circuit.rx(2 * beta, wire_map)

   program = QAOA(
       problem,
       circuit=circuit,
       circuit_parameters=[gamma, beta],
       wire_map=wire_map,
       backend=MaestroSimulator(shots=5000),
   )

   # No optimizer was given, so score and sample angles found elsewhere.
   print(f"Expected cost: {program.evaluate_cost([0.4, 0.3]):.3f}")
   program.sample_solution([0.4, 0.3])
   print(f"Most probable assignment: {program.solution_bitstring}")

A program built without an ``optimizer`` cannot ``run()``, but
:meth:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm.evaluate_cost`
scores any parameter set and ``sample_solution`` samples it. Pass an optimizer
to train the compiled circuit exactly as you would the built-in one.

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
   ``get_top_solutions`` are stochastic. A seed makes runs reproducible, but
   ``run()`` and a later ``sample_solution()`` still use different samples.

For a full comparison of Exact Trotterization vs QDrift (including circuit depth and
count), see the `qaoa_qdrift.py
<https://github.com/QoroQuantum/divi/blob/main/tutorials/optimization/qaoa_qdrift.py>`_
tutorial.

Graph Problems
--------------

Built-in graph problems include:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Problem class
     - Description
   * - :class:`~divi.qprog.problems.MaxCutProblem`\ ``(graph)``
     - Divides a graph into two subsets to maximise the total weight of the edges between
       them. An edge without a weight counts ``1``, a negative weight penalises cutting
       that edge, and self-loops are ignored.
   * - :class:`~divi.qprog.problems.MaxCliqueProblem`\ ``(graph)``
     - Finds the largest complete subgraph where every node is connected to every other.
   * - :class:`~divi.qprog.problems.MaxIndependentSetProblem`\ ``(graph)``
     - Finds the largest set of vertices with no edges between them.
   * - :class:`~divi.qprog.problems.MinVertexCoverProblem`\ ``(graph)``
     - Finds the smallest set of vertices such that every edge is incident to at least one selected vertex.
   * - :class:`~divi.qprog.problems.MaxWeightCycleProblem`\ ``(graph)``
     - Identifies a cycle with the maximum total edge weight in a weighted graph.
   * - :class:`~divi.qprog.problems.MaxWeightMatchingProblem`\ ``(graph)``
     - Finds a set of edges with maximum total weight where no two edges share a node.

``MaxCliqueProblem``, ``MaxIndependentSetProblem``, ``MinVertexCoverProblem`` and
``MaxWeightCycleProblem`` take ``use_constrained_mixer`` (default ``True``),
which selects the problem's constrained mixer and initial state. ``False`` uses
the X mixer with penalty terms instead. ``MaxCutProblem`` ignores the flag.

The first three also implement ``is_feasible`` and ``compute_energy``, so
``get_top_solutions(feasibility="filter")`` returns only feasible node sets.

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

   print(f"Quantum Solution: {set(qaoa_problem.solution)}")
   print(f"Total circuits: {qaoa_problem.total_circuit_count}")

   # Get top-N solutions by probability
   top_solutions = qaoa_problem.get_top_solutions(n=5, include_decoded=True)
   print("\nTop 5 solutions by probability:")
   for i, sol in enumerate(top_solutions, 1):
       print(f"{i}. Nodes: {sol.decoded} (probability: {sol.prob:.2%})")

QUBO Problems
-------------

Divi's QAOA solver can also handle Quadratic Unconstrained Binary Optimisation (QUBO) problems. Divi currently supports three ways to build a :class:`~divi.qprog.problems.BinaryOptimizationProblem`:

1. **NumPy array** — pass a :class:`numpy.ndarray` or a :mod:`scipy.sparse` matrix directly
2. **Dimod BQM** — use ``dimod`` to construct a :class:`~dimod.binary.BinaryQuadraticModel`
3. **Nested list** — pass a Python list (converted to a NumPy array internally)

For matrix and nested-list inputs, the solution is a binary
:class:`numpy.ndarray`. A labelled BQM preserves its labels and returns a mapping.

NumPy Array-based Input
^^^^^^^^^^^^^^^^^^^^^^^

.. dashboard-example: qubo-numpy

.. code-block:: python

   import numpy as np
   import dimod
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import BinaryOptimizationProblem
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

   # Generate a random QUBO
   bqm = dimod.generators.randint(5, vartype="BINARY", low=-10, high=10, seed=1997)
   qubo_array = bqm.to_numpy_matrix()

   qaoa_problem = QAOA(
       BinaryOptimizationProblem(qubo_array),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   qaoa_problem.run()

   print(f"Solution: {qaoa_problem.solution}")
   print(f"Best loss: {qaoa_problem.best_loss}")

   # Get top-N solutions by probability
   top_solutions = qaoa_problem.get_top_solutions(n=5)
   print("\nTop 5 solutions by probability:")
   for i, sol in enumerate(top_solutions, 1):
       solution_array = np.array([int(bit) for bit in sol.bitstring])
       energy = bqm.energy({var: int(val) for var, val in zip(bqm.variables, solution_array)})
       print(f"{i}. {sol.bitstring}: {sol.prob:.2%} (energy: {energy:.4f})")

BinaryQuadraticModel Input
^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass a :class:`~dimod.binary.BinaryQuadraticModel` to the same
``BinaryOptimizationProblem`` constructor. Variable labels are preserved, so a
string-labelled BQM returns a mapping such as ``{"w": 0, "x": 1, "y": 0}``
instead of an array. Evaluate it directly with ``bqm.energy(qaoa.solution)``.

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

   print(f"Solution: {qaoa.solution}")
   print(f"BQM energy: {bqm.energy(qaoa.solution)}")

.. _linear-constraints:

Linear Constraints
^^^^^^^^^^^^^^^^^^

Pass :class:`~divi.qprog.problems.LinearConstraint` objects through
``constraints=`` to add constraints :math:`\sum_i a_i x_i \;(=, \le, \ge)\; b`.
Each becomes the squared penalty :math:`(\sum_i a_i x_i \pm s - b)^2` in the
constraint's own units (missing the bound by :math:`v` costs :math:`v^2`,
measured from the bound rounded inwards to the coefficients' common step), scaled by
``penalty_weight`` and kept apart from the objective for characterisation.
Problems are minimised; negate an objective to maximise it.

* Equality constraints add no qubits. Inequalities add up to eight slack qubits
  :math:`s`, enough for the largest gap to the bound; ``decode_fn`` drops
  them. With integer variable labels they follow the decision variables. A
  constraint that always holds adds nothing.
* Integers, decimals up to six places and simple fractions are encoded
  exactly when every value is at most :math:`2^{20}` of their common step.
  Other values, or slack that would need more than eight bits, are
  rounded and a :class:`UserWarning` says so.
* :class:`ValueError` is raised for a bound outside the left-hand side's range,
  an equality bound off the coefficients' common step, rounding that would
  leave a constraint that always holds, or a variable not in the problem.
  Other equality constraints that no assignment meets are not detected.
  Constraints cannot be combined with a ``decomposer``.
* :meth:`~divi.qprog.problems.BinaryOptimizationProblem.is_feasible` checks the
  original constraints and
  :meth:`~divi.qprog.problems.BinaryOptimizationProblem.compute_energy` returns
  the objective without penalties, so ``get_top_solutions(feasibility="filter")``
  on QAOA or PCE returns feasible samples ranked by objective, merging samples
  that differ only in slack. A plain
  :class:`~divi.qprog.problems.BinaryOptimizationProblem` has no repair, so
  ``"repair"`` behaves like ``"filter"``.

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
   print(problem.is_feasible("011" + "000"))        # True: 1 + 2 <= 4

Pauli Correlation Encoding (PCE)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~divi.qprog.algorithms.PCE` solves the same
:class:`~divi.qprog.problems.BinaryOptimizationProblem` on fewer qubits by
mapping each variable to a Pauli string. ``encoding`` chooses the strings:

- :class:`~divi.qprog.algorithms.DenseEncoding` (the default): variable *i* is
  the Z-parity of the qubits set in the binary form of :math:`i + 1`, so *N*
  variables need :math:`\lceil\log_2(N + 1)\rceil` qubits.
- :class:`~divi.qprog.algorithms.PolyEncoding`: each variable is the Z-parity of
  one or two qubits, on the smallest *q* with :math:`q(q + 1)/2 \geq N`.
- :class:`~divi.qprog.algorithms.MultiBasisEncoding`: each variable is an
  ``order``-body correlator :math:`X^{\otimes k}`, :math:`Y^{\otimes k}` or
  :math:`Z^{\otimes k}`, so *q* qubits hold :math:`3\binom{q}{k}` variables
  [#sciorilli2025]_.

Every encoding takes an ``n_qubits`` override above its minimum. The parity
encodings decode each sampled bitstring to an assignment, so
:meth:`~divi.qprog.algorithms.PCE.get_top_solutions` ranks a distribution of
candidates. A multi-basis encoding's strings do not commute, so no bitstring
decodes; each variable is read as the sign of its expectation value instead,
:math:`x_i = [\langle P_i \rangle > 0]`, and ``get_top_solutions`` returns that
single assignment. The sign rounds the trained relaxation, so that assignment's
energy can differ from the optimised soft loss. On a sampling backend a multi-basis evaluation measures up
to three circuits, one per Pauli letter, where the parity encodings measure one.

``objective`` selects what is minimised during optimisation, and each objective
carries its own setting. :class:`~divi.qprog.algorithms.SoftObjective` (the
default) evaluates the problem on a smooth relaxation of each variable's
expectation value, :math:`x_i = (1 + \tanh(\alpha \langle P_i \rangle)) / 2`; a
larger ``alpha`` pushes the variables towards 0 and 1 at the cost of a flatter
landscape. The relaxation
(:meth:`~divi.qprog.problems.BinaryOptimizationProblem.relaxed_energy`) is
the multilinear extension of the objective and any ``penalty``, plus the exact
square of each :class:`~divi.qprog.problems.LinearConstraint`'s violation. Without an explicit ``objective``, a multi-basis encoding on *q*
qubits uses ``SoftObjective(alpha=1.5 * q ** (k // 2))``, the scaling reported
by Sciorilli et al. [#sciorilli2025]_; the regularisation term of their loss is
not included. :class:`~divi.qprog.algorithms.CVaRObjective` minimises the mean
energy of the lowest ``fraction`` of sampled bitstrings; it needs a sampling
backend and a parity encoding.

Gradient-based optimizers receive the gradient of the soft objective: the
derivatives of the variables' expectations, chained through the relaxation. The
derivatives come from adjoint differentiation on a Maestro statevector and from
the parameter-shift rule elsewhere. The gradient is exact on a backend that
computes expectation values and carries the shot noise of the measured
expectations on a sampling backend.
:class:`~divi.qprog.optimizers.QNGOptimizer`'s default pullback metric weights
each variable by the objective's local slope.
:class:`~divi.qprog.algorithms.CVaRObjective` has no gradient, so it
needs a gradient-free optimizer, and shot-adaptive optimizers
(:class:`~divi.qprog.optimizers.RosalinOptimizer`, and
:class:`~divi.qprog.optimizers.QUIVEROptimizer` with adaptive shots) cannot
drive PCE, whose loss has no shot-noise variance of its own.

.. dashboard-example: pce

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import PCE, DenseEncoding, SoftObjective
   from divi.qprog.optimizers import MonteCarloOptimizer
   from divi.qprog.problems import BinaryOptimizationProblem

   qubo = np.array([[-1.0, 2.0], [0.0, 1.0]])
   pce = PCE(
       problem=BinaryOptimizationProblem(qubo),
       encoding=DenseEncoding(),
       objective=SoftObjective(alpha=2.0),
       n_layers=2,
       optimizer=MonteCarloOptimizer(population_size=8),
       max_iterations=5,
       backend=MaestroSimulator(shots=2000),
       seed=42,
   )
   pce.run()

   best = pce.get_top_solutions(
       n=1, include_decoded=True, sort_by="energy"
   )[0]
   print(f"Best solution: {best.decoded} (energy={best.energy})")
   print(f"Qubits: {pce.n_qubits} for {pce.n_vars} variables")

:class:`~divi.qprog.algorithms.BrickworkAnsatz` is the circuit of Sciorilli et
al. [#sciorilli2025]_: X, Y and Z rotation layers, each followed by an ``RXX``
brick on alternating neighbour pairs.

With :class:`~divi.qprog.algorithms.MultiBasisEncoding`, a gradient-based
optimizer can train on the exact gradient:

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import PCE, MultiBasisEncoding
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import BinaryOptimizationProblem

   qubo = np.array(
       [[-1.0, 2.0, 0.0, 0.5], [0.0, 1.0, -1.5, 0.0], [0.0, 0.0, -0.5, 1.0], [0.0, 0.0, 0.0, 0.3]]
   )
   pce = PCE(
       problem=BinaryOptimizationProblem(qubo),
       encoding=MultiBasisEncoding(order=2),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
       max_iterations=20,
       backend=MaestroSimulator(),
       seed=42,
   )
   pce.run()

   print(f"Qubits: {pce.n_qubits} for {pce.n_vars} variables")
   print(f"Solution: {pce.get_top_solutions(n=1, sort_by='energy')[0]}")

Progressive Binarisation
^^^^^^^^^^^^^^^^^^^^^^^^

A small ``alpha`` leaves variables fractional; a large one flattens the
landscape. :class:`~divi.qprog.algorithms.ProgressivePCE` implements the
continuation scheme of Padín-Martínez et al. [#padinmartinez2026]_. Each step
trains :class:`~divi.qprog.algorithms.SoftObjective`, warm-started from the
previous step, then raises ``alpha`` so the unbinarised variable closest to
``threshold`` reaches it, where a variable's binarisation is
:math:`b_i = |\tanh(\alpha \langle P_i \rangle)|`. The run stops when every
:math:`b_i` reaches ``threshold``, after ``max_steps``, or, with a warning,
past ``max_alpha``.

The encoding defaults to ``MultiBasisEncoding(order=2)``; Z-parity encodings
usually binarise at the first step. ``max_iterations_per_step`` takes an
integer or a callable ``(step) -> int``.

The result is the last step. If that step's sign-rounded assignment breaks a
:class:`~divi.qprog.problems.LinearConstraint`, it is instead the earlier step
with the lowest-energy feasible assignment. With ``max_restarts``, a run with
no feasible step restarts from ``initial_alpha`` and fresh parameters. Neither
rule is in the paper; both target relaxations that park two variables at
complementary fractional values until a large ``alpha`` step breaks the
constraint. :attr:`~divi.qprog.algorithms.ProgressivePCE.result_step` names
the step read out; :attr:`~divi.qprog.algorithms.ProgressivePCE.step_history`
records every step. Checkpoints are written per step under ``step_NN``
subdirectories, and :meth:`~divi.qprog.VariationalQuantumAlgorithm.load_state`
resumes at the step where the run stopped.

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import ProgressivePCE
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import BinaryOptimizationProblem

   qubo = np.triu(np.random.default_rng(3).uniform(-1, 1, (9, 9)))
   progressive = ProgressivePCE(
       BinaryOptimizationProblem(qubo),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
       max_iterations_per_step=20,
       backend=MaestroSimulator(),
       seed=1997,
   )
   progressive.run()

   for entry in progressive.step_history:
       print(
           f"step {entry['step']}: alpha={entry['alpha']:.3g}, "
           f"binarised {entry['binarised_fraction']:.0%}"
       )
   print(f"Solution: {progressive.get_top_solutions(n=1)[0].bitstring}")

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
   print(qaoa.solution)   # e.g. {"a": 1, "b": 0, "c": 1, "d": 1}

.. note::

   When variables have non-integer labels, ``.solution`` returns a
   ``dict[variable_name, int]``.  For QUBO matrices (integer-indexed),
   ``.solution`` remains a NumPy array for backwards compatibility.

Portfolio Optimisation
----------------------

Two :class:`~divi.qprog.problems.BinaryOptimizationProblem` subclasses build
long-only, fully invested mean-variance portfolios from expected returns
:math:`\mu` and a covariance matrix :math:`\Sigma`, both in the same period.
``risk_tolerance`` is the weight :math:`\tau` on
expected return; ``0`` minimises variance alone. It corresponds to
PyPortfolioOpt's ``risk_aversion = 2/τ`` and, for Qiskit Finance's
``PortfolioOptimization`` over :math:`K` assets or :math:`L` units, to
``risk_factor = 1/(Kτ)`` or ``1/(Lτ)``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Class
     - Decision
   * - :class:`~divi.qprog.problems.PortfolioSelectionProblem`
     - Which :math:`K` assets to hold at equal weight :math:`1/K`
       (cardinality-constrained). One qubit per asset. Minimises
       :math:`x^\top\Sigma x/K^2 - \tau\mu^\top x/K` with
       :math:`\sum_i x_i = K`.
   * - :class:`~divi.qprog.problems.PortfolioAllocationProblem`
     - How much of each asset to hold, as multiples of :math:`1/L` with
       :math:`L` = ``n_steps``. Minimises :math:`w^\top\Sigma w - \tau\mu^\top w`
       with :math:`\sum_i w_i = 1`. ``encoding="log"`` uses
       :math:`\log_2(L+1)` qubits per asset and needs :math:`L = 2^b - 1`;
       ``encoding="domain_wall"`` takes any grid at :math:`L` qubits per
       asset (5% steps on three assets need 60 qubits).

Extra requirements are :class:`~divi.qprog.problems.LinearConstraint`\ s on
the weights, keyed by asset index: ``LinearConstraint(esg, ">=", 65)`` sets a
weighted-mean ESG floor of 65, and
``LinearConstraint({i: 1 for i in tech}, "<=", 0.4)`` caps a sector at 40%.
In :class:`~divi.qprog.problems.PortfolioSelectionProblem`, at most :math:`m`
names from a group is ``LinearConstraint({i: 1 for i in group}, "<=", m / K)``.
Each inequality adds slack qubits (see :ref:`linear-constraints`).

``get_top_solutions(feasibility="repair")`` on QAOA or PCE returns only feasible
portfolios, ranked by the objective without penalties, and an empty list when
no sample can be repaired (for example, constraints that cannot hold together);
``.solution`` is the most probable sample, feasible or not.
``metrics(bitstring)`` gives the expected return, volatility and Sharpe ratio
of a feasible bitstring.

Repair is classical: it adds or removes single units until the budget holds,
then makes greedy one-unit transfers between assets until every constraint
holds. Samples that repair to the same portfolio are merged, summing their
probabilities. ``feasibility="filter"`` keeps only samples that were feasible
as measured, and may return an empty list.

With ``use_constrained_mixer=True``,
:class:`~divi.qprog.problems.PortfolioSelectionProblem` gives QAOA a ring XY
mixer on the asset qubits, which conserves their Hamming weight, and a
:class:`~divi.qprog.initial_states.DickeState` of weight :math:`K` on them as the
recommended initial state; leave ``initial_state`` unset to use it. Slack
qubits keep an X mixer, and other constraints are enforced only by their
penalties. The cardinality penalty stays in the
QUBO and is zero on every :math:`K`-asset state, so PCE can take the same
problem. QAOA's cost Hamiltonian leaves it out: from the Dicke state the mixer
never leaves the :math:`K`-asset states, and the penalty would only add
couplings between assets the covariance does not link.

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import QAOA
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import LinearConstraint, PortfolioSelectionProblem

   mu = np.array([0.10, 0.12, 0.08, 0.15, 0.09])
   sigma = np.array(
       [
           [0.040, 0.006, 0.004, 0.010, 0.002],
           [0.006, 0.050, 0.005, 0.012, 0.003],
           [0.004, 0.005, 0.030, 0.006, 0.004],
           [0.010, 0.012, 0.006, 0.090, 0.005],
           [0.002, 0.003, 0.004, 0.005, 0.035],
       ]
   )
   esg = np.array([70.0, 55.0, 80.0, 60.0, 75.0])

   problem = PortfolioSelectionProblem(
       mu,
       sigma,
       n_holdings=2,
       risk_tolerance=0.5,
       constraints=[LinearConstraint(esg, ">=", 65)],   # mean ESG >= 65
       use_constrained_mixer=True,
   )
   qaoa = QAOA(
       problem,
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   qaoa.run()

   best = qaoa.get_top_solutions(n=1, include_decoded=True, feasibility="repair")[0]
   print(f"Holdings: {best.decoded}, objective: {best.energy:.5f}")
   print(problem.metrics(best.bitstring))

To warm-start from
:func:`~divi.backends.characterization.characterize_and_validate`, pass the
asset qubits (the first ``n_assets``) as ``qubits`` of an ``eq_cardinality``
constraint; without them the service's XY ring also covers the slack qubits.

.. skip: next

.. code-block:: python

   from divi.backends import QoroService
   from divi.backends.characterization import (
       CharacterizationOptions,
       characterize_and_validate,
   )

   options = CharacterizationOptions(
       ansatz={"mixer": "xy", "layers": 2},
       constraints=[
           {"type": "eq_cardinality", "bound": 2, "qubits": list(range(len(mu)))}
       ],
   )
   result = characterize_and_validate(
       problem, [best.bitstring], service=QoroService(), options=options
   )
   qaoa.run(initial_params=result.qaoa_initial_params(layers=2))

Partitioned Portfolios
^^^^^^^^^^^^^^^^^^^^^^

With a :class:`~divi.qprog.problems.QUBOPartitioningConfig` as ``config``,
:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` clusters the assets by
covariance and solves each cluster as its own portfolio problem. The budget
(:math:`K` names or :math:`L` units) is split across clusters by their weight in
the problem's continuous relaxation. Covariance between clusters, and any extra
constraints, count only when the clusters' solutions are combined;
:meth:`~divi.qprog.ensembles.PartitioningProgramEnsemble.aggregate_results`
repairs the combined portfolio, improves it by one-unit transfers between
assets, and returns ``(decoded, objective)``.
:class:`~divi.qprog.problems.PortfolioAllocationProblem` needs
``encoding="domain_wall"`` for partitioning. The config's variables are assets:
``max_n_variables_per_cluster`` counts assets, not qubits.

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import QAOA
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import PortfolioSelectionProblem, QUBOPartitioningConfig
   from divi.qprog.ensembles import PartitioningProgramEnsemble

   rng = np.random.default_rng(0)
   mu = rng.uniform(0.05, 0.15, 8)
   # Two sectors of four correlated assets each.
   block = np.full((4, 4), 0.01) + np.eye(4) * 0.03
   sigma = np.kron(np.eye(2), block)

   problem = PortfolioSelectionProblem(
       mu,
       sigma,
       n_holdings=4,
       risk_tolerance=0.5,
       use_constrained_mixer=True,
       config=QUBOPartitioningConfig(max_n_variables_per_cluster=4),
   )
   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=1,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(),
   )
   ensemble.run()
   holdings, objective = ensemble.aggregate_results()
   print(f"Holdings: {holdings}, objective: {objective:.5f}")

Matching Problems
-----------------

Divi supports maximum-weight matching via :class:`~divi.qprog.problems.MaxWeightMatchingProblem`.  Given
a weighted graph, it finds a set of edges that maximises total weight while
ensuring no two selected edges share a node.

It can be used directly with QAOA:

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
   print(f"Matching: {qaoa.solution}")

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
   matching, weight = ensemble.aggregate_results()
   print(f"Matching: {matching}, weight: {weight}")

``penalty_weight`` is the cost of two selected edges sharing a node, as a
multiple of the largest edge weight magnitude, and must exceed 1.

The partitioned workflow groups the edges so that each positive-weight edge
sharing a node with another belongs to exactly one partition, cutting the
lightest of those shared nodes (``partition_algorithm`` is ``"spectral"``, the
default, ``"metis"`` or ``"kernighan_lin"``). Each partition is solved
independently; its
sampled bitstrings are repaired into matchings, keeping the heaviest edge at
each shared node, and ranked by weight. Beam search combines the partitions,
scoring each combination by the weight left after the same repair. Edges no
partition solves, because they share no node with another positive-weight edge
or with another edge of their partition, are added to every combination, and
non-positive edges are never selected. Classical
:func:`~rustworkx.max_weight_matching` optionally fills nodes the result leaves
unmatched.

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
   print(f"Solution:   {iterative.solution}")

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
via :meth:`~divi.qprog.mixins.SolutionSamplingMixin.get_magnetisations`. Wires are indexed by bitstring position, matching
:attr:`~divi.qprog.problems.QAOAProblem.decode_fn`.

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

Graph Partitioning QAOA
-----------------------

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble`
partitions a graph problem configured for partitioning via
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
   quantum_solution, energy = ensemble.aggregate_results()

   print(f"Cut weight: {-energy}")
   print(f"Total circuits executed: {ensemble.total_circuit_count}")

``aggregate_results`` and ``get_top_solutions`` name nodes the same way a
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

QUBO Partitioning (QAOA or PCE)
-------------------------------

.. note::

   Everything in this section — D-Wave's ``EnergyImpactDecomposer`` and
   ``SplatComposer``, Divi's
   :class:`~divi.qprog.problems.CommunityDecomposer`, and the ``decomposer``
   argument itself — comes from the D-Wave ``hybrid`` package, which ships in
   the ``qubo-decompose`` extra:
   ``pip install "qoro-divi[qubo-decompose]"``. Plain QUBO and HUBO
   problems work on the core install — see :ref:`optional-extras`.

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` partitions a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` configured with D-Wave's hybrid decomposer/composer.
``program_factory`` is required and selects the per-partition program class.
The ensemble passes its remaining keyword arguments to every partition's
program, so give the arguments that class takes.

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
   sol_qaoa, energy_qaoa = run_partitioned(ensemble)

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
   sol_pce, energy_pce = run_partitioned(ensemble)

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
   sol_iter, energy_iter = run_partitioned(ensemble)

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

- **Decoded candidates** follow the partition's own variable order, with any
  ancilla qubits already marginalised, as the problem's ``decode_fn`` produces
  them.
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
graph, grouping strongly-coupled variables and cutting weak couplings.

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
   sol_community, energy_community = run_partitioned(ensemble)

Next Steps
----------

- `tutorials/optimization/ <https://github.com/QoroQuantum/divi/tree/main/tutorials/optimization>`_ — QAOA/PCE/partitioning examples: ``qubo_qaoa_vs_pce.py``, ``qaoa_graph_problems.py``, ``qaoa_partitioning.py``, ``qaoa_hubo.py``, ``qaoa_qdrift.py``, ``iterative_qaoa.py``, ``qaoa_portfolio.py``; routing in `tutorials/routing/ <https://github.com/QoroQuantum/divi/tree/main/tutorials/routing>`_ (``ce_qaoa_routing.py``)
- :doc:`routing` — TSP and CVRP with constraint-preserving encodings
- :doc:`../api_reference/qprog/optimizers` — available optimizers and their parameters
- :doc:`../execution_workflows/backends` — simulators and services
- :doc:`../tools/qubo_characterization` — diagnose a QUBO and find
  ``γ`` / ``β`` before running QAOA
- :doc:`../api_reference/qprog/problems` — full :class:`~divi.qprog.problems.QAOAProblem` API

References
----------

.. [#sciorilli2025] Sciorilli, M., Borges, L., Patti, T. L., García-Martín, D., Camilo, G., Anandkumar, A., & Aolita, L. (2025). Towards large-scale quantum optimization solvers with few qubits. *Nature Communications*, 16, 476.

.. [#padinmartinez2026] Padín-Martínez, J., Soloviev, V. P., Borrallo-Rentero, A., Rodríguez-Otero, A., Alfonso-Rodríguez, R., & Krompiec, M. (2026). Progressive Binarization - Pauli Correlation Encoding: a Continuation Method for Constrained Optimization. `arXiv:2602.17479 <https://arxiv.org/abs/2602.17479>`_.
