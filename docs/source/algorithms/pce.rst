Pauli Correlation Encoding (PCE)
================================

Pauli Correlation Encoding encodes QUBO and HUBO problems on fewer qubits than QAOA's one per variable by mapping each binary variable to a Pauli correlator. :class:`~divi.qprog.algorithms.ProgressivePCE` adds a continuation scheme that drives the relaxed variables to binary values.

:class:`~divi.qprog.algorithms.PCE` takes a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` (see
:doc:`combinatorial_optimisation_qaoa`); ``encoding`` chooses the Pauli strings:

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

The parity encodings do not suit problems whose solutions set only a few
variables to 1, such as picking :math:`K` assets out of many. Each sample holds
the parities of a single basis state. At the default qubit count, about half of
its variables are 1, and from around 50 variables up never fewer than about a
third, whatever the circuit parameters. With 280 variables, every ``DenseEncoding`` sample sets at least 127
of them, and training cannot bring that down to a cardinality constraint of 21.
``feasibility="repair"`` still returns feasible solutions, but the repair is then
doing the work. Signs of expectation values do not have this limit, so use
:class:`~divi.qprog.algorithms.ProgressivePCE`, whose default encoding is
multi-basis. With :class:`~divi.qprog.algorithms.PCE` at a fixed ``alpha``, the
rounded multi-basis assignment can still miss the cardinality.

``objective`` selects what is minimised during optimisation:

- :class:`~divi.qprog.algorithms.SoftObjective` (the default) evaluates the
  problem on a smooth relaxation of each variable's expectation value,
  :math:`x_i = (1 + \tanh(\alpha \langle P_i \rangle)) / 2`. A larger ``alpha``
  pushes the variables towards 0 and 1, and the gradient vanishes where the
  :math:`\tanh` saturates. The relaxation
  (:meth:`~divi.qprog.problems.BinaryOptimizationProblem.relaxed_energy`) is the
  multilinear extension of the objective and any ``penalty``, plus the exact
  square of each :class:`~divi.qprog.problems.LinearConstraint`'s violation.
  Without an explicit ``objective``, a multi-basis encoding on *q* qubits uses
  ``SoftObjective(alpha=1.5 * q ** (k // 2))``, the scaling reported by
  Sciorilli et al. [#sciorilli2025]_; the regularisation term of their loss is
  not included.
- :class:`~divi.qprog.algorithms.CVaRObjective` minimises the mean energy of the
  lowest ``fraction`` of sampled bitstrings. It needs a sampling backend and a
  parity encoding, and has no gradient, so it needs a gradient-free optimizer.

Gradient-based optimizers receive the gradient of the soft objective. The
variables' derivatives come from adjoint differentiation on a Maestro
statevector and from the parameter-shift rule elsewhere; the gradient is exact
on a backend that computes expectation values and carries shot noise on a
sampling backend.
:class:`~divi.qprog.optimizers.QNGOptimizer`'s default pullback metric weights
each variable by the objective's local slope. With an expectation-valued
objective, PCE reports its loss's shot-noise variance, so
:class:`~divi.qprog.optimizers.QUIVEROptimizer` adapts its shots.
:class:`~divi.qprog.optimizers.RosalinOptimizer` cannot drive PCE, whose loss is
not linear in the variables' expectation values, and neither can drive an
objective that scores samples.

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
       n=1, include_decoded=True, feasibility="filter"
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
   print(f"Solution: {pce.get_top_solutions(n=1, feasibility='filter')[0]}")

Progressive Binarisation
------------------------

A small ``alpha`` keeps the relaxed variables away from 0 and 1 unless
:math:`|\langle P_i \rangle|` is close to 1; a large one saturates the
:math:`\tanh`, where the gradient vanishes. :class:`~divi.qprog.algorithms.ProgressivePCE` implements the
continuation scheme of Padín-Martínez et al. [#padinmartinez2026]_. Each step
trains :class:`~divi.qprog.algorithms.SoftObjective`, warm-started from the
previous step, then raises ``alpha`` so the unbinarised variable closest to
``threshold`` reaches it, where a variable's binarisation is
:math:`b_i = |\tanh(\alpha \langle P_i \rangle)|`. The run stops when every
:math:`b_i` reaches ``threshold``, after ``max_steps``, or, with a warning,
past ``max_alpha``.

The encoding defaults to ``MultiBasisEncoding(order=2)``.
``max_iterations_per_step`` takes an
integer or a callable ``(step) -> int``.

The result is the last step. If that step's sign-rounded assignment breaks a
:class:`~divi.qprog.problems.LinearConstraint`, it is instead the earlier step
with the lowest-energy feasible assignment. With ``max_restarts``, a run with
no feasible step restarts from ``initial_alpha`` and fresh parameters. Neither
rule is in the paper; they cover runs whose last step's rounded assignment
breaks a constraint. :attr:`~divi.qprog.algorithms.ProgressivePCE.result_step` names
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

References
----------

.. [#sciorilli2025] Sciorilli, M., Borges, L., Patti, T. L., García-Martín, D., Camilo, G., Anandkumar, A., & Aolita, L. (2025). Towards large-scale quantum optimization solvers with few qubits. *Nature Communications*, 16, 476.

.. [#padinmartinez2026] Padín-Martínez, J., Soloviev, V. P., Borrallo-Rentero, A., Rodríguez-Otero, A., Alfonso-Rodríguez, R., & Krompiec, M. (2026). Progressive Binarization - Pauli Correlation Encoding: a Continuation Method for Constrained Optimization. `arXiv:2602.17479 <https://arxiv.org/abs/2602.17479>`_.
