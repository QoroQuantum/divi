Pauli Correlation Encoding (PCE)
================================

Pauli Correlation Encoding encodes QUBO and HUBO problems on fewer qubits than QAOA's one per variable by mapping each binary variable to a Pauli correlator. :class:`~divi.qprog.algorithms.ProgressivePCE` adds a continuation scheme that drives the relaxed variables to binary values.

:class:`~divi.qprog.algorithms.PCE` takes a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` (see
:doc:`combinatorial_optimisation_qaoa`); ``encoding`` chooses the Pauli strings:

- :class:`~divi.qprog.algorithms.DenseEncoding` (the default): *N* variables
  need :math:`\lceil\log_2(N + 1)\rceil` qubits.
- :class:`~divi.qprog.algorithms.PolyEncoding`: each variable is the Z-parity of
  one or two qubits.
- :class:`~divi.qprog.algorithms.MultiBasisEncoding`: each variable is an
  ``order``-body X, Y or Z correlator [#sciorilli2025]_.

The parity encodings decode each sampled bitstring to an assignment, so
:meth:`~divi.qprog.algorithms.PCE.get_top_solutions` ranks a distribution of
candidates. A multi-basis encoding reads each variable as the sign of its
expectation value instead and returns that single assignment.

The parity encodings do not suit problems whose solutions set only a few
variables to 1, such as picking :math:`K` assets out of many: each sample sets
about half its variables whatever the parameters, so
``feasibility="repair"`` supplies the cardinality, not the circuit. Use
:class:`~divi.qprog.algorithms.ProgressivePCE` with its default multi-basis
encoding instead.

``objective`` selects what is minimised:

- :class:`~divi.qprog.algorithms.SoftObjective` (the default) evaluates the
  problem on a smooth relaxation of each variable's expectation value,
  :math:`x_i = (1 + \tanh(\alpha \langle P_i \rangle)) / 2`. A larger ``alpha``
  pushes the variables towards 0 and 1, and the gradient vanishes where the
  :math:`\tanh` saturates.
- :class:`~divi.qprog.algorithms.CVaRObjective` minimises the mean energy of the
  lowest ``fraction`` of sampled bitstrings. It needs a sampling backend and a
  parity encoding, and has no gradient, so it needs a gradient-free optimizer.

Gradient-based optimizers receive the gradient of the soft objective: exact on a
backend that computes expectation values, shot-noisy on a sampling one.
:class:`~divi.qprog.optimizers.RosalinOptimizer` cannot drive PCE, whose loss is
not linear in the variables' expectation values.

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
al. [#sciorilli2025]_. With :class:`~divi.qprog.algorithms.MultiBasisEncoding`, a gradient-based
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

A small ``alpha`` keeps the relaxed variables away from 0 and 1; a large one
saturates the :math:`\tanh`, where the gradient vanishes.
:class:`~divi.qprog.algorithms.ProgressivePCE` implements the continuation
scheme of Padín-Martínez et al. [#padinmartinez2026]_: each step trains
:class:`~divi.qprog.algorithms.SoftObjective`, warm-started from the previous
step, then raises ``alpha`` until every variable is binarised to ``threshold``.

The result is the last step, or an earlier feasible one when the last breaks a
constraint. See :class:`~divi.qprog.algorithms.ProgressivePCE` for the stopping
rules, restarts and checkpointing;
:attr:`~divi.qprog.algorithms.ProgressivePCE.step_history` records every step.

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
