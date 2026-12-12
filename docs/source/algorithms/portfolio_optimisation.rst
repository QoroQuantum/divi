Portfolio Optimisation
======================

Two :class:`~divi.qprog.problems.BinaryOptimizationProblem` subclasses build
long-only, fully invested mean-variance portfolios from expected returns
:math:`\mu` and a covariance matrix :math:`\Sigma`, both in the same period.
``risk_tolerance`` weights expected return against variance.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Class
     - Decision
   * - :class:`~divi.qprog.problems.PortfolioSelectionProblem`
     - Which :math:`K` assets to hold at equal weight (cardinality-constrained).
       One qubit per asset.
   * - :class:`~divi.qprog.problems.PortfolioAllocationProblem`
     - How much of each asset to hold, as multiples of :math:`1/L` with
       :math:`L` = ``n_steps``. ``encoding="log"`` or ``"domain_wall"`` trades
       qubits per asset against grid flexibility.

Extra requirements are :class:`~divi.qprog.problems.LinearConstraint`\ s on
the weights, keyed by asset index, such as a weighted-mean ESG floor or a sector
cap (see :ref:`linear-constraints`).

``get_top_solutions(feasibility="repair")`` on QAOA or PCE returns only feasible
portfolios, ranked by objective, and an empty list when no sample can be
repaired; the default ranks by probability, feasible or not.
``metrics(assignment)`` gives the expected return, volatility and Sharpe ratio
of a feasible assignment, such as an entry's ``bitstring``.

Repair stops as soon as every constraint holds, so a repaired portfolio is
often not locally optimal. ``improve_bitstring(entry.bitstring)`` makes the
best feasible one-unit transfer between assets until none lowers the objective.
Apply it to every repaired entry and keep the lowest energy, since the best
entry before the search is often not the best after it. Compare against
random bitstrings improved the same way, since this search alone often finds
good portfolios.

To run PCE when :math:`K` is well below half the assets, use
:class:`~divi.qprog.algorithms.ProgressivePCE`; samples of
:class:`~divi.qprog.algorithms.PCE` with its default encoding select about half
of the assets (see :doc:`pce`).

With ``use_constrained_mixer=True``,
:class:`~divi.qprog.problems.PortfolioSelectionProblem` gives QAOA a ring XY
mixer and a :class:`~divi.qprog.initial_states.DickeState` that conserve the
number of assets held; leave ``initial_state`` unset to use it.

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.hamiltonians import compute_cost_scale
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
       cost_scale_fn=compute_cost_scale,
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
asset qubits as ``qubits`` of an ``eq_cardinality`` constraint; without them the
service's XY ring also covers the slack qubits.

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
   warm = QAOA(
       problem,
       n_layers=2,
       cost_scale_fn=compute_cost_scale,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   warm.run(
       initial_params=result.qaoa_initial_params(
           layers=2, cost_scale=warm.cost_scale
       )
   )
   print(warm.get_top_solutions(n=1, include_decoded=True, feasibility="repair")[0])

Trading from a Current Portfolio
--------------------------------

To trade from a portfolio that is already held, pass its asset indices as
``current_holdings`` and the cost of buying each asset as ``transaction_cost``.
:class:`~divi.qprog.problems.PortfolioSelectionProblem` adds the cost of every
asset bought to its objective. :class:`~divi.qprog.problems.PortfolioAllocationProblem`
does not take these arguments.

.. code-block:: python

   problem = PortfolioSelectionProblem(
       mu,
       sigma,
       n_holdings=2,
       risk_tolerance=0.5,
       current_holdings=[0, 4],   # held today
       transaction_cost=0.01,     # per asset bought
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
   print(f"Holdings: {best.decoded}, objective with costs: {best.energy:.5f}")

Partitioned Portfolios
----------------------

With a :class:`~divi.qprog.problems.QUBOPartitioningConfig` as ``config``,
:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` clusters the assets by
covariance and solves each cluster as its own portfolio problem with a share of
the budget. Covariance between clusters, and any extra constraints, count only
when the clusters' solutions are combined;
:meth:`~divi.qprog.ensembles.PartitioningProgramEnsemble.aggregate_results`
repairs and improves the combined portfolio.
:class:`~divi.qprog.problems.PortfolioAllocationProblem` needs
``encoding="domain_wall"`` for partitioning, and ``max_n_variables_per_cluster``
counts assets, not qubits.

.. code-block:: python

   import numpy as np

   from divi.backends import MaestroSimulator
   from divi.hamiltonians import compute_cost_scale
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
       cost_scale_fn=compute_cost_scale,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(),
   )
   ensemble.run()
   bitstring, prob, holdings, objective = ensemble.aggregate_results()
   print(f"Holdings: {holdings}, objective: {objective:.5f}, probability: {prob:.3g}")
