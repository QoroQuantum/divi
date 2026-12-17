Portfolio Optimisation
======================

Two :class:`~divi.qprog.problems.BinaryOptimizationProblem` subclasses build
long-only, fully invested mean-variance portfolios from expected returns
:math:`\mu` and a covariance matrix :math:`\Sigma`, both in the same period.
``risk_tolerance`` is the weight :math:`\tau` on
expected return; ``0`` minimises variance alone.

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

To port settings from other libraries, ``risk_tolerance`` corresponds to
PyPortfolioOpt's ``risk_aversion = 2/τ`` and, for Qiskit Finance's
``PortfolioOptimization`` over :math:`K` assets or :math:`L` units, to
``risk_factor = 1/(Kτ)`` or ``1/(Lτ)``.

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
the default ``feasibility="ignore"`` ranks by probability, feasible or not.
``metrics(assignment)`` gives the expected return, volatility and Sharpe ratio
of a feasible assignment, such as an entry's ``bitstring``.

Repair is classical: it adds or removes single units until the budget holds,
then makes greedy one-unit transfers between assets until every constraint
holds. Samples that repair to the same portfolio are merged, summing their
probabilities. ``feasibility="filter"`` keeps only samples that were feasible
as measured, and may return an empty list.

To run PCE when :math:`K` is well below half the assets, use
:class:`~divi.qprog.algorithms.ProgressivePCE`. Samples of
:class:`~divi.qprog.algorithms.PCE` with its default encoding select about half
of the assets (see :doc:`pce`).

With ``use_constrained_mixer=True``,
:class:`~divi.qprog.problems.PortfolioSelectionProblem` gives QAOA a ring XY
mixer on the asset qubits, which conserves their Hamming weight, and a
:class:`~divi.qprog.initial_states.DickeState` of weight :math:`K` on them as the
recommended initial state; leave ``initial_state`` unset to use it. Slack
qubits keep an X mixer, and other constraints are enforced only by their
penalties. The cardinality penalty stays in the QUBO, where it is zero on every
:math:`K`-asset state, so PCE accepts the same problem; QAOA's cost Hamiltonian
omits it.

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
asset qubits (the first ``n_assets``) as ``qubits`` of an ``eq_cardinality``
constraint; without them the service's XY ring also covers the slack qubits.
Reference states can be assignments such as ``best.bitstring``; their slack
is filled in. The recommended angles seed a new, untrained program, converted
by its ``cost_scale``.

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
``current_holdings`` and the cost of buying each asset as ``transaction_cost``,
one value for every asset or one per asset, in the units of the objective.
:class:`~divi.qprog.problems.PortfolioSelectionProblem` then adds
:math:`\sum_i c_i x_i (1 - h_i)` to its objective, where :math:`h` marks the
current holdings. Every portfolio holds :math:`K` assets, so each asset bought
means one sold, and the cost covers the whole trade. The term is linear, so it
adds no qubits, and repair, partitioning and ``metrics`` work as before.
:class:`~divi.qprog.problems.PortfolioAllocationProblem` does not take these
arguments.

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
covariance and solves each cluster as its own portfolio problem. The budget
(:math:`K` names or :math:`L` units) is split across clusters by their weight in
the problem's continuous relaxation. Covariance between clusters, and any extra
constraints, count only when the clusters' solutions are combined;
:meth:`~divi.qprog.ensembles.PartitioningProgramEnsemble.aggregate_results`
repairs the combined portfolio, improves it by one-unit transfers between
assets, and returns a :class:`~divi.qprog.mixins.SolutionEntry` whose
``bitstring`` is the full problem's assignment.
:class:`~divi.qprog.problems.PortfolioAllocationProblem` needs
``encoding="domain_wall"`` for partitioning. The config's variables are assets:
``max_n_variables_per_cluster`` counts assets, not qubits.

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

The probability adds up the probabilities of the cluster-solution combinations
that repair maps to the same portfolio, so it can reach ``1``.
