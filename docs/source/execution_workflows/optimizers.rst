Optimizers
==========

This guide covers behaviour shared across optimizers: where gradients come from,
how to pick a metric estimator, which programs constrain the choice, early
stopping, and reading results. Each optimizer's algorithm, parameters and
references are documented on its class in the
:doc:`optimizer API reference <../api_reference/qprog/optimizers>`. SciPy
methods are selected with :class:`~divi.qprog.optimizers.ScipyMethod`, and
CMA-ES and Differential Evolution with
:class:`~divi.qprog.optimizers.PymooMethod`.

.. _optimizer-gradient-source:

Gradient Source
---------------

Gradient-based optimizers receive the program's gradient from the variational
algorithm. It is the gradient of the loss the cost pipeline computes, taken
through every stage of the pipeline that reduces results: error mitigation,
twirling, the measurement stage and a data-binding loss, supervised or not,
each contribute their own derivative. A stage you wrote yourself takes part
too (see :ref:`differentiating-through-a-stage`).

On a backend that estimates expectation values natively, without a noise model,
and offers adjoint differentiation
(:attr:`~divi.backends.CircuitRunner.supports_vjp`), Divi computes the gradient
that way: one submission per gradient, however many parameters the circuit has.
The pipeline must run one measured circuit per parameter set (or per data
sample), bind parameters last, and allocate no per-group shots, so a
``shot_distribution`` falls back to the parameter-shift rule. Error mitigation
and twirling rewrite the circuits, so they rule adjoint differentiation out; a
custom stage opts in with :attr:`~divi.pipeline.Stage.preserves_adjoint`.

Otherwise Divi uses the parameter-shift rule, which evaluates the loss at
shifted parameter values in one batch together with the unshifted run. Divi also
falls back to it when the backend cannot differentiate the circuit. Hessians use
the parameter-shift rule too.

A run has no derivative, and raises :class:`~divi.pipeline.ContractViolation`
before submitting anything, when it reads raw histograms, draws
``estimator_samples``, samples its Hamiltonians (stochastic trotterisation), or
uses a mitigation protocol that needs bound parameters, such as
``QuEPP(sampling="exhaustive")``. QuEPP on a parameterised circuit (the default
``sampling="auto"``) has gradients but no Hessian.

.. note::

   A :class:`~divi.qprog.algorithms.QAOA` cost angle has an exact *two-term*
   parameter-shift rule only when the Hamiltonian terms that share it, taken
   together, have a single frequency. For exact trotterization, Divi derives a
   generalised rule from the circuit's gate frequencies [#wierichs2022]_.
   Adjoint differentiation needs no shift rule, so on a Maestro statevector
   QAOA also gets exact gradients for Hamiltonians whose frequencies admit none.
   Stochastic or approximate trotterization still requires SPSA or a
   gradient-free method.

Troubleshooting: on small or barren-plateau circuits the gradient can be
near-zero at the start, so L-BFGS-B may hit its ``gtol`` and stop after a couple
of iterations, leaving a flat, uninformative loss trajectory.

Choosing a Metric Estimator
---------------------------

Optimizers that precondition their gradient with a metric take a
:class:`~divi.qprog.optimizers.metrics.MetricEstimator`, and the estimator
decides which programs they accept. The trade-off is between what the metric
depends on and what it costs. The pullback metric
(:class:`~divi.qprog.optimizers.metrics.PullbackMetricEstimator`) follows the
loss and reuses the gradient measurement pass, but needs a loss built from
expectation values. The Fubini–Study metric
(:class:`~divi.qprog.optimizers.metrics.FubiniStudyMetricEstimator`) depends
only on the ansatz, but needs Pauli-rotation gates with bare parameter angles.
The stochastic-fidelity metric
(:class:`~divi.qprog.optimizers.metrics.StochasticFidelityMetricEstimator`)
also depends only on the ansatz, accepts any invertible ansatz, and costs a
constant number of evaluations per step, at the price of a noisy estimate.
Each optimizer's class documentation names its default.

Program-Specific Constraints
----------------------------

- A parameter in an unsupported gate or a non-linear angle, or with
  incommensurate frequencies, has no known frequencies and so no
  parameter-shift rule; its program needs adjoint differentiation, SPSA or a
  gradient-free method. QAOA's cost angles have known frequencies only under
  exact trotterisation. Such a program raises
  :class:`~divi.pipeline.ContractViolation`.
- A loss computed from raw measurement counts has no gradient, so it needs a
  gradient-free optimizer.
- Checkpointing requires a
  :class:`~divi.qprog.optimizers.CheckpointableOptimizer`. See
  :doc:`resuming_long_runs`.

.. _rosalin-optimizer:

ROSALIN Compatibility
---------------------

:class:`~divi.qprog.optimizers.RosalinOptimizer` needs an expectation-valued VQA
on a sampling backend, with ``shot_distribution`` unset or ``"weighted_random"``:
either way each gradient component draws its own operator samples.
``grouping_strategy="shadows"`` also works, drawing classical-shadow snapshots
instead (see :ref:`measuring-observables`). Another ``shot_distribution``,
``grouping_strategy="derandomised_shadows"`` or a backend that computes
expectation values itself raises :class:`~divi.pipeline.ContractViolation` from
``run()`` and :meth:`~divi.qprog.QuantumProgram.dry_run`, as do a loss that is
not linear in the measured expectation values (such as PCE's), a data-binding
loss other than a plain mean or sum of predictions, and a parameter of unknown
frequency.

Shot-adaptive optimizers (ROSALIN, and QUIVER with adaptive shots) read the
shot-noise variance of each loss evaluation, which Divi carries through error
mitigation and data batches. ROSALIN does not support QuEPP. See
:ref:`qem-shot-noise-variance` for what the variance covers.

Early Stopping
--------------

Divi's :class:`~divi.qprog.EarlyStopping` controller terminates
the loop automatically based on configurable criteria.

Pass an ``EarlyStopping`` instance to any variational algorithm:

.. invisible-code-block: python

   from pyscf import gto
   from divi.backends import MaestroSimulator
   from divi.qprog.problems import MolecularProblem

   backend = MaestroSimulator(shots=1000)
   problem = MolecularProblem.from_molecule(
       gto.M(atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr")
   )

.. code-block:: python

   from divi.qprog.algorithms import VQE
   from divi.qprog import EarlyStopping
   from divi.qprog.optimizers import ScipyOptimizer, ScipyMethod

   vqe = VQE(
       problem,
       backend=backend,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=200,
       early_stopping=EarlyStopping(
           patience=10,
           min_delta=1e-5,
       ),
   )

   vqe.run()
   print(f"Stopped at iteration {vqe.current_iteration}")
   print(f"Reason: {vqe.stop_reason}")        # e.g. StopReason.PATIENCE_EXCEEDED
   print(f"Converged: {vqe.optimize_result.success}")

:class:`~divi.qprog.EarlyStopping` documents the three criteria (patience,
gradient norm and cost variance); the first one that triggers stops the loop.

After the Run
^^^^^^^^^^^^^

After ``run()`` completes,
:attr:`~divi.qprog.VariationalQuantumAlgorithm.stop_reason` holds the
:class:`~divi.qprog.StopReason` that ended training, and ``optimize_result``
records how the run ended. ``optimize_result.success`` is ``True`` only when a
convergence test passed; spending the iterations or the shot budget, or an early
stop on patience or ``COST_VARIANCE_SETTLED``, is not convergence, since both
only show the loss stopped moving.

Inspecting Optimizer Results
----------------------------

The loss history is described under
:ref:`reading results <reading-results>` in core concepts. The raw result object
returned by the underlying optimizer is available as ``optimize_result``, which
exposes diagnostics such as:

- ``x`` and ``fun`` – the best parameter set and its loss
- ``nfev`` – parameter sets whose loss was evaluated
- ``njev`` – parameter sets whose loss gradient was evaluated
- ``gradient_method`` – ``"adjoint"`` or ``"parameter_shift"``, or ``None``
  without gradients
- ``success`` and ``message`` – whether a convergence test passed, and why the
  run ended

These counts cover the latest ``run()`` alone.

.. skip: next

.. code-block:: python

   program.run()

   result = program.optimize_result
   if result is not None:
       print(f"Function evaluations: {result.nfev}")
       print(f"Converged: {result.success}")

Next Steps
----------

- `tutorials/ <https://github.com/QoroQuantum/divi/tree/main/tutorials>`_ — runnable examples
- :doc:`../algorithms/ground_state_energy_estimation_vqe` and :doc:`../algorithms/combinatorial_optimisation_qaoa` — algorithm-specific guidance
- :doc:`program_ensembles` — optimizers in large-scale sweeps and ensembles

References
----------

.. [#wierichs2022] Wierichs, D., Izaac, J., Wang, C., & Lin, C. Y.-Y. (2022). `General parameter-shift rules for quantum gradients <https://doi.org/10.22331/q-2022-03-30-677>`_. *Quantum*, 6, 677.
