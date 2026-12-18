Improving Results with Error Mitigation
========================================

Divi provides built-in quantum error mitigation (QEM). Two built-in protocols
ship with the library:

- **Zero Noise Extrapolation (ZNE)** — runs circuits at artificially increased
  noise levels and extrapolates to the zero-noise limit.
- **Quantum Enhanced Pauli Propagation (QuEPP)** — decomposes the circuit into
  Clifford Pauli paths, simulates them classically, and corrects the noisy
  quantum result with an empirical rescaling factor.

Pass either protocol into variational programs (for example :class:`~divi.qprog.algorithms.VQE`
or :class:`~divi.qprog.algorithms.QAOA`) with the ``qem_protocol`` argument. You can also
subclass :class:`~divi.circuits.qem.QEMProtocol` for custom mitigation; see
`Custom Error Mitigation Protocols`_ below.

.. list-table:: Mitigation protocols
   :header-rows: 1
   :widths: 30 70

   * - Protocol
     - Cost driver
   * - ZNE
     - Scale factors × measurement groups
   * - QuEPP
     - Path count × twirls, plus the target circuit

:meth:`~divi.qprog.QuantumProgram.dry_run` shows structural circuit expansion;
it cannot predict the number of shots needed to reach a particular statistical
error bar.

Zero Noise Extrapolation (ZNE)
------------------------------

Divi's ZNE runs the target circuit at several amplified noise levels and
extrapolates the per-scale expectation values back to the zero-noise limit.
:class:`~divi.circuits.zne.ZNE` folds with
:func:`~divi.circuits.zne.fold_global` and extrapolates with
:class:`~divi.circuits.zne.RichardsonExtrapolator` unless you pass others.

**Basic Usage:**

.. dashboard-example: zne

.. code-block:: python

   from divi.circuits.zne import ZNE, RichardsonExtrapolator
   from divi.qprog.algorithms import VQE
   from divi.qprog.optimizers import MonteCarloOptimizer
   from divi.qprog.problems import MolecularProblem
   from divi.backends import MaestroConfig, MaestroSimulator
   import maestro
   from pyscf import gto

   # Create a ZNE protocol with three noise scale factors.
   scale_factors = [1, 3, 5]
   zne_protocol = ZNE(
       scale_factors=scale_factors,
       extrapolator=RichardsonExtrapolator(),
   )

   # Apply to VQE
   h2_molecule = gto.M(
       atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr"
   )

   problem = MolecularProblem.from_molecule(h2_molecule)

   # Depolarising gate noise, simulated exactly as a density matrix
   n_qubits = problem.hamiltonian.num_qubits
   noise_model = maestro.NoiseModel()
   noise_model.set_all_1q_gate_depolarizing(n_qubits, 0.005)
   noise_model.set_all_2q_gate_depolarizing(n_qubits, 0.01)
   backend = MaestroSimulator(
       maestro_config=MaestroConfig(
           simulation_type="DensityMatrix", noise_model=noise_model
       )
   )

   vqe = VQE(
       problem,
       qem_protocol=zne_protocol,
       optimizer=MonteCarloOptimizer(),
       backend=backend,
       max_iterations=10,
   )

   vqe.run()
   print(f"Mitigated energy: {vqe.best_loss:.6f}")

:func:`~divi.circuits.zne.fold_local` folds per gate instead:

.. skip: next

.. code-block:: python

   from divi.circuits.zne import ZNE, fold_local

   # Per-gate folding with fractional scale factors
   zne_local = ZNE(
       scale_factors=[1.0, 1.5, 2.0],
       folding_fn=fold_local,
   )

On small circuits, requested scale factors snap to the nearest achievable
value; see :class:`~divi.circuits.zne.ZNE` for how this is handled.

Quantum Enhanced Pauli Propagation (QuEPP)
------------------------------------------

QuEPP implements the Clifford Perturbation Theory protocol of
`Majumder et al. (2026) <https://arxiv.org/abs/2603.14485>`_. It computes
low-order Clifford paths classically and uses noisy hardware to estimate the
residual. Select it with ``qem_protocol=QuEPP(truncation_order=2)``. Variational
programs expand their paths once and reuse them for every parameter set, while
a circuit with concrete angles has random paths drawn. See
:class:`~divi.circuits.quepp.QuEPP` for the path-selection, truncation and
twirling arguments.

ZNE vs QuEPP
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Property
     - ZNE
     - QuEPP
   * - Noise model required?
     - No
     - No
   * - Classical pre-computation
     - None
     - Clifford simulation of ensemble
   * - Circuit overhead
     - One circuit per scale factor
     - ``(1 + surviving Pauli paths) × n_twirls``; use a dry run for the
       actual count
   * - Observable required?
     - No
     - Yes (used for classical simulation)

**Readout error.** Divi has no dedicated readout-error correction. ZNE scales
noise by folding gates and leaves the final measurement unchanged. A custom
:class:`~divi.circuits.qem.QEMProtocol` can add a readout step in its
``expand`` and ``reduce``.

Estimating Circuit Cost with Dry Run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``format_dry_run(program.dry_run())`` shows QEM paths, Clifford simulations,
and twirl fan-out; use :attr:`~divi.pipeline.DryRunReport.total_shots` for the
full shot cost. See :ref:`dry-run` for the report contract and its limits.

Signal Destruction and Automatic Fallback
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

QuEPP corrects the noisy quantum result by dividing by the empirical rescaling
factor η, which scales the statistical error of the corrected value by ``1/η``.
When η is at or below a floor (``min_eta=0.1``), QuEPP **falls back to the raw
noisy value** for that observable group and emits a summary warning after the
evaluation:

.. code-block:: text

   UserWarning: QuEPP: signal destroyed — η fell below the safety threshold
   and mitigation fell back to the raw noisy value. Consider increasing shots
   or reducing noise.

QuEPP also warns when there is no classical signal to rescale by, when η is
negative, and when η is still small enough to magnify the noisy residual
several-fold.

Shallow Circuit Warning
~~~~~~~~~~~~~~~~~~~~~~~

QuEPP's correction relies on the CPT expansion being a small perturbation of the
target circuit.  The larger the share of non-Clifford rotations that the
truncation order K replaces, the further each path circuit is from the target.
QuEPP warns when ``K / n_rotations > 33%``:

.. code-block:: text

   UserWarning: QuEPP: truncation order K=2 replaces a large fraction of the
   4 non-Clifford rotations (50%). Mitigation quality may degrade on shallow
   circuits — consider reducing truncation_order or using a deeper circuit.

.. _qem-shot-noise-variance:

Shot-Noise Variance of Mitigated Results
----------------------------------------

``program.evaluate(params, preprocessor, return_variance=True)`` returns each
result's shot-noise variance alongside it, and shot-adaptive optimizers read the
same quantity. Divi estimates it from the measurement counts and carries it
through the mitigation stages, so a mitigated result reports how much its value
spreads from finite shots alone. ZNE's extrapolation weights widen that spread,
and so does QuEPP's ``1/η`` rescaling when η is below one (see
`Signal Destruction and Automatic Fallback`_).

The variance measures shot noise, not accuracy: it leaves out the mitigation's
bias, the randomness of drawn paths or twirls, and any spread from the noise
model's own sampling. Where it cannot be carried, it is ``nan`` and a warning
says why.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Mitigation
     - Shot-noise variance
   * - ZNE with the built-in linear or Richardson extrapolator
     - Carried exactly.
   * - ZNE with a custom extrapolator
     - ``nan``, with a warning.
   * - QuEPP on a parameterised circuit, or ``sampling="exhaustive"``
     - Carried to first order; with ``n_twirls`` set, the twirling rows below
       also apply.
   * - QuEPP Monte Carlo on a bound circuit
     - A lower bound: the randomness of the drawn paths is left out.
   * - Pauli twirling with a fixed seed
     - Carried exactly.
   * - Pauli twirling redrawn on every evaluation
     - A lower bound: the randomness of the drawn twirls is left out.
   * - A backend that computes expectation values itself
     - ``nan``, with a warning: there are no shot counts.

A sampled noise model whose shots share noise realisations makes the
counts-based variance optimistic; see
:attr:`~divi.backends.MaestroConfig.noise_realizations`.

Performance Considerations
--------------------------

- **QuEPP**: Cost grows with path count (Monte Carlo budget or exhaustive
  enumeration), twirls, and circuit size.
- **Budget**: Mitigation increases total shots or circuit evaluations.

.. _qem-multi-observable:

Multi-Observable Programs
-------------------------

Programs that accept several observables in one run (for example
:class:`~divi.qprog.algorithms.TimeEvolution` with
``observable=[O1, O2, ...]`` — see :ref:`time-evolution-multi-observable`)
amortise mitigation cost across the group:

- **ZNE** folds the target circuit once per scale factor for the *whole*
  observable set. Observables that commute share a measurement group and cost
  nothing extra, so the fan-out follows the grouping, not the raw observable
  count.
- **QuEPP** shares the target circuit across all observables and reuses the
  classical Clifford simulation of coincident paths.


Custom Error Mitigation Protocols
---------------------------------

Protocol authors subclass :class:`~divi.circuits.qem.QEMProtocol`, implementing
``expand`` (circuit variants plus a context) and ``reduce`` (one mitigated value
per observable); derivative hooks are optional. See
:class:`~divi.circuits.qem.QEMProtocol` and the ZNE and QuEPP implementations
for the complete extension contract. Pipeline integration is automatic through
:class:`~divi.pipeline.stages.QEMStage`.


Next Steps
----------

- :doc:`../api_reference/circuits` — ``QEMProtocol``, ``ZNE``, and QuEPP
- :doc:`../execution_workflows/program_ensembles` — running many mitigated programs together
- :doc:`../execution_workflows/pipelines` — how QEM fits into the circuit pipeline
