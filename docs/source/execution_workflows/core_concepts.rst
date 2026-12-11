Core Concepts
=============

Divi separates what you want to run from how circuits are produced and where
they execute:

.. list-table:: The Divi execution model
   :header-rows: 1
   :widths: 20 48 32

   * - Layer
     - Responsibility
     - Continue with
   * - Program
     - Represents an algorithm or workflow and exposes ``run()`` and results.
     - This page and the algorithm guides
   * - Pipeline
     - Expands specifications into circuit work, executes it, and reduces raw
       results.
     - :doc:`pipelines`
   * - Backend runner
     - Submits circuit batches to a local simulator, cloud simulator, or
       hardware service.
     - :doc:`backends`

This page covers the shared program lifecycle and result model. Specialist
configuration belongs in the linked guides rather than being repeated here.

.. note::
   For complete API documentation of all properties and methods, see :doc:`../api_reference/qprog/index`.

The :class:`~divi.qprog.QuantumProgram` Base Class
--------------------------------------------------

All quantum algorithms in Divi inherit from the abstract base class
:class:`~divi.qprog.QuantumProgram`, which provides the common runtime model for
program execution. In practice, this means coordinating a circuit pipeline
(*expand → execute → reduce*) and handling backend communication through one
consistent interface.

Every program exposes two counters:

- ``total_circuit_count`` - Total circuits executed so far
- ``total_run_time`` - Cumulative execution time in seconds, as reported by
  the backend (not wall-clock time)

The :class:`~divi.qprog.VariationalQuantumAlgorithm` Class
----------------------------------------------------------------------------------------

For algorithms that rely on optimising parameters, Divi provides the
:class:`~divi.qprog.VariationalQuantumAlgorithm`
class. This is the base class for algorithms like
:class:`~divi.qprog.algorithms.VQE` and :class:`~divi.qprog.algorithms.QAOA`,
and it extends :class:`~divi.qprog.QuantumProgram` with optimisation logic,
history tracking, and convergence-aware execution on top of the same pipeline
foundation.

Every variational quantum program in Divi follows a consistent lifecycle:

1. **Initialisation** — Set up your problem, ansatz, optimizer, and backend
2. **Expansion** — Generate circuit/evaluation work from the current parameters
3. **Execution** — Run expanded work on the selected backend
4. **Reduction** — Aggregate backend outputs into objective values and metrics
5. **Optimisation Loop** — Update parameters and repeat until stopping criteria are met

.. note::
   Internally, steps 2–5 are orchestrated by a **circuit pipeline** that uses an
   *expand → execute → reduce* pattern. Built-in algorithms do not require
   direct interaction with the pipeline. See :doc:`pipelines`.

``run()`` owns expansion through optimisation. It validates parameter shapes,
drives the optimizer, tracks histories and best/final parameters, applies early
stopping, and optionally checkpoints. Algorithm pages provide complete setup
examples.

.. _reading-results:

**Result properties:**

The properties most often read after ``run()``:

- ``best_loss`` - The best (lowest) loss value found during optimisation. On a
  sampling backend it is the lowest of many noisy estimates, so it can sit
  below the true value (see :ref:`analytic-vs-sampling`)
- ``best_params`` - The parameters that achieved ``best_loss`` (may differ from final parameters)
- ``final_params`` - The parameters from the last optimisation iteration
- :attr:`~divi.qprog.VariationalQuantumAlgorithm.losses_history` - Full loss
  history as ``list[dict]``; each entry maps a parameter-set index, as a
  string (``"0"``), to its loss for that iteration.  With population-based optimizers
  (:class:`~divi.qprog.optimizers.MonteCarloOptimizer`, CMA-ES) each iteration's
  dict has one key per population member
- :attr:`~divi.qprog.VariationalQuantumAlgorithm.min_losses_per_iteration` -
  Convenience property returning the minimum loss per iteration as
  ``list[float]``

.. note::
   ``best_params`` produced the lowest observed loss; ``final_params`` is the
   last iterate. They differ when the optimizer moves away from its best point.

Reading Results by Algorithm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each algorithm exposes result attributes suited to its output type.  Use this
table to find the right property after calling ``run()``:

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Algorithm
     - Result attribute(s)
     - Type / notes
   * - :class:`~divi.qprog.algorithms.VQE`
     - ``best_loss`` / ``best_params``
     - ``float`` / ``np.ndarray`` — optimal energy and circuit parameters
   * - :class:`~divi.qprog.algorithms.CustomVQA`
     - ``best_loss`` / ``best_params``
     - ``float`` / ``np.ndarray`` — same as VQE
   * - :class:`~divi.qprog.algorithms.QAOA`
     - ``best_loss`` / ``get_top_solutions()``
     - ``float`` / ranked entries with problem-decoded results (graph partition, QUBO binary vector, etc.)
   * - :class:`~divi.qprog.algorithms.PCE`
     - ``best_loss`` / ``get_top_solutions()``
     - ``float`` / ranked entries, as for QAOA
   * - :class:`~divi.qprog.algorithms.QNN`
     - ``best_loss``
     - ``float`` — training loss; use ``.predict(X)`` for inference after training
   * - :class:`~divi.qprog.algorithms.TimeEvolution`
     - ``results``
     - ``dict[str, float]`` (probs) · ``float`` (single observable) · ``list[float]`` (multi-observable)

:meth:`~divi.qprog.algorithms.QAOA.get_top_solutions` with ``n=1`` returns the
most probable solution; ``feasibility="filter"`` returns the best feasible one
by objective, in each entry's ``energy``. For QAOA and PCE, ``best_loss``
includes the constraint penalties, so it is not the objective.
:attr:`~divi.qprog.mixins.SolutionSamplingMixin.best_probs` holds the raw
measured distribution, every qubit included.

.. _variational-run-controls:

Variational Run Controls and Outputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For deeper variational workflow details, use these focused guides:

- :doc:`optimizers` for gradient sources, early stopping and optimizer results;
  the :doc:`optimizer API reference <../api_reference/qprog/optimizers>` covers
  each optimizer class
- :doc:`resuming_long_runs` for checkpointing and state restore patterns
- :doc:`visualization` for visualising optimisation trajectories, loss
  landscapes, and related diagnostics based on ``losses_history`` and
  ``param_history(...)``
- :doc:`program_ensembles` for multi-run orchestration and sweep-style workflows

**Warm starts.** Pass ``initial_params`` to ``run()``: one parameter set, or
one row per population member (``get_expected_param_shape()``). A single set
seeds a population of small perturbations around it. Set
``perform_final_computation=False`` when only the trained parameters matter.

.. skip: next

.. code-block:: python

   # One parameter set, for any optimizer.
   program.run(
       initial_params=program.best_params,
       perform_final_computation=False,
   )

Without ``initial_params``, starting points are drawn uniformly across one
period of each parameter (:math:`2\pi` where the period is unknown or above
:math:`4\pi`), unless the program defines its own start: VQE with an ansatz
whose ``starts_at_reference_state`` is ``True`` starts at zero amplitudes (see
:doc:`../algorithms/ground_state_energy_estimation_vqe`).

**Iteration budget.** ``max_iterations`` is a total across ``run()`` calls. A
program that has spent it warns and returns without training; raise
``max_iterations`` on the program, or pass it to ``run()``, to continue. A
program whose training stopped early (converged or early stopping) also warns
and returns, and raising ``max_iterations`` does not restart it.

**Sampling from Pre-Trained Parameters**
   VQE, QAOA, and PCE expose
   :meth:`~divi.qprog.mixins.SolutionSamplingMixin.sample_solution`, which runs
   only the final measurement step with a user-supplied parameter set, such as
   one loaded from a checkpoint or produced by an external training routine.
   Unlike ``run()``, it does not dispatch any expectation-value jobs and does
   not mutate optimizer-side state (``best_params``, ``losses_history``,
   ``current_iteration``).

   Call ``program.sample_solution(program.best_params)`` to skip training and
   perform only the final measurement. It is also how to sample a program that
   has used up ``max_iterations``, e.g. one trained with
   ``perform_final_computation=False``: ``run()`` on such a program only warns,
   so it never spends circuits unasked. Pass ``sampling_backend`` to the
   constructor to run that final measurement on a different backend than
   training used; see :ref:`ensemble-sample-solution` for the full precedence
   rules and the ensemble-level equivalent — one call to re-sample every
   partition of a trained :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble`.

Analysing Solution Distributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Solution-extracting programs expose
:meth:`~divi.qprog.mixins.SolutionSamplingMixin.get_top_solutions`, returning ranked
:class:`~divi.qprog.mixins.SolutionEntry` objects with a bitstring, probability, and
optional decoded value. Use ``include_decoded=True`` for problem-domain values
and ``min_prob`` to discard negligible candidates. The QAOA and routing guides
show problem-specific energy, feasibility, and repair workflows.


.. _qubit-ordering:

Qubit Ordering
--------------

Divi reads bitstrings and Pauli strings with **qubit 0 as the leftmost
character**, the opposite of Qiskit's labels, where qubit 0 is rightmost. This
holds for measurement counts, decoded solutions, Pauli-string dictionaries and
:class:`~divi.qprog.initial_states.CustomPerQubitState`:
``to_spo({"ZII": 1})`` returns a ``SparsePauliOp`` whose Qiskit label is
``IIZ``, and an ``X`` on qubit 0 of a three-qubit circuit measures as ``"100"``.

.. _reproducibility:

Reproducibility
---------------

Sampled runs draw randomness in three places, each seeded separately:

- **Program:** ``seed=`` on the program constructor fixes the program's own
  random draws: initial parameters, population optimizers' perturbations, and
  the sampling of stochastic stages such as Pauli twirling. A program's seed
  does not seed its backend.
- **Backend:** ``MaestroConfig(seed=...)`` fixes the simulator's shot sampling.
  ``MaestroConfig(noise_seed=...)`` fixes the injected noise; when unset, noise
  is seeded from the simulator ``seed``.
- **Error mitigation:** ``QuEPP(seed=...)`` fixes its Monte Carlo path
  sampling. Left unset, the paths come from the program's ``seed``.

A reproducible sampled run therefore sets both the program seed and the backend
seed.

Circuit Architecture
--------------------

A :class:`~divi.circuits.MetaCircuit` is Divi’s logical circuit representation.
PennyLane, Qiskit, Hamiltonian, and existing-circuit specification stages
produce MetaCircuit batches; the pipeline binds parameters, expands measurement
or mitigation variants, and lowers the final batch to executable OpenQASM.

Bring an existing PennyLane or Qiskit circuit through
:class:`~divi.qprog.algorithms.CustomVQA`; see :doc:`framework_integration`.
For standalone pipelines, custom specification stages, or other extension work,
see :doc:`pipeline_authoring`.

Backend Abstraction
-------------------

Every execution target implements :class:`~divi.backends.CircuitRunner`.
Programs communicate with that interface through their pipelines, so changing
from a local simulator to a cloud runner does not change algorithm logic. See
:doc:`backends` for backend selection, direct submission, noise, and job
configuration.


Next Steps
----------

- :doc:`../algorithms/ground_state_energy_estimation_vqe` and :doc:`../algorithms/combinatorial_optimisation_qaoa` — algorithm-specific guides
- :doc:`framework_integration` — bring your own PennyLane/Qiskit circuit and QNN data binding
- :doc:`backends` — execution environments and results
- :doc:`../api_reference/qprog/index` — custom algorithms and the full API
- `tutorials/ <https://github.com/QoroQuantum/divi/tree/main/tutorials>`_ — runnable walkthroughs
