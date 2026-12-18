Program Ensembles and Workflows
================================

A :class:`~divi.qprog.ensembles.ProgramEnsemble` runs multiple quantum programs
in parallel — handling scheduling, circuit batching, progress tracking, and
result aggregation.

An ensemble can also run over several *rounds*, choosing each round's programs
from what the previous round measured — the basis for iterative refinement and
other adaptive workflows. Ensemble checkpointing preserves that round state and,
where supported, the progress of individual variational programs. See
`Checkpointing Ensemble Workflows`_.

Built-in Ensemble Workflows
----------------------------

Divi provides several ready-made ensemble workflows.  Each is covered in
detail on its own page — this section gives a quick overview and links.

**VQE Hyperparameter Sweeps**
   :class:`~divi.qprog.ensembles.VQEHyperparameterSweep` runs VQE across multiple
   molecular configurations (bond lengths, ansätze) in parallel.
   See :doc:`../algorithms/ground_state_energy_estimation_vqe` for configuration and examples.

**Time Evolution Trajectories**
   :class:`~divi.qprog.ensembles.TimeEvolutionTrajectory` runs one time-evolution
   program per time point and collects expectation values into a trajectory.
   See :doc:`../algorithms/hamiltonian_time_evolution` for full details.

**Problem Decomposition (Graph / QUBO / Matching / Portfolio)**
   :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` decomposes a
   large :class:`~divi.qprog.problems.QAOAProblem` into sub-problems, solves
   each partition with the program class or factory passed as
   ``program_factory`` (for example QAOA, PCE or IterativeQAOA), and stitches the
   per-partition results into a global solution using a configurable
   aggregation strategy (see `Aggregation Strategies`_).  Graph and QUBO
   partitioning are covered in :doc:`../algorithms/partitioned_optimisation`,
   matching partitioning in
   :doc:`../algorithms/combinatorial_optimisation_qaoa`, and portfolio
   partitioning in :doc:`../algorithms/portfolio_optimisation`.

**Localised Active-Space SQD**
   :class:`~divi.qprog.ensembles.lassqd.LASSQD` partitions a molecule's active space
   into fragments, prepares one circuit per fragment against its own
   mean-field-embedded effective Hamiltonian, samples it, and recovers the
   fragment state by sample-based quantum diagonalisation. See
   :doc:`../algorithms/localized_active_space_sqd` for fragment specification, automatic
   fragmentation, and the accuracy characteristics of the reported energy.

.. _ensemble-lifecycle:

The Workflow Lifecycle
----------------------

:meth:`~divi.qprog.ensembles.ProgramEnsemble.run` is the entry point for every
ensemble. It blocks until the workflow finishes and returns the ensemble, so
results are ready to aggregate as soon as it returns:

.. skip: next

.. code-block:: python

   results = ensemble.run().aggregate_results()

Internally ``run()`` drives a loop of *rounds*. Each round materialises a fresh
program map, executes it, and folds the results into a workflow state that the
next round can use. The loop runs in this order:

1. ``initial_state()`` — once, producing the first state.
2. ``is_complete(state)`` — if ``True``, stop here.
3. ``create_programs(state)`` — materialise this round's programs.
4. Execute those programs in parallel.
5. ``update_state(state)`` — fold the results into the next state.
6. Back to step 2.

``create_programs`` is the only required hook; the others default to a
single round, so a one-shot ensemble implements ``create_programs`` alone. See
:class:`~divi.qprog.ensembles.ProgramEnsemble` for each hook.

.. important::

   Each round replaces the program map, so after ``run()`` only the **final**
   round's programs remain in ``self.programs``. A multi-round ensemble must
   carry anything it needs across rounds in the state returned by
   ``update_state``.

Multi-round workflows
~~~~~~~~~~~~~~~~~~~~~

Override the remaining hooks to make an ensemble adaptive — each round's
programs can depend on what the previous round measured. Below, each round
samples bond lengths around the best geometry the last round found and halves
the search width. ``bond_lengths_around``, ``make_vqe``, and ``best_geometry``
stand in for your own code; only the four hooks matter here:

.. skip: next

.. code-block:: python

   class SelfRefiningSweep(ProgramEnsemble):
       def initial_state(self):
           return {"center": 0.74, "spread": 0.10}

       def create_programs(self, state):
           super().create_programs()
           self.programs = {
               f"d_{i}": make_vqe(d, self.backend)
               for i, d in enumerate(bond_lengths_around(state))
           }

       def update_state(self, state):
           # self.programs still holds the round that just finished.
           return {
               "center": best_geometry(self.programs),
               "spread": state["spread"] / 2,
           }

       def is_complete(self, state):
           return state["spread"] < 1e-3

       def aggregate_results(self):
           return self.workflow_state

   ensemble = SelfRefiningSweep(backend).run(max_rounds=8)

``max_rounds`` caps the loop even when ``is_complete`` never returns ``True``.

Cancellation
~~~~~~~~~~~~

Pressing :kbd:`Ctrl-C` cancels in-flight backend work and stops the loop. The
workflow state stays at the last completed round, so a partial round's results
never reach it. A local simulator call already running a circuit cannot be
interrupted.

An ensemble's ``run()`` returns normally after a cancellation, with
``stop_reason == WorkflowStatus.CANCELLED``. A single program's ``run()`` instead
raises :class:`~divi.exceptions.ExecutionCancelledError`.

.. _ensemble-checkpointing:

Checkpointing Ensemble Workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An ensemble with workflow state, such as ``SelfRefiningSweep`` above, must
implement :meth:`~divi.qprog.ensembles.ProgramEnsemble.save_workflow_state` and
:meth:`~divi.qprog.ensembles.ProgramEnsemble.load_workflow_state` to be
checkpointed; the example assumes one that does.

Pass a :class:`~divi.qprog.checkpointing.CheckpointConfig` to
:meth:`~divi.qprog.ensembles.ProgramEnsemble.run` to checkpoint an entire
workflow, not just a single variational program:

.. skip: next

.. code-block:: python

   from pathlib import Path

   from divi.qprog.checkpointing import CheckpointConfig

   checkpoint_dir = Path("checkpoints/lassqd")
   ensemble.run(
       max_rounds=8,
       checkpoint_config=CheckpointConfig(
           checkpoint_dir=checkpoint_dir,
           checkpoint_interval=5,
       ),
   )

A crash resolves to either the last completed round or the input of the
interrupted round; partially reduced state is never treated as complete.

To resume, construct the same ensemble configuration, restore it in place, and
call ``run()``:

.. skip: next

.. code-block:: python

   resumed = make_the_same_ensemble(backend)
   resumed.restore_state(checkpoint_dir)
   resumed.run(max_rounds=8)

``max_rounds`` is cumulative: restoring after round 3 and running with
``max_rounds=8`` permits rounds 4 through 8. See
:meth:`~divi.qprog.ensembles.ProgramEnsemble.run` for how a passed
``checkpoint_config`` combines with the restored settings.

``create_programs(state)`` must reproduce the same ordered children for the same
ensemble configuration and restored state, otherwise the interrupted round's
checkpoint is rejected. An ensemble that makes nondeterministic choices must save
them in its workflow state. A checkpointed
:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` over a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` therefore needs a
reproducible decomposer, such as a seeded
:class:`~divi.qprog.problems.CommunityDecomposer`.

Each child resumes from its completed result if it has one, otherwise from its
latest optimizer checkpoint when its optimizer is a
:class:`~divi.qprog.optimizers.CheckpointableOptimizer`, and otherwise restarts.

.. important::

   A fresh run refuses a directory that already contains an ensemble
   checkpoint; call :meth:`~divi.qprog.ensembles.ProgramEnsemble.restore_state`
   or choose a new directory. A checkpoint directory belongs to one running
   process; concurrent writers or restorers are not supported.

With ``BatchMode.MERGED``, cumulative runtime does not include the recovered
children's share of an interrupted merged round.

See :ref:`ensemble-checkpoint-layout` for the on-disk layout and
:doc:`resuming_long_runs` for optimizer compatibility and single-program
checkpoint behaviour.

Inspecting what happened
~~~~~~~~~~~~~~~~~~~~~~~~

After ``run()`` returns, ``workflow_state``, ``stop_reason`` (a
:class:`~divi.qprog.ensembles.WorkflowStatus`) and ``round_history`` (one
:class:`~divi.qprog.ensembles.RoundRecord` per round) describe the workflow:

.. skip: next

.. code-block:: python

   ensemble.run(max_rounds=5)

   print(ensemble.stop_reason)     # e.g. WorkflowStatus.MAX_ROUNDS
   for record in ensemble.round_history:
       print(record.number, record.circuit_count, record.wall_time, record.status)

``total_circuit_count`` and ``total_run_time`` are lifetime totals; the
per-round figures live in ``round_history``.

When a round fails, ``run()`` records it and then *raises*, so ``FAILED`` is
something you catch, not something you find on a returned ensemble:

.. skip: next

.. code-block:: python

   try:
       ensemble.run(max_rounds=5)
   except Exception:
       failed = ensemble.round_history[-1]
       print(f"round {failed.number} failed: {failed.error}")

When a program fails, the ensemble stops the rest and cancels their cloud jobs;
the raised ``RuntimeError`` chains the original error as ``__cause__``.

Backend limits apply when circuits run. On
:class:`~divi.backends.QoroService`, a circuit above the account's qubit limit
raises :exc:`~divi.exceptions.CircuitTooWideError`:

.. skip: next

.. code-block:: python

   from divi.exceptions import CircuitTooWideError

   try:
       ensemble.run()
   except RuntimeError as exc:
       if isinstance(exc.__cause__, CircuitTooWideError):
           print(f"a partition exceeds {exc.__cause__.limit} qubits")

Controlling a single round
~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~divi.qprog.ensembles.ProgramEnsemble.run_one_round` dispatches an
already-materialised program map once. Use it to dispatch without blocking or to
drive rounds yourself:

.. skip: next

.. code-block:: python

   ensemble.create_programs()
   ensemble.run_one_round(blocking=False)
   # ... do other work ...
   ensemble.join()

.. _circuit-batching:

Circuit Batching
----------------

By default, :meth:`~divi.qprog.ensembles.ProgramEnsemble.run` merges submissions
through :class:`~divi.qprog.ensembles.BatchConfig`. During a batched run, a
status line shows the merged circuit count, participating programs, polling
state, and backend job identifier.

**How it works**

Each iteration, the coordinator:

1. Collects circuit submissions from all active programs (barrier-based flush).
2. Merges them into a single payload with namespaced circuit tags.
3. Submits the merged payload to the real backend in one call.
4. Polls for results once (instead of N times).
5. Demultiplexes the results back to each program by tag prefix.

**Limiting batch size**

By default the coordinator waits for **all** active programs to submit before
merging circuits. ``max_batch_size`` flushes earlier:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BatchConfig

   # Flush as soon as 50 circuits are pending (partial flush)
   ensemble.run(batch_config=BatchConfig(max_batch_size=50))

**Cloud submission with one merged job**

``max_concurrent_programs=-1`` includes the entire ensemble in one cloud
submission:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BatchConfig

   # All programs run concurrently -> single merged backend submission.
   ensemble.run(
       batch_config=BatchConfig(max_concurrent_programs=-1),
   )

A positive integer caps concurrency instead, and can be combined with
``max_batch_size``:

.. skip: next

.. code-block:: python

   ensemble.run(
       batch_config=BatchConfig(
           max_concurrent_programs=20,   # how many programs run at once
           max_batch_size=1024,          # flush once this many circuits wait
       ),
   )

``batch_config`` is fixed for the whole run while the program count can change
per round, so an ensemble that grows across rounds can hit the wait-for-all
barrier limit partway through. See :class:`~divi.qprog.ensembles.BatchConfig`
for the limits.

**Disabling batching**

``BatchConfig(mode=BatchMode.OFF)`` disables batching entirely:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BatchConfig, BatchMode

   # Each program submits circuits independently
   ensemble.run(batch_config=BatchConfig(mode=BatchMode.OFF))

   # Merged submissions (default)
   ensemble.run()

.. _ensemble-reporting:

Progress Reporting
------------------

Every ensemble accepts a ``reporting_level``
(:class:`~divi.qprog.ensembles.ReportingLevel`) controlling how much live
progress is rendered:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Level
     - Rows shown
   * - ``COMPACT``
     - Workflow/round, preparation, and batch rows. Successful program rows are
       hidden; failing ones are revealed so they stay diagnosable.
   * - ``FULL``
     - Workflow/round, preparation, batch, and every program row.
   * - ``OFF``
     - No display at all. ``round_history`` is still recorded.

.. skip: next

.. code-block:: python

   from divi.qprog.algorithms import QAOA
   from divi.qprog.ensembles import ReportingLevel

   ensemble = PartitioningProgramEnsemble(
       problem=problem,
       program_factory=QAOA,
       n_layers=2,
       backend=backend,
       optimizer=optimizer,
       reporting_level=ReportingLevel.FULL,
   )

The ``DIVI_DISABLE_PROGRESS`` environment variable suppresses progress output
regardless of the level.

The live view renders only in a terminal or Jupyter; see
:ref:`logging in batch jobs <reporting-without-a-terminal>` otherwise.

.. _ensemble-dry-run:

Inspecting an Ensemble Before Running It
----------------------------------------

:meth:`~divi.qprog.ensembles.ProgramEnsemble.dry_run` traverses every
sub-program without execution, once ``create_programs()`` has built them. Render
the nested report with :func:`~divi.pipeline.format_dry_run`:

.. skip: next

.. code-block:: python

   from divi.pipeline import format_dry_run

   ensemble.create_programs()
   reports = ensemble.dry_run()
   format_dry_run(reports)

See :ref:`dry-run` for the layouts and report semantics.

Custom Ensemble Workflows
-------------------------

Subclass :class:`~divi.qprog.ensembles.ProgramEnsemble` and implement
``create_programs`` and ``aggregate_results``. A one-round subclass:

.. skip: next

.. code-block:: python

   class MyEnsemble(ProgramEnsemble):
       def create_programs(self, state=None):
           super().create_programs()
           self.programs = {"job": make_program(self.backend)}

       def aggregate_results(self):
           super().aggregate_results()
           return self.programs["job"].best_loss

Aggregation Strategies
----------------------

For :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble`, each solved
partition returns several candidate bitstrings ranked by probability. An
*aggregation strategy* (:class:`~divi.qprog.ensembles.AggregationStrategy`)
stitches these into a single global solution; pass one as ``strategy`` to
``aggregate_results`` or ``get_top_solutions``.

Beam search
~~~~~~~~~~~

:class:`~divi.qprog.ensembles.BeamSearchStrategy`, the default, explores
candidates across partitions one at a time, keeping the best partial solutions
at each step. Graph, QUBO and portfolio problems order the partitions so that
each next one is the most strongly coupled to those already visited. Its
``beam_width`` and ``n_partition_candidates`` trade quality for cost:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BeamSearchStrategy

   # Default: beam width 256, with 6 candidates per partition
   bitstring, prob, solution, energy = qaoa_partition.aggregate_results()

   # Greedy: single best candidate per partition
   bitstring, prob, solution, energy = qaoa_partition.aggregate_results(
       strategy=BeamSearchStrategy(beam_width=1, n_partition_candidates=1)
   )

   # Custom beam search: keep the top 5 partial solutions after each partition step
   bitstring, prob, solution, energy = qaoa_partition.aggregate_results(
       strategy=BeamSearchStrategy(beam_width=5)
   )

   # Wider candidate pool with narrow beam: consider 10 candidates per partition
   # but only keep the best 3 partial solutions after each step
   bitstring, prob, solution, energy = qaoa_partition.aggregate_results(
       strategy=BeamSearchStrategy(beam_width=3, n_partition_candidates=10)
   )

   # No beam pruning; request up to 2**20 candidates from every partition
   bitstring, prob, solution, energy = qaoa_partition.aggregate_results(
       strategy=BeamSearchStrategy(
           beam_width=None, n_partition_candidates=None
       )
   )

Hierarchical aggregation
~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~divi.qprog.ensembles.HierarchicalStrategy` is a divide-and-conquer
alternative: partitions are split into groups, each group is solved
independently, and the group pools are combined in a pairwise merge tree.
Interactions spanning partitions in *different* groups are only scored at merge
time.

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import HierarchicalStrategy

   bitstring, prob, solution, energy = qaoa_partition.aggregate_results(
       strategy=HierarchicalStrategy(
           group_size=4, k_per_partition=20, max_per_group=200, merge_width=50
       )
   )

.. _ensemble-top-n:

Top-N Solutions
---------------

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` exposes
``get_top_solutions``, which returns ranked
:class:`~divi.qprog.mixins.SolutionEntry` results as a single program does;
``aggregate_results`` returns the first.

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BeamSearchStrategy

   top_solutions = qaoa_partition.get_top_solutions(
       n=5, strategy=BeamSearchStrategy(beam_width=5, n_partition_candidates=10)
   )

   for rank, (bitstring, prob, solution, energy) in enumerate(top_solutions, 1):
       print(f"{rank}. Energy: {energy:.6f}, Probability: {prob:.3g}, Solution: {solution}")

See :meth:`~divi.qprog.ensembles.PartitioningProgramEnsemble.get_top_solutions`
for constrained problems and the number of solutions returned.

.. _ensemble-sample-solution:

Sampling from Pre-Trained Parameters
------------------------------------

:meth:`~divi.qprog.ensembles.ProgramEnsemble.sample_solution` applies a
program's :meth:`~divi.qprog.mixins.SolutionSamplingMixin.sample_solution` (see
:doc:`core_concepts`) to every sub-program in one call: it re-samples from
trained parameters, either each sub-program's own ``best_params`` or explicit
per-partition ones, without running the optimizer again.

.. skip: next

.. code-block:: python

   # Re-sample a previously trained partitioning ensemble and aggregate
   # the global solution — without re-paying for the optimizer.
   ensemble.sample_solution(blocking=True)
   bitstring, prob, solution, energy = ensemble.aggregate_results(
       strategy=BeamSearchStrategy(beam_width=3)
   )

   # Or: bring trained parameters in from elsewhere (per partition).
   ensemble.sample_solution(
       params_per_program={pid: params[pid] for pid in pids},
       blocking=True,
   )

Separate Optimisation and Sampling Backends
--------------------------------------------

A program with a ``sampling_backend`` runs the final solution measurement on it
and everything else on ``backend`` (see :doc:`core_concepts`). An ensemble takes
the same ``sampling_backend`` argument; ``run`` then trains every sub-program
before sampling any of them. A one-call ``backend=...`` passed to
:meth:`~divi.qprog.ensembles.ProgramEnsemble.sample_solution` overrides it.

.. skip: next

.. code-block:: python

   from divi.qprog.algorithms import QAOA

   ensemble = PartitioningProgramEnsemble(
       ...,
       program_factory=QAOA,
       backend=optimisation_backend,
       sampling_backend=sampling_backend,
   )
   ensemble.run()

.. note::

   A sub-program's own ``sampling_backend`` is ignored while it runs inside an
   ensemble — only the ensemble's applies. It matters only when that
   sub-program's ``sample_solution`` is called directly, outside an ensemble.

A one-off re-sampling job can use a third backend:

.. skip: next

.. code-block:: python

   ensemble.sample_solution(
       backend=one_off_sampling_backend,
       blocking=True,
   )

.. warning::

   With ``sampling_backend`` set,
   :meth:`~divi.qprog.ensembles.ProgramEnsemble.run_one_round` requires
   ``blocking=True``.

Next Steps
----------

- :doc:`backends` — backend configuration.
- :doc:`resuming_long_runs` — checkpointing and restoring individual programs
  and complete ensemble workflows.
- :doc:`visualization` — result visualisation, including :meth:`~divi.qprog.ensembles.VQEHyperparameterSweep.visualize_results`.
