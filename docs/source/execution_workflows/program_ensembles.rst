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

The check at step 2 happens *before* each round, including the first, so a
state that already satisfies ``is_complete`` runs zero rounds. One required
hook and three optional ones fill in that loop:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Hook
     - Responsibility
   * - ``create_programs(state)``
     - Populate ``self.programs`` for the coming round. **Required.**
   * - ``initial_state()``
     - The state handed to the first round. Defaults to ``None``.
   * - ``update_state(state)``
     - Reduce the finished round's results into the next state.
   * - ``is_complete(state)``
     - ``True`` to stop. Defaults to stopping after one round.

Because the defaults stop after a single round, a one-shot ensemble only has
to implement ``create_programs`` — which is why the built-in workflows behave
as simple parallel dispatchers.

``run()`` passes the current workflow state to ``create_programs(state)``
positionally on every round, so an override must accept it. Calling
``create_programs()`` yourself, for ``dry_run()`` or ``run_one_round()``, passes
no state, hence the ``state=None`` default. ``super().create_programs()`` is a
guard: it raises ``RuntimeError`` while a round is running or when programs
already exist, and marks the program map as pending. Call it first, then assign
``self.programs``.

.. important::

   Each round replaces the program map, so after ``run()`` only the **final**
   round's programs remain in ``self.programs``. A multi-round ensemble must
   carry anything it needs across rounds in the state returned by
   ``update_state`` — the inherited ``aggregate_results`` sees the last round
   only.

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
Leave it as ``None`` to run until convergence.

Cancellation
~~~~~~~~~~~~

Pressing :kbd:`Ctrl-C` cancels in-flight backend work and stops the loop: the
current round is recorded as ``CANCELLED`` and no further round starts.
Completed rounds remain in ``round_history``, and the workflow state stays at
the last completed round, so a partial round's results never reach it, whether
the interrupt landed in the dispatch or in ``update_state``. Cancellation is
cooperative: work already completing inside a backend may still return before
shutdown, and a local simulator call already running a circuit cannot be
interrupted.

An ensemble's ``run()`` returns normally after a cancellation, with
``stop_reason == WorkflowStatus.CANCELLED``. A single program's ``run()`` instead
raises :class:`~divi.exceptions.ExecutionCancelledError`.

.. _ensemble-checkpointing:

Checkpointing Ensemble Workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An ensemble with workflow state, such as ``SelfRefiningSweep`` above, raises
``NotImplementedError`` when checkpointed until it implements
``save_workflow_state`` and ``load_workflow_state`` (see below). The example
assumes an ensemble that does.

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

At the start of each round, Divi saves the round's input workflow state and a
manifest describing its program IDs, types, and slots. After
``update_state()`` succeeds, it atomically records the completed round,
including ``round_history`` and cumulative circuit/runtime counters. A crash
therefore resolves to either the last completed round or the input of the
interrupted round; partially reduced state is never treated as complete.

To resume, construct the same ensemble configuration, restore it in place, and
call ``run()``:

.. skip: next

.. code-block:: python

   resumed = make_the_same_ensemble(backend)
   resumed.restore_state(checkpoint_dir)
   resumed.run(max_rounds=8)

The resumed ``run()`` reuses the restored checkpoint directory, child checkpoint
interval and ``keep_last_n`` automatically. Passing ``checkpoint_config``
replaces the restored interval and ``keep_last_n`` as a whole, not field by
field, so a config that omits ``keep_last_n`` turns pruning off; a config
without a directory keeps the restored one. ``max_rounds`` remains a cumulative
round limit: restoring after round 3 and running with ``max_rounds=8`` permits
rounds 4 through 8.

If a round was interrupted, Divi reconstructs its complete program manifest
before restoring any child, and a structural mismatch in program order, ID, or
type rejects the checkpoint before partial restoration can occur.
Consequently, ``create_programs(state)`` must reproduce the same ordered
children for the same ensemble configuration and restored state. An ensemble
whose program generation uses nondeterministic choices must save those choices
in its workflow state and reuse them while reconstructing the interrupted round.
A checkpointed :class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` over a
:class:`~divi.qprog.problems.BinaryOptimizationProblem` therefore needs a
reproducible decomposer: a seeded
:class:`~divi.qprog.problems.CommunityDecomposer` and partitioned portfolio
problems qualify, while arbitrary ``hybrid`` decomposers are rejected.

Each child is restored from the first source available. A validated
``program_completion.json`` is reused without rerunning. Otherwise a
:class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`
whose optimizer is a :class:`~divi.qprog.optimizers.CheckpointableOptimizer`
continues from its latest complete optimizer checkpoint. Missing, damaged, or
unsupported child state falls back to a fresh run. All paths dispatch the child
through the normal worker and batching lifecycle.

.. important::

   A fresh run refuses a directory that already contains an ensemble
   checkpoint. Call :meth:`~divi.qprog.ensembles.ProgramEnsemble.restore_state`
   or choose a new directory; silently mixing two workflow histories is not
   allowed. A checkpoint directory is owned by one running process; concurrent
   writers or restorers are not supported. Restore also requires an empty
   program map, so do not call ``create_programs()`` first.

When ``BatchMode.MERGED`` combines children into shared
backend submissions, Divi cannot attribute backend runtime to individual
programs. Recovered circuit accounting remains exact, but cumulative runtime
does not include the recovered children's share of an interrupted merged
round.

Custom ensembles with workflow state must implement
:meth:`~divi.qprog.ensembles.ProgramEnsemble.save_workflow_state` and
:meth:`~divi.qprog.ensembles.ProgramEnsemble.load_workflow_state` with an
explicit, validated format, as :class:`~divi.qprog.ensembles.lassqd.LASSQD`
does without pickle.

See :ref:`ensemble-checkpoint-layout` for the on-disk layout and
:doc:`resuming_long_runs` for optimizer compatibility and single-program
checkpoint behaviour.

Inspecting what happened
~~~~~~~~~~~~~~~~~~~~~~~~

After ``run()`` returns, three attributes describe the workflow:

- ``workflow_state`` — the latest state, converged or not.
- ``stop_reason`` — a :class:`~divi.qprog.ensembles.WorkflowStatus`: ``COMPLETE``,
  ``MAX_ROUNDS``, ``FAILED``, or ``CANCELLED``, and ``None`` before the first
  ``run()``.
- ``round_history`` — a tuple of immutable
  :class:`~divi.qprog.ensembles.RoundRecord` entries, one per round.

Each record carries the round number, program count, the round's circuit and
backend-runtime *deltas*, its elapsed ``wall_time``, a status, and — for a
failed round — the formatted exception:

.. skip: next

.. code-block:: python

   ensemble.run(max_rounds=5)

   print(ensemble.stop_reason)     # e.g. WorkflowStatus.MAX_ROUNDS
   for record in ensemble.round_history:
       print(record.number, record.circuit_count, record.wall_time, record.status)

``total_circuit_count`` and ``total_run_time`` remain lifetime totals across
every round and every run; the per-round deltas live in ``round_history``.
Starting a new ``run()`` resets the workflow state and round history but keeps
those lifetime totals. With ``BatchMode.MERGED``, programs share each backend
call, so each program's ``total_run_time`` gets an even share of the call's
reported run time. Circuits from a separate ``sample_solution()`` call count
towards the lifetime totals but belong to no round, so they appear in no
``RoundRecord``.

When a round fails — materialising its programs, executing them, or reducing
them — ``run()`` records the failed round and then *raises*, so ``FAILED`` is
something you catch, not something you find on a returned ensemble. The
exception is whatever the round raised, so catch broadly:

.. skip: next

.. code-block:: python

   try:
       ensemble.run(max_rounds=5)
   except Exception:
       failed = ensemble.round_history[-1]
       print(f"round {failed.number} failed: {failed.error}")

When a program fails, the ensemble stops the rest and cancels their cloud jobs.
A job is also cancelled when its submission, upload or polling fails for any
reason except the job ending, such as exhausting ``max_retries``. Each distinct
cause gets one failure panel, and the raised ``RuntimeError`` chains the
original error as ``__cause__``.

Divi does not cap sub-program width; backend limits apply when circuits run. On
:class:`~divi.backends.QoroService`, a circuit above the account's qubit limit
raises :exc:`~divi.exceptions.CircuitTooWideError`, which carries the limit:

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
already-materialised program map exactly once, and is the lower-level control
surface behind ``run()``. It can dispatch without blocking, and lets the caller
drive rounds:

.. skip: next

.. code-block:: python

   ensemble.create_programs()
   ensemble.run_one_round(blocking=False)
   # ... do other work ...
   ensemble.join()

If you materialise a program map yourself and then call ``run()``, that map is
used as the first round rather than being rebuilt — so calling
``create_programs()`` beforehand is safe. It just isn't needed: ``run()``
materialises each round for you.

See :ref:`ensemble-sample-solution` for how ``sampling_backend`` restricts
``blocking=False`` here.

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
merging circuits. Use ``max_batch_size`` to cap the number of circuits per flush:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BatchConfig

   # Flush as soon as 50 circuits are pending (partial flush)
   ensemble.run(batch_config=BatchConfig(max_batch_size=50))

At ``max_batch_size`` the coordinator flushes immediately. The limit controls
merge granularity, not the size of one program's submission.

**Cloud submission with one merged job**

Set ``max_concurrent_programs=-1`` to include the entire ensemble in one cloud
submission, bypassing the default 256-program barrier cap:

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BatchConfig

   # All programs run concurrently -> single merged backend submission.
   ensemble.run(
       batch_config=BatchConfig(max_concurrent_programs=-1),
   )

A positive integer caps concurrency. It can be combined with ``max_batch_size``:

.. skip: next

.. code-block:: python

   ensemble.run(
       batch_config=BatchConfig(
           max_concurrent_programs=20,   # how many programs run at once
           max_batch_size=1024,          # flush once this many circuits wait
       ),
   )

Values above 1024 warn; the explicit ``-1`` opt-in is silent.
``batch_config`` is fixed for the whole run while the program count can change
per round, so an ensemble that grows across rounds can hit the wait-for-all
barrier limit partway through.

**Disabling batching**

Pass ``BatchConfig(mode=BatchMode.OFF)`` to disable batching entirely:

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

Every ensemble accepts a ``reporting_level`` controlling how much live progress
is rendered. It is a :class:`~divi.qprog.ensembles.ReportingLevel`:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Level
     - Rows shown
   * - ``COMPACT``
     - Workflow/round, preparation, and batch rows. Successful program rows are
       hidden; failing ones are revealed so they stay diagnosable. The default.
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

The equivalent string works too — ``reporting_level="full"`` is accepted and
coerced — and an unrecognised value raises :class:`ValueError` rather than
silently falling back.

Setting the ``DIVI_DISABLE_PROGRESS`` environment variable to a truthy value
(``1``, ``true``, ``yes``, ``on``) suppresses progress output from standalone
programs and ensembles regardless of the level. Ordinary log
messages are unaffected, and round history is still retained.

The live view renders only in a terminal or Jupyter; see
:ref:`logging in batch jobs <reporting-without-a-terminal>` otherwise.

.. _ensemble-dry-run:

Inspecting an Ensemble Before Running It
----------------------------------------

:meth:`~divi.qprog.ensembles.ProgramEnsemble.dry_run` traverses every
sub-program without execution and raises ``RuntimeError`` until
``create_programs()`` has built them. Render the nested report with
:func:`~divi.pipeline.format_dry_run`, which auto-selects a layout from the
program count; pass ``style="compact"``, ``"grouped"``, or ``"verbose"`` to force
one:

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
``create_programs`` and ``aggregate_results``; override the state hooks for
adaptive rounds. A one-round subclass:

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
partition returns several candidate
bitstrings ranked by probability. An *aggregation strategy* stitches these
per-partition candidates into a single global solution. ``aggregate_results``
and ``get_top_solutions`` accept a ``strategy`` — an
:class:`~divi.qprog.ensembles.AggregationStrategy` — and default to
:class:`~divi.qprog.ensembles.BeamSearchStrategy`.

Beam search
~~~~~~~~~~~

:class:`~divi.qprog.ensembles.BeamSearchStrategy` explores candidates across
partitions one at a time, keeping the best partial solutions at each step. Graph,
QUBO and portfolio problems order the partitions so that each next one is the
most strongly coupled to those already visited, which lets the beam score
cross-partition terms early. It takes two parameters:

- ``beam_width`` — how many partial solutions are kept after each partition step
  (defaults to 256).
- ``n_partition_candidates`` — how many candidates to extract from each partition
  (defaults to 6).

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

With both settings equal to ``None``, the strategy requests up to
:math:`2^{20}` candidates per partition and keeps every resulting combination.
This is exhaustive when each measured candidate pool fits under that cap.

The two settings are independent, and either can be the larger one. With ``n_partition_candidates`` above ``beam_width``, each partition proposes many alternatives while the beam stays narrow. With ``beam_width`` above ``n_partition_candidates``, the beam holds *combinations* of per-partition choices, so across ``P`` partitions it can retain up to ``n_partition_candidates ** P`` of them.

Hierarchical aggregation
~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~divi.qprog.ensembles.HierarchicalStrategy` is a divide-and-conquer alternative:
partitions are split into groups of ``group_size``, each group is solved
independently with a beam of width ``max_per_group``, and the resulting group
pools are combined in a pairwise merge tree. Interactions spanning partitions
in *different* groups are only scored at merge time, not during per-group
pruning.

Its parameters are:

- ``group_size`` — partitions per group.
- ``k_per_partition`` — candidates fetched from each partition.
- ``max_per_group`` — solutions kept per group and per merge level.
- ``merge_width`` — limits how many solutions from each group are paired during a merge step, capping each merge's cost to ``merge_width`` squared. The default (``None``) uses all ``max_per_group`` entries.

``max_per_group`` also bounds how many solutions the strategy returns.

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

:class:`~divi.qprog.ensembles.PartitioningProgramEnsemble` exposes a
``get_top_solutions`` method that returns ranked
:class:`~divi.qprog.mixins.SolutionEntry` results, as a single program does;
``aggregate_results`` returns the first. ``bitstring`` assigns every decision
variable of the full problem, and ``prob`` multiplies the chosen partition
candidates' probabilities.

.. skip: next

.. code-block:: python

   from divi.qprog.ensembles import BeamSearchStrategy

   top_solutions = qaoa_partition.get_top_solutions(
       n=5, strategy=BeamSearchStrategy(beam_width=5, n_partition_candidates=10)
   )

   for rank, (bitstring, prob, solution, energy) in enumerate(top_solutions, 1):
       print(f"{rank}. Energy: {energy:.6f}, Probability: {prob:.3g}, Solution: {solution}")

The strategy's ``beam_width`` or ``max_per_group`` bounds how many solutions
exist; raise it for more.

For constrained problems such as maximum-weight matching, partition candidates
that are each valid can combine into an invalid solution. These are repaired,
or dropped with ``get_top_solutions(..., strict=True)``.

.. _ensemble-sample-solution:

Sampling from Pre-Trained Parameters
------------------------------------

:meth:`~divi.qprog.ensembles.ProgramEnsemble.sample_solution` applies a
program's :meth:`~divi.qprog.mixins.SolutionSamplingMixin.sample_solution` (see
:doc:`core_concepts`) to every sub-program in one call: it re-samples from
trained parameters and dispatches no expectation-value jobs. Sub-programs reuse
the ensemble's executor pool, merged batching, progress display and cancellation,
and none mutates its own optimizer-side state.

Two usage paths:

* ``params_per_program=None`` — each sub-program uses its own
  ``best_params``. After a prior ``run()`` on the same ensemble, just call
  ``ensemble.sample_solution(blocking=True)``.
* ``params_per_program={program_id: params, ...}`` — pass explicit
  per-partition parameters. Unknown program IDs raise :class:`ValueError`;
  program IDs present in the ensemble but missing from the dict fall back to
  that program's own ``best_params`` and emit a single
  :class:`UserWarning` listing all fallbacks (silence with
  ``suppress_strict_warning=True``).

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
and everything else on ``backend`` (see :doc:`core_concepts`). Backend selection
follows this precedence, for both a standalone program's ``sample_solution`` and
``ensemble.sample_solution``:

1. A one-call ``backend=...`` passed to ``sample_solution``.
2. The configured ``sampling_backend``.
3. The normal ``backend``.

An ensemble takes the same ``sampling_backend`` constructor argument — step 2 is
then the *ensemble's* ``sampling_backend``. Every sub-program must expose
``sample_solution`` once it is set — :meth:`~divi.qprog.ensembles.ProgramEnsemble.run`
raises ``TypeError`` upfront otherwise — and ``run`` trains every sub-program
before sampling any of them. Final measurements still participate in the
ensemble's merged batching, cancellation, progress reporting, and accounting.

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

A one-off re-sampling job can use a third backend without changing the
ensemble's persistent configuration:

.. skip: next

.. code-block:: python

   ensemble.sample_solution(
       backend=one_off_sampling_backend,
       blocking=True,
   )

In merged mode, every sub-program's final measurement is submitted together to
the selected backend, and each sub-program's own ``backend`` is restored once
``join()`` returns — including on failure and cancellation.

.. warning::

   :meth:`~divi.qprog.ensembles.ProgramEnsemble.run_one_round` splits the same
   way when ``sampling_backend`` is set, but only for ``blocking=True``:
   sampling needs training to finish first, so ``blocking=False`` raises
   ``ValueError``.

Next Steps
----------

- :doc:`backends` — backend configuration.
- :doc:`resuming_long_runs` — checkpointing and restoring individual programs
  and complete ensemble workflows.
- :doc:`visualization` — result visualisation, including :meth:`~divi.qprog.ensembles.VQEHyperparameterSweep.visualize_results`.
