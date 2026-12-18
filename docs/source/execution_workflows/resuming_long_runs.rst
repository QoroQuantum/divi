Resuming Long-Running or Interrupted Runs
=========================================

Checkpointing saves program state to disk via
:class:`~divi.qprog.checkpointing.CheckpointConfig` so you can resume after
interruptions, inspect intermediate progress, or raise ``max_iterations`` after
a reload. It covers both individual
:class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`
runs and complete :class:`~divi.qprog.ensembles.ProgramEnsemble` workflows.
Each checkpoint writes program and optimizer state, so checkpointing needs an
optimizer that can restore its state, that is, a
:class:`~divi.qprog.optimizers.CheckpointableOptimizer` subclass.

Basic Usage
-----------

Saving Checkpoints
^^^^^^^^^^^^^^^^^^

To enable checkpointing, pass a :class:`~divi.qprog.checkpointing.CheckpointConfig` object to the ``run()`` method:

.. dashboard-example: checkpointing

.. code-block:: python

   from pathlib import Path
   from divi.qprog.algorithms import VQE, HartreeFockAnsatz
   from divi.qprog.checkpointing import CheckpointConfig
   from divi.qprog.optimizers import MonteCarloOptimizer
   from divi.qprog.problems import MolecularProblem
   from divi.backends import MaestroSimulator
   from pyscf import gto

   # Create a molecule
   mol = gto.M(atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr")
   problem = MolecularProblem.from_molecule(mol)

   # Create VQE program
   vqe = VQE(
       problem,
       ansatz=HartreeFockAnsatz(),
       n_layers=2,
       max_iterations=10,
       optimizer=MonteCarloOptimizer(),
       backend=MaestroSimulator(),
   )

   # Run with checkpointing enabled
   checkpoint_dir = Path("my_checkpoints")
   vqe.run(checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir))

A fresh run refuses a directory that already holds checkpoints; resume from it
(see below) or pick another directory.

A run always checkpoints its final iteration, however it ended, so nothing since
the last interval boundary is lost.

Checkpoint Interval
^^^^^^^^^^^^^^^^^^^

To save checkpoints less frequently, set ``checkpoint_interval``:

.. invisible-code-block: python

   import shutil

   # A fresh run refuses a directory that already holds checkpoints.
   shutil.rmtree(checkpoint_dir)
   vqe = VQE(problem, ansatz=HartreeFockAnsatz(), n_layers=2,
             max_iterations=10, optimizer=MonteCarloOptimizer(), backend=MaestroSimulator())

.. code-block:: python

   # Save checkpoint every 5 iterations
   vqe.run(
       checkpoint_config=CheckpointConfig(
           checkpoint_dir=checkpoint_dir,
           checkpoint_interval=5
       )
   )

Limiting Stored Checkpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``keep_last_n`` to keep only the newest N complete checkpoints:

.. invisible-code-block: python

   shutil.rmtree(checkpoint_dir)
   vqe = VQE(problem, ansatz=HartreeFockAnsatz(), n_layers=2,
             max_iterations=10, optimizer=MonteCarloOptimizer(), backend=MaestroSimulator())

.. code-block:: python

   vqe.run(
       checkpoint_config=CheckpointConfig(
           checkpoint_dir=checkpoint_dir,
           keep_last_n=3
       )
   )

The limit applies to each checkpoint folder separately: per depth for ``IterativeQAOA``, and per child program and round for ensembles.

Auto-Generated Checkpoint Directories
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``CheckpointConfig.with_timestamped_dir()`` picks a timestamped directory under
the working directory.

Loading and Resuming
--------------------

To resume from a checkpoint, use :meth:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm.load_state`:

.. code-block:: python

   from divi.qprog.algorithms import VQE

   # Load the latest checkpoint
   vqe_resumed = VQE.load_state(
       checkpoint_dir="my_checkpoints",
       backend=MaestroSimulator(),
       problem=problem,  # Must provide original problem configuration
       ansatz=HartreeFockAnsatz(),
       n_layers=2,
   )

   # Continue optimization
   vqe_resumed.max_iterations = 20  # Set new target
   vqe_resumed.run()

.. important::

   Checkpoints store **runtime state**. Pass the original constructor arguments
   (problem definition, ansatz, etc.) to ``load_state``. A QAOA run with a
   ``cost_scale_fn`` resumes only with the same function. A resumed run keeps
   checkpointing into the original directory.

Loading Specific Checkpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``load_state()`` loads the latest valid checkpoint by default. To load a specific one:

.. skip: next

.. code-block:: python

   # Load checkpoint from iteration 5
   vqe_resumed = VQE.load_state(
       checkpoint_dir="my_checkpoints",
       backend=MaestroSimulator(),
       subdirectory="checkpoint_005",  # Specific checkpoint subdirectory
       problem=problem,
       ansatz=HartreeFockAnsatz(),
       n_layers=2,
   )

.. _resuming-ensembles:

Ensemble Workflows
------------------

Ensembles use the same :class:`~divi.qprog.checkpointing.CheckpointConfig`, but
restore onto a newly constructed ensemble with ``restore_state()`` because its
constructor defines the workflow and problem configuration. See
:ref:`ensemble-checkpointing` for the save and restore example, child
eligibility, custom workflow-state hooks, and safety constraints, and
:ref:`ensemble-checkpoint-layout` for the on-disk layout.

Managing Checkpoints
--------------------

:func:`~divi.qprog.checkpointing.list_checkpoints`,
:func:`~divi.qprog.checkpointing.get_latest_checkpoint` and
:func:`~divi.qprog.checkpointing.cleanup_old_checkpoints` inspect and prune a
checkpoint directory.

Checkpoint Structure
--------------------

Each checkpoint is stored in a subdirectory with the following structure:

.. code-block:: text

   checkpoint_dir/
   ├── checkpoint_001/
   │   ├── program_state.json    # Program state (parameters, losses, etc.)
   │   └── optimizer_state.json  # Optimizer internal state
   ├── checkpoint_002/
   │   ├── program_state.json
   │   └── optimizer_state.json
   ├── ...
   └── program_completion.json   # Results of the finished run

``checkpoint_NNN`` holds resume state. ``program_completion.json`` holds the
program as the last ``run()`` or ``sample_solution()`` left it, including the
final sample.

:class:`~divi.qprog.algorithms.IterativeQAOA` nests the iterations per depth (``depth_01/checkpoint_001``, …) with one ``program_completion.json`` at the top. To load a specific iteration, pass its depth folder too: ``subdirectory="depth_02/checkpoint_003"``.

.. _ensemble-checkpoint-layout:

Ensemble checkpoint structure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

An ensemble checkpoint is organised by workflow round:

.. code-block:: text

   ensemble_checkpoint_dir/
   ├── round_001/
   │   ├── round_start.json       # Ordered child descriptors
   │   ├── round_completion.json  # Completed output and accounting
   │   ├── program_000/
   │   │   ├── checkpoint_.../       # Iterative VQA state
   │   │   └── program_completion.json # Finished child state
   │   └── program_001/
   │       └── ...
   └── round_002/
       ├── round_start.json
       └── ...

``round_start.json`` records the ordered program IDs and types the interrupted
round must reproduce (see :ref:`ensemble-checkpointing`). Each child directory
has the standalone layout. ``round_completion.json`` marks a completed round.

Error Handling
--------------

A missing or damaged checkpoint raises
:class:`~divi.qprog.checkpointing.CheckpointNotFoundError` or
:class:`~divi.qprog.checkpointing.CheckpointCorruptedError`.

Compatibility
-------------

Load a checkpoint with the Python and library versions that wrote it.

Next Steps
----------

- :doc:`core_concepts` — parameters, ``best_params`` vs ``final_params``, and warm-starting
- :doc:`optimizers` — gradient sources, early stopping and optimizer results
- :doc:`program_ensembles` — ensemble round semantics, child eligibility, and
  custom workflow-state checkpointing
- :doc:`visualization` — trajectories using ``losses_history`` / ``param_history`` after long runs
- :doc:`../api_reference/qprog/checkpointing` — ``CheckpointConfig``, ``list_checkpoints``, and exceptions
