Resuming Long-Running or Interrupted Runs
=========================================

Checkpointing saves program state to disk via
:class:`~divi.qprog.checkpointing.CheckpointConfig` so you can resume after
interruptions, inspect intermediate progress, or raise ``max_iterations`` after
a reload. It covers both individual
:class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`
runs and complete :class:`~divi.qprog.ensembles.ProgramEnsemble` workflows.

Overview
--------

On each checkpoint, Divi writes **program** state and **optimizer** state. That enables you to:

- **Resume interrupted runs** — continue from the last saved iteration
- **Debug** — inspect intermediate parameters and losses on disk
- **Chunk long jobs** — stop and restart without re-running from scratch
- **Raise iteration caps** — increase ``max_iterations`` after :meth:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm.load_state`
- **Resume ensemble rounds** — restore workflow state, accounting, and eligible
  child optimizers without repeating completed rounds

Checkpointing needs an optimizer that can restore its state, that is, a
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

To have Divi pick a timestamped checkpoint directory:

.. invisible-code-block: python

   vqe = VQE(problem, ansatz=HartreeFockAnsatz(), n_layers=2,
             max_iterations=10, optimizer=MonteCarloOptimizer(), backend=MaestroSimulator())

.. code-block:: python

   # Creates a directory like "checkpoint_20250115_143022_123456"
   config = CheckpointConfig.with_timestamped_dir()
   vqe.run(checkpoint_config=config)

Or with a checkpoint interval:

.. invisible-code-block: python

   # Both examples can start within the same second, i.e. in the same directory.
   shutil.rmtree(config.checkpoint_dir)
   vqe = VQE(problem, ansatz=HartreeFockAnsatz(), n_layers=2,
             max_iterations=10, optimizer=MonteCarloOptimizer(), backend=MaestroSimulator())

.. code-block:: python

   config = CheckpointConfig.with_timestamped_dir(checkpoint_interval=5)
   vqe.run(checkpoint_config=config)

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

**Important**: Checkpoints store **runtime state**, not the problem configuration, so you must provide the original constructor arguments (problem, ansatz, etc.). A QAOA run with a ``cost_scale_fn`` resumes only with the same function. A resumed run keeps checkpointing into the original directory.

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

Complete Example: :class:`~divi.qprog.algorithms.QAOA` with Checkpointing
--------------------------------------------------------------------------

Here's a complete example showing checkpointing with :class:`~divi.qprog.algorithms.QAOA`:

.. code-block:: python

   import networkx as nx
   from pathlib import Path
   from divi.qprog.algorithms import QAOA
   from divi.qprog.problems import MaxCliqueProblem
   from divi.qprog.checkpointing import CheckpointConfig
   from divi.qprog.optimizers import PymooOptimizer, PymooMethod
   from divi.backends import MaestroSimulator

   # Create problem
   G = nx.bull_graph()
   checkpoint_dir = Path("qaoa_checkpoints")

   # Initial run - first half
   qaoa1 = QAOA(
       MaxCliqueProblem(G),
       n_layers=2,
       optimizer=PymooOptimizer(method=PymooMethod.CMAES, population_size=10),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   # Run with checkpointing
   qaoa1.run(checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir))

   # Later: Resume from checkpoint
   qaoa2 = QAOA.load_state(
       checkpoint_dir=checkpoint_dir,
       backend=MaestroSimulator(),
       problem=MaxCliqueProblem(G),  # Must provide original problem
       n_layers=2,
   )

   # Continue optimization
   qaoa2.max_iterations = 20  # Raise the cumulative target beyond the saved run
   qaoa2.run()

   # Access results
   print(f"Best loss: {qaoa2.best_loss}")
   best = qaoa2.get_top_solutions(n=1, include_decoded=True)[0]
   print(f"Solution: {best.decoded}")

Managing Checkpoints
--------------------

Listing Checkpoints
^^^^^^^^^^^^^^^^^^^

List the checkpoints in a directory, sorted by iteration:

.. skip: next

.. code-block:: python

   from divi.qprog.checkpointing import list_checkpoints

   checkpoints = list_checkpoints(Path("my_checkpoints"))
   for checkpoint in checkpoints:
       print(f"Iteration {checkpoint.iteration}: {checkpoint.path}")
       print(f"  Saved: {checkpoint.timestamp}")
       print(f"  Size: {checkpoint.size_bytes / 1024:.2f} KB")
       print(f"  Valid: {checkpoint.is_valid}")

Finding the Latest Checkpoint
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Get the path to the latest valid checkpoint:

.. skip: next

.. code-block:: python

   from divi.qprog.checkpointing import get_latest_checkpoint

   latest = get_latest_checkpoint(Path("my_checkpoints"))
   if latest:
       print(f"Latest checkpoint: {latest}")

Cleaning Up Old Checkpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Remove old checkpoints, keeping only the most recent N complete ones:

.. skip: next

.. code-block:: python

   from divi.qprog.checkpointing import cleanup_old_checkpoints

   # Keep only the 5 most recent checkpoints
   cleanup_old_checkpoints(Path("my_checkpoints"), keep_last_n=5)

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

Missing and damaged checkpoints raise
:class:`~divi.qprog.checkpointing.CheckpointNotFoundError` and
:class:`~divi.qprog.checkpointing.CheckpointCorruptedError`:

.. skip: next

.. code-block:: python

   from pathlib import Path

   from divi.qprog.algorithms import VQE, HartreeFockAnsatz
   from divi.qprog.checkpointing import (
       CheckpointCorruptedError,
       CheckpointNotFoundError,
   )
   from divi.backends import MaestroSimulator

   try:
       vqe = VQE.load_state(
           Path("my_checkpoints"),
           backend=MaestroSimulator(),
           problem=problem,
           ansatz=HartreeFockAnsatz(),
           n_layers=2,
       )
   except CheckpointNotFoundError as e:
       print(f"Checkpoint not found: {e}")
   except CheckpointCorruptedError as e:
       print(f"Checkpoint corrupted: {e}")

Limitations
-----------

- Checkpoints are **not portable** across different Python versions or library versions

Next Steps
----------

- :doc:`core_concepts` — parameters, ``best_params`` vs ``final_params``, and warm-starting
- :doc:`optimizers` — gradient sources, early stopping and optimizer results
- :doc:`program_ensembles` — ensemble round semantics, child eligibility, and
  custom workflow-state checkpointing
- :doc:`visualization` — trajectories using ``losses_history`` / ``param_history`` after long runs
- :doc:`../api_reference/qprog/checkpointing` — ``CheckpointConfig``, ``list_checkpoints``, and exceptions
