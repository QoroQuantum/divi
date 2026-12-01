# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Demonstrates checkpointing for quantum programs and program ensembles.

This example shows how to:
- Save checkpoints during optimization
- Resume optimization from a checkpoint
- Adjust iteration targets after loading
- List and inspect checkpoints
- Sample directly from a checkpoint's parameters via ``sample_solution``
- Restore a completed ensemble without rerunning its children
"""

import shutil
from pathlib import Path

import numpy as np
import pennylane as qp

from divi.qprog.algorithms import VQE, HartreeFockAnsatz
from divi.qprog.checkpointing import (
    CheckpointConfig,
    get_latest_checkpoint,
    list_checkpoints,
)
from divi.qprog.ensembles import MoleculeTransformer, VQEHyperparameterSweep
from divi.qprog.optimizers import MonteCarloOptimizer
from divi.qprog.problems import MolecularProblem
from tutorials._backend import get_backend

if __name__ == "__main__":
    # Set up checkpoint directories
    checkpoint_dir = Path("checkpoint_demo")
    checkpoint_dir_interval = Path("checkpoint_demo_interval")
    ensemble_checkpoint_dir = Path("checkpoint_demo_ensemble")

    try:
        # Create molecule
        mol = qp.qchem.Molecule(
            symbols=["H", "H"], coordinates=np.array([(0, 0, 0), (0, 0, 0.5)])
        )
        problem = MolecularProblem.from_molecule(mol)

        # Initial run - save checkpoints every iteration
        print("=" * 60)
        print("Step 1: Initial optimization run with checkpointing")
        print("=" * 60)

        vqe1 = VQE(
            problem,
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
            optimizer=MonteCarloOptimizer(population_size=10),
            max_iterations=3,
            backend=get_backend(),
        )

        vqe1.run(checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir))
        print(f"Initial run completed: {vqe1.current_iteration} iterations")
        print(f"Best energy: {vqe1.best_loss:.6f}")

        # List all checkpoints
        print("\n" + "=" * 60)
        print("Step 2: Listing available checkpoints")
        print("=" * 60)

        checkpoints = list_checkpoints(checkpoint_dir)
        print(f"Found {len(checkpoints)} checkpoint(s):")
        for cp in checkpoints:
            print(
                f"  Iteration {cp.iteration}: {cp.path.name} ({cp.size_bytes / 1024:.2f} KB)"
            )

        # Get latest checkpoint details
        latest = checkpoints[-1]
        print("\nLatest checkpoint details:")
        print(f"  Iteration: {latest.iteration}")
        print(f"  Path: {latest.path.name}")
        print(f"  Saved: {latest.timestamp:%Y-%m-%d %H:%M:%S}")
        print(f"  Size: {latest.size_bytes / 1024:.2f} KB")
        print(f"  Valid: {latest.is_valid}")
        print(f"  Resumes from: {get_latest_checkpoint(checkpoint_dir).name}")

        # Resume from checkpoint
        print("\n" + "=" * 60)
        print("Step 3: Resuming optimization from checkpoint")
        print("=" * 60)

        vqe2 = VQE.load_state(
            checkpoint_dir=checkpoint_dir,
            backend=get_backend(),
            problem=problem,
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
        )

        print(f"Loaded state from iteration {vqe2.current_iteration}")
        print(f"Resumed best energy: {vqe2.best_loss:.6f}")

        # Continue optimization with more iterations
        vqe2.max_iterations = 6  # Extend from 3 to 6 total iterations
        vqe2.run()

        print(f"\nResumed run completed: {vqe2.current_iteration} total iterations")
        print(f"Final best energy: {vqe2.best_loss:.6f}")
        print(f"Total circuits run: {vqe2.total_circuit_count}")

        # Demonstrate checkpoint interval
        print("\n" + "=" * 60)
        print("Step 4: Checkpointing with interval (every 2 iterations)")
        print("=" * 60)

        vqe3 = VQE(
            problem,
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
            optimizer=MonteCarloOptimizer(population_size=10),
            max_iterations=5,
            backend=get_backend(),
        )

        vqe3.run(
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=checkpoint_dir_interval, checkpoint_interval=2
            )
        )

        checkpoints_interval = list_checkpoints(checkpoint_dir_interval)
        print(f"Checkpoints saved (every 2 iterations): {len(checkpoints_interval)}")
        for cp in checkpoints_interval:
            print(f"  Iteration {cp.iteration}")

        # Sample directly from a checkpoint without re-running optimization.
        # ``sample_solution`` runs only the final measurement step with the
        # trained parameters — no EXPECTATION jobs are dispatched.
        print("\n" + "=" * 60)
        print("Step 5: Sample from a checkpoint without retraining")
        print("=" * 60)

        vqe4 = VQE.load_state(
            checkpoint_dir=checkpoint_dir,
            backend=get_backend(),
            problem=problem,
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
        )
        vqe4.sample_solution(vqe4.best_params)
        print(f"Eigenstate from checkpoint: {vqe4.eigenstate}")
        print(f"Circuits used (measurement only): {vqe4.total_circuit_count}")

        print("\n" + "=" * 60)
        print("Step 6: Restore a completed program ensemble")
        print("=" * 60)

        transformer = MoleculeTransformer(base_molecule=mol, bond_modifiers=[0.0])
        sweep = VQEHyperparameterSweep(
            molecule_transformer=transformer,
            ansatze=[HartreeFockAnsatz()],
            optimizer=MonteCarloOptimizer(population_size=10),
            max_iterations=1,
            backend=get_backend(),
        )
        sweep.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=ensemble_checkpoint_dir)
        )

        restored_sweep = VQEHyperparameterSweep(
            molecule_transformer=transformer,
            ansatze=[HartreeFockAnsatz()],
            optimizer=MonteCarloOptimizer(population_size=10),
            max_iterations=1,
            backend=get_backend(),
        ).restore_state(ensemble_checkpoint_dir)
        restored_sweep.run()
        print(f"Restored rounds: {len(restored_sweep.round_history)}")
        print(f"Restored circuits: {restored_sweep.total_circuit_count}")

        print("\n" + "=" * 60)
        print("Checkpointing demo complete!")
        print("=" * 60)
    finally:
        # Clean up checkpoint directories
        for dir_path in [
            checkpoint_dir,
            checkpoint_dir_interval,
            ensemble_checkpoint_dir,
        ]:
            if dir_path.exists():
                shutil.rmtree(dir_path)
                print(f"Cleaned up: {dir_path}")
