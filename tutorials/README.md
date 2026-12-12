# Divi Tutorials

This directory contains runnable Python examples demonstrating Divi's capabilities. Each example can be run independently, from a clone of the Divi repository, since the examples share a helper module in this directory.

## Quick Start

To run any example, point Python at the file from the repo root:

```bash
python tutorials/optimization/qaoa_graph_problems.py
```

### Backend flags

Tutorials that use `get_backend()` from `_backend.py` accept these CLI flags:

| Flag | Backend | Description |
| ------ | --------- | ------------- |
| `--local-maestro` (default) | `MaestroSimulator` | Local high-performance simulation |
| `--local-qiskit` | `QiskitSimulator` | Local Qiskit Aer simulation (needs the `aer` extra) |
| `--cloud-maestro` | `QoroService` | Qoro cloud backend |
| `--force-sampling` | — | Disable exact expectation values; use shot-based sampling instead |

```bash
python tutorials/optimization/qaoa_graph_problems.py --local-maestro
python tutorials/optimization/qaoa_graph_problems.py --cloud-maestro
python tutorials/optimization/qaoa_graph_problems.py --local-qiskit --force-sampling
```

## Layout

```
tutorials/
├── optimization/         QAOA / PCE / partitioning on QUBO and graph problems
├── routing/              Constraint-Enhanced QAOA on TSP and CVRP
├── chemistry/            VQE, PySCF active-space solvers and LASSQD on molecules
├── dynamics/             Hamiltonian time evolution and trajectories
├── error_mitigation/     ZNE / QuEPP wrapped around a VQA loop
├── visualization/        Loss-landscape and parameter-space analysis tools
├── advanced/             BYO circuits, custom optimization, checkpointing
└── backends/             Qoro cloud and Qiskit backend integration
```

### `optimization/`

Two scaling axes: solver choice (QAOA vs PCE) and problem size (single program vs partitioned ensemble).

- **`qubo_qaoa_vs_pce.py`** — Solving the same QUBO with QAOA and PCE side by side
- **`qaoa_hubo.py`** — QAOA for Higher-Order Binary Optimization (HUBO) problems
- **`qaoa_partitioning.py`** — Partition a large problem into many sub-programs (graph, QUBO, and edge-based entry points). The QUBO path uses `CommunityDecomposer`, which needs the `qubo-decompose` extra
- **`qaoa_graph_problems.py`** — QAOA on max clique and max-weight matching
- **`qaoa_qdrift.py`** — QAOA with QDrift randomized Trotterization
- **`iterative_qaoa.py`** — Iterative QAOA with parameter interpolation vs standard QAOA
- **`qaoa_portfolio.py`** — Mean-variance portfolios: pick K assets under an ESG floor with XY-mixer QAOA, and choose weights on a grid with PCE, both checked against exhaustive search
- **`qaoa_portfolio_sectors.py`** — Sector-balanced portfolios (exactly 2 of 4 names in each of three sectors): one global XY ring with a sector penalty against a complete XY mixer inside each sector, started from a Dicke state per sector, with filter, repair and a random-plus-repair baseline

### `routing/`

- **`ce_qaoa_routing.py`** — Constraint-Enhanced QAOA on TSP (grid search → parameter transfer → repair) and CVRP (one-hot vs binary encoding, qubit projections, VRP file parser)

### `chemistry/`

- **`vqe_h2_molecule.py`** — VQE on H2: basic run plus grouping-strategy and shot-allocation comparisons
- **`vqe_fcisolver_n2.py`** — `VQEFCISolver` as PySCF's active-space solver: the N2 dissociation curve in CAS(6,6) against exact CASCI, natural occupations through PySCF's `make_rdm1`, and a second UCCSD layer at the stretched bond
- **`vqe_fcisolver_casscf_h2o.py`** — `VQEFCISolver` in PySCF's CASSCF for water: CASCI against CASSCF, the dipole moment and natural occupations through PySCF, and how sampling shots set the error of measured density matrices
- **`vqe_upccd_lih.py`** — `UpCCDAnsatz` against `UCCSDAnsatz` on LiH: parameter counts, energy and fidelity against the seniority-zero floor, and a start from CCSD pair amplitudes
- **`vqe_qcc_entanglers_h2.py`** — Choosing `QCCAnsatz` entanglers on H2: the default excitation entanglers, a pool of Pauli words ranked by energy gradient, and a single chosen entangler
- **`adapt_vqe_lih.py`** — `AdaptVQE` on LiH: the qubit-excitation, Pauli and CEO pools with one-operator and TETRIS growth, then the grown circuit reused as a fixed `AdaptAnsatz` along the bond
- **`vqe_hyperparameter_sweep.py`** — Hyperparameter sweeps across multiple molecules
- **`qsci_lih.py`** — `QSCI` on LiH (12 qubits): qDRIFT-sampled seed subspace, then expansion by second-order contribution, against exact FCI with the PT2 correction
- **`qsci_fcisolver_n2.py`** — `QSCISolver` as PySCF's active-space solver on N2 dissociation in 6-31G CAS(6,8): the VQE-sampled and grown subspaces against exact CASCI, with `<S^2>` of each final state
- **`lassqd_h4.py`** — `LASSQD` on a stretched H4 chain: compares an automatic fragmentation against an occupancy-based one to show how much the choice of split costs in correlation energy
- **`lassqd_ethylene_uvvis.py`** — Ethylene's π→π* excitation with single-fragment `LASSQD`: active orbitals by symmetry, state-averaged excitation energy and oscillator strength against PySCF, and NEVPT2

### `dynamics/`

- **`time_evolution.py`** — Hamiltonian time evolution: probabilities, observables, multi-observable groups, QDrift, and trajectories over many time points

### `error_mitigation/`

- **`error_mitigation.py`** — VQE compared four ways: noiseless, noisy, ZNE-mitigated, and QuEPP-mitigated

### `visualization/`

- **`viz_qaoa_pce_comparison.py`** — Compare QAOA and PCE loss landscapes: 1D scans, 2D scans, PCA scans with trajectory overlay
- **`viz_advanced_analysis.py`** — Interpolation scans, Hessian eigenvalue analysis, Fourier power spectra, gradient overlays, 3D surface plots, NEB minimum-energy paths

### `advanced/`

Escape hatches and specialized algorithms beyond the core QAOA/VQE flow: run circuits without a `QuantumProgram`, plug your own circuit into a VQA loop, train a quantum neural network, or save and resume long-running optimizations.

- **`standalone_pipeline.py`** — One-shot execution of PennyLane / Qiskit circuits through `CircuitPipeline` directly (no `QuantumProgram` wrapper, no optimization loop)
- **`custom_vqa.py`** — Bring your own circuit (PennyLane `QNode`/`QuantumScript` or Qiskit) to a VQA loop via `CustomVQA`, building from a toy observable up to data binding (`data` indices) and multi-argument QNNs (template feature maps + ansatz via `arg_shapes`/`data`, including nonlinear `IQPEmbedding`)
- **`qnn_classifier.py`** — Train a supervised quantum classifier with `QNN`: an `AngleEmbedding` feature map plus a `GenericLayerAnsatz`, scored by mean-squared error over a labeled feature batch
- **`checkpointing.py`** — Save and resume optimization runs

### `backends/`

- **`qasm_thru_service.py`** — Submit raw QASM circuits to the Qoro cloud
- **`characterize_maxcut_qubo.py`** — Get a regime/certificate + classical baseline before running QAOA, and skip optimization via the Qoro Characterization Service
- **`backend_properties_conversion.py`** — Converting Qiskit `BackendProperties` to a `BackendV2`

## Requirements

Clone the repository, then install Divi (from PyPI, or with `pip install -e .` inside the clone):

```bash
pip install qoro-divi
```

The `chemistry/` tutorials also need the `chem` extra:

```bash
pip install "qoro-divi[chem]"
```

## Demos

Longer multi-file programs with notebooks and data live in [`demos/`](../demos).

## Documentation

For comprehensive documentation and detailed explanations, see the
[Algorithms](https://divi.readthedocs.io/en/latest/algorithms/ground_state_energy_estimation_vqe.html)
and [Execution & Workflows](https://divi.readthedocs.io/en/latest/execution_workflows/core_concepts.html)
sections.

## Contributing

When adding new examples:

1. Drop the file into the folder that matches its primary topic (or open a new folder if it introduces a genuinely new documentation category).
2. Keep examples focused and self-contained.
3. Add clear docstrings explaining the example's purpose.
4. Update this README with a brief description under the right folder section.
5. **Register in `.github/scripts/run_examples.py`**: All tutorials are executed in CI to catch regressions — if a code change breaks a tutorial, the pipeline fails. To keep CI fast, tutorials run with reduced parameters (fewer iterations, smaller problems, lower shots). The runner copies tutorials to a temp directory, applies string patches, and runs them in parallel with per-tutorial timeouts.

   Every non-underscore `.py` file must appear in exactly one of these three lists (validated at startup), keyed by its **path relative to `tutorials/`** (e.g. `"optimization/qaoa_hubo.py"`):
   - `SKIP` — tutorials that cannot run in CI (e.g. need API keys)
   - `NO_PATCHES` — tutorials that run as-is (shots capped by `DIVI_CI_MAX_SHOTS`)
   - `TUTORIALS` — tutorials that need source patches (e.g. fewer iterations, smaller problems) and/or custom timeouts
