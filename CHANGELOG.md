<!-- markdownlint-disable MD024 -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.17.1](https://github.com/QoroQuantum/divi/compare/v0.17.0...v0.17.1) (2026-12-21)


### 🐛 Fixed

* **deps:** allow qrmi 0.28 and 0.29 ([ebdab24](https://github.com/QoroQuantum/divi/commit/ebdab2459994542b49002f6dfab975f1a5ba3241))

## [0.17.0](https://github.com/QoroQuantum/divi/compare/v0.16.2...v0.17.0) (2026-12-21)

### ✨ Added

* **qprog:** add `AdaptVQE`, which grows its ansatz from a qubit-excitation, Pauli or CEO operator pool ([#110](https://github.com/QoroQuantum/divi/issues/110), [3b299cc](https://github.com/QoroQuantum/divi/commit/3b299cc)).
* **qprog:** add quantum-selected configuration interaction in `divi.qprog.ensembles.qsci`. `QSCI` grows a subspace from sampled bitstrings and diagonalises it classically, and `QSCISolver` runs it as a PySCF CASCI or CASSCF solver ([#108](https://github.com/QoroQuantum/divi/issues/108), [4df95a3](https://github.com/QoroQuantum/divi/commit/4df95a3), [022bc4c](https://github.com/QoroQuantum/divi/commit/022bc4c)).
* **vqe:** `VQEFCISolver` solves PySCF active spaces with VQE, `VQE.measure_rdms` returns spin-resolved reduced density matrices that `divi.hamiltonians.sum_spin_rdms` spin-sums, and `MolecularProblem.from_casci` accepts `mo_coeff`. `UpCCDAnsatz` starts from CCSD pair amplitudes, and `ReferenceStateAnsatz` is the base class for ansätze that prepare their own reference state ([6f54eea](https://github.com/QoroQuantum/divi/commit/6f54eea), [56ef18c](https://github.com/QoroQuantum/divi/commit/56ef18c), [c09508f](https://github.com/QoroQuantum/divi/commit/c09508f)).
* **optimizers:** add `RotosolveOptimizer`, which minimises the cost exactly along one parameter at a time. BFGS and L-BFGS-B take the loss and its gradient from one evaluation ([545cf74](https://github.com/QoroQuantum/divi/commit/545cf74), [5a3dc2d](https://github.com/QoroQuantum/divi/commit/5a3dc2d)).
* **qprog:** parameter-shift rules come from the circuit's gates, `ParameterSpace` exposes each parameter's frequencies, and starting populations span each parameter's period. A parameter whose frequencies are unknown is refused with the reason. **Breaking:** QAOA's `max_shift_evaluations_per_parameter` is removed, `QAOAProblem.mixer_parameter_frequency` defaults to `None`, `LUCJAnsatz` no longer declares frequencies, and `MonteCarloOptimizer` keeps its best sets by default and no longer wraps samples into `[0, 2π)` ([a5664b2](https://github.com/QoroQuantum/divi/commit/a5664b2), [c1f548c](https://github.com/QoroQuantum/divi/commit/c1f548c)).
* **qprog:** `run(budget=RunBudget(...))` on programs and ensembles ends training at a wall-clock or device-shot limit, and a reloaded run resumes the interrupted iteration. `RoundRecord.wall_time` records each round's elapsed seconds ([52a1eb9](https://github.com/QoroQuantum/divi/commit/52a1eb9), [3d5c1eb](https://github.com/QoroQuantum/divi/commit/3d5c1eb)).
* **qaoa:** `QAOA.characterize()` and `PartitioningProgramEnsemble.characterize()` characterise the problem and start from the recommended angles, for any diagonal `QAOAProblem`, which `BinaryOptimizationProblem.from_problem` converts. `cost_scale_fn` divides the cost layer by an energy scale such as `compute_cost_scale`, so `γ` does not depend on the units of the coefficients, and reports add `recommended_layers_for_sampling` and `uniform_p_ground`. **Breaking:** `CharacterizationResult.qaoa_initial_params()` requires `cost_scale` and returns a 1-D array ([#111](https://github.com/QoroQuantum/divi/issues/111), [35b69ce](https://github.com/QoroQuantum/divi/commit/35b69ce), [f799879](https://github.com/QoroQuantum/divi/commit/f799879), [9f907c0](https://github.com/QoroQuantum/divi/commit/9f907c0), [32a6140](https://github.com/QoroQuantum/divi/commit/32a6140), [c1f548c](https://github.com/QoroQuantum/divi/commit/c1f548c)).
* **qprog:** solutions are ranked, filtered, repaired and decoded as decision-variable assignments, without slack or ancilla qubits, and `feasibility="filter"` and `"repair"` rank by the objective without penalties. Repair now also improves portfolio, clique, independent set, vertex cover and matching samples with a local search. **Breaking:** `SolutionEntry.bitstring` is the assignment; `QAOA.solution`, `QAOA.solution_bitstring`, `PCE.solution` and `sort_by` are removed in favour of `get_top_solutions()`, where `n=None` returns every solution and `n=0` none; `PCE.n_vars` excludes slack; `repair_infeasible_bitstring` returns only the bitstring, in custom problems too (use `decode_fn` and `compute_energy` for the rest); and `IsingEncoding` takes `variable_qubits` instead of `decode_fn` ([#118](https://github.com/QoroQuantum/divi/issues/118), [f783c8e](https://github.com/QoroQuantum/divi/commit/f783c8e), [141e6fa](https://github.com/QoroQuantum/divi/commit/141e6fa), [cc9ad38](https://github.com/QoroQuantum/divi/commit/cc9ad38), [1e63b54](https://github.com/QoroQuantum/divi/commit/1e63b54), [9cac096](https://github.com/QoroQuantum/divi/commit/9cac096), [c35758d](https://github.com/QoroQuantum/divi/commit/c35758d)).
* **qprog:** `PartitioningProgramEnsemble` builds its sub-programs from a `program_factory`, returns `SolutionEntry` results with their probability, and `BeamSearchStrategy` and `HierarchicalStrategy` take `allow_skip=True` to let a partition keep its initial value. **Breaking:** `program_factory` replaces `quantum_routine`, `backend` and `optimizer` are keyword-only, results are no longer `(decoded, energy)` tuples, and custom `AggregationStrategy.aggregate` methods drop `top_n`, accept the candidate keyword arguments and return `(score, solution, probability)` ([#115](https://github.com/QoroQuantum/divi/issues/115), [71e60ef](https://github.com/QoroQuantum/divi/commit/71e60ef), [cf4f012](https://github.com/QoroQuantum/divi/commit/cf4f012), [16b8ca4](https://github.com/QoroQuantum/divi/commit/16b8ca4)).
* **problems:** `PortfolioSelectionProblem` takes `current_holdings` and `transaction_cost`, charging for each asset bought ([d697c22](https://github.com/QoroQuantum/divi/commit/d697c22)).
* **lassqd:** `SQDConfig.spin_closure` completes the subspace with spin partners, `LASSQD.spin_flip_states()` gives a high-spin run's lower-spin states, and `SQDState.bare_energy` leaves out the spin penalty. LUCJ circuits are seeded from ffsim's factorisation across all layers, with an optional refit, and `prepare_lucj` takes per-spin-channel layer counts, explicit orbital pairs and a `regularization` weight. **Breaking:** fragment orbitals must be ordered doubly occupied, singly occupied, virtual; `SQDState` requires `bare_energy`; and custom `AmplitudeSeededAnsatz` subclasses must accept `n_layers` in `params_from_amplitudes` and return parameters for every layer ([f3c818a](https://github.com/QoroQuantum/divi/commit/f3c818a), [db2c824](https://github.com/QoroQuantum/divi/commit/db2c824), [c01b12a](https://github.com/QoroQuantum/divi/commit/c01b12a), [8aa6db9](https://github.com/QoroQuantum/divi/commit/8aa6db9), [1ecb7de](https://github.com/QoroQuantum/divi/commit/1ecb7de)).
* **pipeline:** gradients and Hessians of every loss are computed through the measured expectation values, by adjoint jobs or the parameter-shift rule, and work with QuEPP and with PCE under error mitigation. Shot-noise variance is propagated through ZNE, QuEPP, twirling and data batches, so shot-adaptive optimisers work under mitigation. This corrects the gradients of supervised losses, `fit_bias` and custom loss reductions. **Breaking:** `CircuitPipeline.run_vjp` becomes `run_gradient`; `GradientMethod.PARAMETER_SHIFT` becomes `PROGRAM`; `evaluate(return_variance=True)` and `cost_variance` carry covariances, and `cost_variance` is `nan` with a warning where unavailable; `RosalinOptimizer` refuses non-linear losses, and the pullback metric custom data-binding reductions; and subclasses overriding `_evaluate_cost_param_sets` must override `_score_losses` and `_compute_loss_curvature` instead of `_loss_gradient_by_observable` ([ac8c8f0](https://github.com/QoroQuantum/divi/commit/ac8c8f0), [881256b](https://github.com/QoroQuantum/divi/commit/881256b), [a41799a](https://github.com/QoroQuantum/divi/commit/a41799a), [169ec64](https://github.com/QoroQuantum/divi/commit/169ec64), [c58f3cd](https://github.com/QoroQuantum/divi/commit/c58f3cd), [43efd00](https://github.com/QoroQuantum/divi/commit/43efd00), [3b299cc](https://github.com/QoroQuantum/divi/commit/3b299cc)).
* **circuits:** `divi.circuits.qiskit_to_meta` converts a Qiskit circuit for sampling or expectation values, including gates such as `ecr` and the barriers of `measure_all()`, and sampled keys cover exactly the measured wires in measurement order. **Breaking:** partial or reordered measurements return narrower keys, and `TrotterizationResult.synthesize_evolution` drops `basis_gates` ([0c7964d](https://github.com/QoroQuantum/divi/commit/0c7964d), [8a4e009](https://github.com/QoroQuantum/divi/commit/8a4e009), [e6e2b0f](https://github.com/QoroQuantum/divi/commit/e6e2b0f), [de184ec](https://github.com/QoroQuantum/divi/commit/de184ec), [9ae14e5](https://github.com/QoroQuantum/divi/commit/9ae14e5)).
* **backends:** `divi.qasm` checks circuits as the Qoro Service reads them and refuses parameter names the cloud would substitute elsewhere. Failed jobs carry the service's error code and message, an unknown job status raises `UnknownJobStatusError` and leaves the job running, and a rejected gradient job switches to parameter-shift. Histograms arrive in the qhist format, and result pages that miss rows raise. **Breaking:** `is_valid_qasm` and `validate_qasm_count_qubits` are removed, `validate_qasm` takes a `simulator` flag instead of `parameters` and raises `ValueError`, and `QoroService.submit_circuits` drops `job_type` ([4936aea](https://github.com/QoroQuantum/divi/commit/4936aea), [94f575a](https://github.com/QoroQuantum/divi/commit/94f575a), [6780fd1](https://github.com/QoroQuantum/divi/commit/6780fd1), [3be8c7d](https://github.com/QoroQuantum/divi/commit/3be8c7d), [812a5dc](https://github.com/QoroQuantum/divi/commit/812a5dc), [44d3195](https://github.com/QoroQuantum/divi/commit/44d3195)).
* **backends:** `divi-config-helper` edits one set of device options for every QPU system and one for every simulator cluster, checks values as they are typed, and flags a saved target the API key cannot use. **Breaking:** a `job_config` passed to `QoroService` replaces the saved one instead of merging into it, `QORO_API_KEY` in the environment takes precedence over `.env`, and 0.16.x cannot read a file saved by 0.17.0 ([df0030f](https://github.com/QoroQuantum/divi/commit/df0030f), [7641441](https://github.com/QoroQuantum/divi/commit/7641441), [ab8118e](https://github.com/QoroQuantum/divi/commit/ab8118e), [e73d054](https://github.com/QoroQuantum/divi/commit/e73d054), [24d7b8c](https://github.com/QoroQuantum/divi/commit/24d7b8c), [5191381](https://github.com/QoroQuantum/divi/commit/5191381)).

### 🐛 Fixed

* **backends:** `QRMIBackend` leaves backend selection to the Maestro server as `MaestroSimulator` does, sends `optimization_candidates` as automatic selection, and raises `ValueError` for candidates the server cannot honour ([df18757](https://github.com/QoroQuantum/divi/commit/df18757), [0e3d3b9](https://github.com/QoroQuantum/divi/commit/0e3d3b9)).
* **qem:** ZNE folds are separated by barriers, so a compiler cannot cancel them. Scale factors that fold to fewer than two distinct scales raise before any circuit runs, and ZNE warns when extrapolation amplifies errors. **Breaking:** a hand-built pipeline must place every error-mitigation stage before `MeasurementStage` ([0e3d3b9](https://github.com/QoroQuantum/divi/commit/0e3d3b9), [f681117](https://github.com/QoroQuantum/divi/commit/f681117), [48035ab](https://github.com/QoroQuantum/divi/commit/48035ab), [28fd505](https://github.com/QoroQuantum/divi/commit/28fd505)).
* **pipeline:** a plain evaluation no longer reuses an estimator-sampled plan, and sampling a circuit without classical bits, or reading raw counts of an observable that needs several bases, raises ([5684a6e](https://github.com/QoroQuantum/divi/commit/5684a6e), [48035ab](https://github.com/QoroQuantum/divi/commit/48035ab), [fefe107](https://github.com/QoroQuantum/divi/commit/fefe107)).
* **vqe:** `QCCAnsatz` applies one rotation per spin-conserving excitation, so it can lower the energy below Hartree-Fock. `MoleculeTransformer` reads bond deltas in the molecule's own unit and aligns variants to its pose, and `VQE` exposes its `problem`. **Breaking:** the QCC circuit and parameter count change, it rejects an odd qubit count or an odd electron count with no spin split, and deltas for Angstrom-defined molecules were read as Bohr ([084dfbb](https://github.com/QoroQuantum/divi/commit/084dfbb), [c09508f](https://github.com/QoroQuantum/divi/commit/c09508f), [dbbf7c2](https://github.com/QoroQuantum/divi/commit/dbbf7c2), [a4c68de](https://github.com/QoroQuantum/divi/commit/a4c68de)).
* **qprog:** QNN `predict` returns the training labels, QNN and `CustomVQA` load for inference without training data, and `CustomVQA` takes an `observable` for Qiskit circuits. **Breaking:** `CustomVQA` merges `data_arg` and `data_param_indices` into `data`, and `param_shape` follows NumPy's reshape ([48035ab](https://github.com/QoroQuantum/divi/commit/48035ab), [6bbf58f](https://github.com/QoroQuantum/divi/commit/6bbf58f)).
* **problems:** TSP and CVRP rankings merge equivalent routes, `best_loss` is the penalised route cost, binary CVRP no longer penalises spare capacity, `MaxCutProblem` and `MaxWeightCycleProblem` rank samples by objective, and `local_search=True` no longer skips a custom composer. **Breaking:** `CVRPProblem` drops `capacity_penalty_weight`; `MaxWeightCycleProblem` drops its constrained mixer, scales its penalty to the edge weights and rejects non-positive weights and self-loops; binary problems reject non-finite coefficients and non-binary bitstrings ([7a399b7](https://github.com/QoroQuantum/divi/commit/7a399b7), [9cac096](https://github.com/QoroQuantum/divi/commit/9cac096), [bde36cd](https://github.com/QoroQuantum/divi/commit/bde36cd), [6bbf58f](https://github.com/QoroQuantum/divi/commit/6bbf58f)).
* **optimizers:** `optimize_result` holds the best parameters and loss after early stops and cancellations, with consistent `nfev`, `njev` and `gradient_method`. A run with no finite loss reports it instead of raising, QNG stops at its best iterate with a warning instead of raising, and `StopReason` gains `SHOT_BUDGET_EXHAUSTED` and `NON_FINITE`. **Breaking:** `success` is `True` only when a convergence test passes, `fun` is a float, and `nit` is removed in favour of `current_iteration` ([e866960](https://github.com/QoroQuantum/divi/commit/e866960), [92dfa80](https://github.com/QoroQuantum/divi/commit/92dfa80), [eb0c6eb](https://github.com/QoroQuantum/divi/commit/eb0c6eb)).
* **optimizers:** the Fubini–Study metric layers blocks by circuit dependency and the metric pipelines have distinct cache keys, `RosalinOptimizer` measures its final iterate at the backend's shots, and a shared `EarlyStopping` instance resets at the start of each run ([6638739](https://github.com/QoroQuantum/divi/commit/6638739), [afaedac](https://github.com/QoroQuantum/divi/commit/afaedac), [4c7f30d](https://github.com/QoroQuantum/divi/commit/4c7f30d), [545cf74](https://github.com/QoroQuantum/divi/commit/545cf74)).
* **qprog:** one Ctrl+C no longer cancels later runs, and a sub-program can be called directly after its ensemble finishes. **Breaking:** `QoroService.poll_job_status` cancels the job on an aborted wait even with a `cancellation_event`, unless `cancel_on_abort=False` ([5647b8a](https://github.com/QoroQuantum/divi/commit/5647b8a), [fa92cb4](https://github.com/QoroQuantum/divi/commit/fa92cb4)).
* smaller fixes: warnings point at the caller's line, `enable_logging` no longer duplicates lines and logs per-iteration progress at `DEBUG`, dry-run errors keep their type, PCA plots honour `vmin`/`vmax`, an empty `.env` key falls back to the environment, and concurrent processes no longer cache a kernel that can segfault when loaded ([fda7a45](https://github.com/QoroQuantum/divi/commit/fda7a45), [b86cca1](https://github.com/QoroQuantum/divi/commit/b86cca1), [c35758d](https://github.com/QoroQuantum/divi/commit/c35758d), [9c71e9c](https://github.com/QoroQuantum/divi/commit/9c71e9c)).

### 🔄 Changed

* **qprog:** checkpointing is consolidated for programs, optimisers and ensembles: resuming keeps the interval and is not blocked by a half-written checkpoint, `CheckpointConfig` gains `keep_last_n`, and corrupt files raise `CheckpointCorruptedError`. **Breaking:** checkpoints from 0.16.x no longer load; `CheckpointConfig()` no longer stops checkpointing, and `checkpoint_interval` no longer accepts `None`; `get_checkpoint_info` and `resolve_checkpoint_path` are removed, and `list_checkpoints` returns an empty list for a missing directory; custom optimisers that checkpoint must subclass `CheckpointableOptimizer`, which replaces `supports_checkpointing`; custom ensembles override `save_workflow_state` and `load_workflow_state`; `MonteCarloState` and `PymooState` are private; and a direct `optimize()` call defaults to 10 iterations for every optimiser and rejects fewer than 1 ([d16c743](https://github.com/QoroQuantum/divi/commit/d16c743), [b478911](https://github.com/QoroQuantum/divi/commit/b478911), [2878642](https://github.com/QoroQuantum/divi/commit/2878642), [6bbf58f](https://github.com/QoroQuantum/divi/commit/6bbf58f), [a4c68de](https://github.com/QoroQuantum/divi/commit/a4c68de), [b15be27](https://github.com/QoroQuantum/divi/commit/b15be27), [8691417](https://github.com/QoroQuantum/divi/commit/8691417), [6ea5e37](https://github.com/QoroQuantum/divi/commit/6ea5e37), [378d0b3](https://github.com/QoroQuantum/divi/commit/378d0b3), [7f6b607](https://github.com/QoroQuantum/divi/commit/7f6b607), [c1f548c](https://github.com/QoroQuantum/divi/commit/c1f548c)).
* **pipeline:** stage results are reduced through a coordinate table, and Pauli terms are grouped natively, so large observables no longer run out of memory; group counts can differ slightly. **Breaking:** `Stage.reduce` takes `(results, env, token, *, key)`; `reduces_axis` and `post_reduce` are removed; `evaluate`'s `preserve_keys` and `axes_to_preserve` move to `evaluate_by_branch`; `MetaCircuit.set_param_group_shots` is removed and `set_group_shots` takes one mapping per parameter set; `extract_param_set_idx`, `group_by_base_key`, `reduce_mean`, `reduce_merge_histograms`, `reduce_postprocess_ordered` and `strip_axis_from_label` are no longer exported; and a custom `execute_fn` on the backend-expectation path returns dicts keyed by Pauli term ([1312ef7](https://github.com/QoroQuantum/divi/commit/1312ef7), [3eb119f](https://github.com/QoroQuantum/divi/commit/3eb119f)).
* **qprog:** `LUCJAnsatz` moves its Jordan-Wigner signs from the circuit onto the measured observables, which shortens the circuit. **Breaking:** code that measures its circuits directly must pass observables through `transform_observable` ([6c3440a](https://github.com/QoroQuantum/divi/commit/6c3440a)).
* errors and signatures are simplified, and explicit PCE `params` are checked against `n_params`. **Breaking:** `ProgramEnsemble.get_top_solutions` is removed (partitioning ensembles keep theirs); a failed or cancelled characterisation job raises `JobFailedError` or `JobCancelledError`; `qscript_to_meta` drops `was_multi_obs`; `PipelineEnv` requires a tuple for `estimator_samples`; and `QuEPP.compute_eta` and `evaluate_symbolic_weights` are private ([748c903](https://github.com/QoroQuantum/divi/commit/748c903), [adb233d](https://github.com/QoroQuantum/divi/commit/adb233d), [dcffedc](https://github.com/QoroQuantum/divi/commit/dcffedc), [990b10a](https://github.com/QoroQuantum/divi/commit/990b10a), [7eb4e02](https://github.com/QoroQuantum/divi/commit/7eb4e02), [047e10e](https://github.com/QoroQuantum/divi/commit/047e10e), [881256b](https://github.com/QoroQuantum/divi/commit/881256b)).
* **performance:** faster Maestro batching, sampling, counts conversion, circuit and Hamiltonian preparation, large SQD subspaces, portfolio, TSP and QUBO post-processing, checkpoints and progress reporting; optional packages load on use ([#113](https://github.com/QoroQuantum/divi/issues/113), [6331224](https://github.com/QoroQuantum/divi/commit/6331224), [6037679](https://github.com/QoroQuantum/divi/commit/6037679), [5ab4240](https://github.com/QoroQuantum/divi/commit/5ab4240), [5f15bfb](https://github.com/QoroQuantum/divi/commit/5f15bfb), [917091e](https://github.com/QoroQuantum/divi/commit/917091e), [323b406](https://github.com/QoroQuantum/divi/commit/323b406), [3efb9ff](https://github.com/QoroQuantum/divi/commit/3efb9ff), [17f02e3](https://github.com/QoroQuantum/divi/commit/17f02e3), [c58ef65](https://github.com/QoroQuantum/divi/commit/c58ef65), [0bae07a](https://github.com/QoroQuantum/divi/commit/0bae07a), [30bb9d0](https://github.com/QoroQuantum/divi/commit/30bb9d0), [5ec97be](https://github.com/QoroQuantum/divi/commit/5ec97be), [5c80917](https://github.com/QoroQuantum/divi/commit/5c80917)).

### 🔧 Internal

* **deps:** `qoro-maestro` is pinned to `==0.3.20` (from `0.3.15`), `dill` is dropped, and development dependency floors are raised ([6960c29](https://github.com/QoroQuantum/divi/commit/6960c29), [6331224](https://github.com/QoroQuantum/divi/commit/6331224), [df18757](https://github.com/QoroQuantum/divi/commit/df18757), [0bae07a](https://github.com/QoroQuantum/divi/commit/0bae07a), [5c80917](https://github.com/QoroQuantum/divi/commit/5c80917)).

### 📝 Documentation

* add PySCF, UpCCD, QCC and LASSQD chemistry tutorials, extend the portfolio tutorial with sector quotas, and fix the partitioned portfolio demo returning a worse-than-empty portfolio ([#109](https://github.com/QoroQuantum/divi/issues/109), [#116](https://github.com/QoroQuantum/divi/issues/116), [c64265f](https://github.com/QoroQuantum/divi/commit/c64265f), [e91320b](https://github.com/QoroQuantum/divi/commit/e91320b), [f834cad](https://github.com/QoroQuantum/divi/commit/f834cad), [0a3b31e](https://github.com/QoroQuantum/divi/commit/0a3b31e)).
* add QSCI and `divi-config-helper` pages, consolidate the guides, correct inaccurate claims and warn that parity PCE encodings cannot select few variables ([#117](https://github.com/QoroQuantum/divi/issues/117), [be91169](https://github.com/QoroQuantum/divi/commit/be91169), [c039a1c](https://github.com/QoroQuantum/divi/commit/c039a1c), [047e10e](https://github.com/QoroQuantum/divi/commit/047e10e), [6b79ac0](https://github.com/QoroQuantum/divi/commit/6b79ac0), [b74578f](https://github.com/QoroQuantum/divi/commit/b74578f), [6fe7162](https://github.com/QoroQuantum/divi/commit/6fe7162), [e5dfacf](https://github.com/QoroQuantum/divi/commit/e5dfacf)).

## [0.16.2](https://github.com/QoroQuantum/divi/compare/v0.16.1...v0.16.2) (2026-11-19)

### ✨ Added

* **lassqd:** add `prepare_lucj`, a CCSD-seeded LUCJ circuit for a single `MolecularProblem` ([a9a617c](https://github.com/QoroQuantum/divi/commit/a9a617c)).

### 🐛 Fixed

* **backends:** `QoroService` sends POSTs on a fresh connection and retries gateway errors on reads, so a stale socket or a gateway blip no longer fails a job ([09590aa](https://github.com/QoroQuantum/divi/commit/09590aa)).
* **problems:** `PortfolioSelectionProblem` with `use_constrained_mixer=True` leaves the cardinality penalty out of `cost_hamiltonian`, which the XY mixer already enforces ([#105](https://github.com/QoroQuantum/divi/issues/105), [4da1a6c](https://github.com/QoroQuantum/divi/commit/4da1a6c)).

### 🔧 Internal

* save the uv cache only from the full test matrix ([8336f82](https://github.com/QoroQuantum/divi/commit/8336f82)).

## [0.16.1](https://github.com/QoroQuantum/divi/compare/v0.16.0...v0.16.1) (2026-11-18)

### 🐛 Fixed

* **problems:** graph partitioners split weighted graphs k-way and merge small neighbouring clusters, QUBO decomposition groups variables along their couplings, and `MaxCutProblem` counts edge weights. The constrained mixers of `MaxIndependentSetProblem`, `MinVertexCoverProblem` and `MaxCliqueProblem` are applied as gates, so their cost grows with node degree instead of as `2^degree`. **Breaking:** ensemble checkpoints from 0.16.0 may not resume, and `MaxWeightMatchingProblem` drops `seed`, requires `penalty_weight` above 1 and `max_edges_per_partition` of at least 2, and defaults `partition_algorithm` to `"spectral"` ([3002ed0](https://github.com/QoroQuantum/divi/commit/3002ed0)).
* **problems:** the constrained portfolio mixer applies its XY ring edges in ring order, so angles from `qaoa_initial_params()` run the circuit they were computed for. **Breaking:** `build_block_xy_mixer_graph` becomes `build_block_xy_mixer_edges` and returns an ordered edge list ([a351ea4](https://github.com/QoroQuantum/divi/commit/a351ea4)).
* **backends:** `QoroService` splits uploads by circuit count and encodes each request's observables separately, so expectation-value jobs spanning several requests no longer fail with `KeyError`. **Breaking:** a user-supplied `circuit_ham_map` must cover every circuit exactly once ([260eab3](https://github.com/QoroQuantum/divi/commit/260eab3)).
* **deps:** require `qiskit>=2.6.1`; Qiskit 2.6.0 cannot be imported alongside `qoro-maestro` 0.3.15 on Linux ([b0caff2](https://github.com/QoroQuantum/divi/commit/b0caff2)).

### 🔧 Internal

* **deps:** `qoro-maestro` is pinned to `==0.3.15` (from `0.3.14`) ([bffb92b](https://github.com/QoroQuantum/divi/commit/bffb92b)).
* publish nightlies from the release workflow ([81e954b](https://github.com/QoroQuantum/divi/commit/81e954b)).

## [0.16.0](https://github.com/QoroQuantum/divi/compare/v0.15.1...v0.16.0) (2026-11-11)

### ✨ Added

* **backends:** add `QRMIBackend`, which runs circuits on Maestro and IBM resources managed by QRMI. Maestro circuits are built from the same `MaestroConfig` and per-circuit seeds as `MaestroSimulator`, with noise models, statevectors, adjoint VJPs, cancellation and session renewal. IBM batches are compiled for the device and sampled, tuned by a `device_config` of the IBM keys `QoroService` takes. A failed task raises `QRMITaskFailedError`. Install it with the new `qrmi` extra, Linux only, which brings QRMI 0.27 and what IBM resources need ([#103](https://github.com/QoroQuantum/divi/issues/103), [fb472c3](https://github.com/QoroQuantum/divi/commit/fb472c3), [525337b](https://github.com/QoroQuantum/divi/commit/525337b)).
* **backends:** `MaestroSimulator.statevector()` returns a circuit's output amplitudes and `expectation_value()` the expectation of a `SparsePauliOp`; `statevector` raises `ValueError` when a noise model is configured ([4e3a340](https://github.com/QoroQuantum/divi/commit/4e3a340)).
* **backends:** add `divi-config-helper`, a terminal screen for choosing a default Qoro Service target and its device or Maestro options. `QoroService()` starts from the saved file, and `use_saved_defaults=False` ignores it. Textual is now a core dependency. Device options are validated by the service alone, so an option no vendor accepts surfaces as its `HTTPError` instead of a local `ValueError`, and `QPUSystem` and `SimulatorCluster` lose their `access_level` field ([598a515](https://github.com/QoroQuantum/divi/commit/598a515), [80ce5e9](https://github.com/QoroQuantum/divi/commit/80ce5e9)).
* **optimizers:** compute VQA gradients by adjoint differentiation. Scipy gradient optimisers on a noiseless `MaestroSimulator` take each gradient from one adjoint vector-Jacobian product instead of a `2N+1`-circuit parameter-shift batch, falling back to the shift rule elsewhere, and `QoroService` supports vector-Jacobian products through `submit_vjp` on services that accept cotangents. **Breaking:** subclasses overriding `_evaluate_cost_param_sets` must also override `_loss_gradient_by_observable` ([5aa0244](https://github.com/QoroQuantum/divi/commit/5aa0244), [f3fbf57](https://github.com/QoroQuantum/divi/commit/f3fbf57), [fb472c3](https://github.com/QoroQuantum/divi/commit/fb472c3)).
* **trajectory:** `TimeEvolutionTrajectory` takes a fixed Trotter step `dt` as an alternative to `n_steps`. With an observable, no QEM and a local `MaestroSimulator`, one program evolves the state through every time point in a single call; other backends still run each time point as its own program ([fbd5ab1](https://github.com/QoroQuantum/divi/commit/fbd5ab1)).
* **hamiltonians:** add StateDRIFT sampling to `QDrift` with `sampling_strategy="state_drift"` ([arXiv:2610.31515](https://arxiv.org/abs/2610.31515)), which chooses term probabilities from the initial state, observable and time of a `TimeEvolution` and falls back to weighted sampling with a warning when its expansion is unreliable. `sampling_strategy` also accepts a mapping from Pauli label to probability. **Breaking:** the Trotterisation strategies move to `divi.hamiltonians.trotterization`, and `TrotterizationStrategy.process_hamiltonian` and `TrotterSpecStage` take a `TrotterSpec` instead of a `SparsePauliOp` ([2d4557c](https://github.com/QoroQuantum/divi/commit/2d4557c), [b1723e1](https://github.com/QoroQuantum/divi/commit/b1723e1), [c31c3fc](https://github.com/QoroQuantum/divi/commit/c31c3fc)).
* **pipeline:** add classical shadows as grouping strategies: `"shadows"` measures each shot in a random Pauli basis, `"biased_shadows"` fits the bases to the observable's coefficients, and `"derandomised_shadows"` chooses them greedily from the observable. Each term is reweighted by its coverage probability so estimates stay unbiased, identity terms are split off exactly, and the cost variance and dry run account for snapshots that measured no term. Shadow strategies defer to backends that estimate expectation values exactly, with a warning. The pipelines guide gains a section on measuring observables with a sampling backend, and the dry run labels backend-evaluated expectation values as "analytic" ([8b07e93](https://github.com/QoroQuantum/divi/commit/8b07e93), [e85421b](https://github.com/QoroQuantum/divi/commit/e85421b), [c10a833](https://github.com/QoroQuantum/divi/commit/c10a833), [6ac0585](https://github.com/QoroQuantum/divi/commit/6ac0585)).
* **pce:** PCE takes an encoding object (`DenseEncoding`, `PolyEncoding` or `MultiBasisEncoding`) and measures through the standard `MeasurementStage`, so soft objectives get exact expectations and a gradient on expectation-value backends. The objective is chosen with `SoftObjective(alpha=...)` or `CVaRObjective(fraction=...)`, so the CVaR fraction can be set. `ProgressivePCE` ([arXiv:2602.17479](https://arxiv.org/abs/2602.17479)) raises `alpha` step by step until every variable is binarised, `BrickworkAnsatz` adds the Sciorilli et al. circuit, and `ScipyMethod.SLSQP` is available. **Breaking:** PCE drops `alpha`, `encoding_type`, `n_qubits` and `decode_parities_fn`, `PCECostStage` is removed, and earlier PCE checkpoints no longer load ([b2b09aa](https://github.com/QoroQuantum/divi/commit/b2b09aa), [25df77c](https://github.com/QoroQuantum/divi/commit/25df77c), [a91bf56](https://github.com/QoroQuantum/divi/commit/a91bf56)).
* **qprog:** add excited states to LASSQD. `SQDConfig.states` solves several eigenstates from one subspace, `StateAveragedOrbitalUpdate` and `FixedOrbitals` join the orbital updates, and state labels follow states across rounds and through crossings. With two fragments, states mix the fragments' spin multiplets by LAS state interaction, reporting energy, `<S²>` and charge-transfer weight. State-averaged updates keep the point group of a molecule built with `symmetry=True` ([9fa50b1](https://github.com/QoroQuantum/divi/commit/9fa50b1), [72aa039](https://github.com/QoroQuantum/divi/commit/72aa039), [86d214a](https://github.com/QoroQuantum/divi/commit/86d214a), [6205d06](https://github.com/QoroQuantum/divi/commit/6205d06)).
* **qprog:** `LASSQD.state_wavefunctions()` returns each state's CI vector, orbitals and RDMs, `transition_properties()` the transition density, dipole, oscillator strength and natural transition orbitals, and `nevpt2()` each state's NEVPT2 correction; the exports work after a resume ([2b2c397](https://github.com/QoroQuantum/divi/commit/2b2c397), [6205d06](https://github.com/QoroQuantum/divi/commit/6205d06), [2d295d2](https://github.com/QoroQuantum/divi/commit/2d295d2)).
* **qprog:** LASSQD accepts open-shell PySCF molecules (non-zero spin), and takes a PySCF ddCOSMO, ddPCM, PCM or SMD `solvent` converged with the macro-cycle, with `nonequilibrium_corrections()` for vertical excitations ([ea2fefd](https://github.com/QoroQuantum/divi/commit/ea2fefd), [7bd5a2a](https://github.com/QoroQuantum/divi/commit/7bd5a2a)).
* add demos: the six demos from `QoroQuantum/divi-demos` now live in `demos/`, updated for the current API ([ec2b6ea](https://github.com/QoroQuantum/divi/commit/ec2b6ea)).
* support Python 3.14 ([c631882](https://github.com/QoroQuantum/divi/commit/c631882)).

### 🐛 Fixed

* **qprog:** a seeded program reproduces its circuits: QuEPP path sampling and ZNE local folding draw from the program's seeded generator, and ensembles derive each child's seed instead of handing every child the same one. **Breaking:** custom `QEMProtocol` subclasses must accept a keyword-only `rng` in `expand` and `dry_expand` ([b16b1f1](https://github.com/QoroQuantum/divi/commit/b16b1f1)).
* **qprog:** batched submissions no longer raise when programs with per-circuit `shot_groups` are merged with ordinary sampling programs; programs whose other kwargs differ go in separate calls. Merged circuit labels use each program's slot in the ensemble rather than a memory address, so backends that seed per label draw the same counts on every run ([6ae2a2d](https://github.com/QoroQuantum/divi/commit/6ae2a2d), [6cd3a16](https://github.com/QoroQuantum/divi/commit/6cd3a16)).
* **qprog:** cloud jobs are cancelled whenever submission, upload or polling ends on anything but a terminal job error, and a 400 refusing a circuit's width raises `CircuitTooWideError` with the account limit. The hardcoded 30-qubit partition warning is removed, and ensemble failure panels collapse long program lists ([b63cf08](https://github.com/QoroQuantum/divi/commit/b63cf08)).
* **qprog:** bad arguments are rejected where they are passed: a `ProgramEnsemble` backend that is not a `CircuitRunner`, a non-integer or `nan`/`inf` `max_rounds`, a `batch_config` that is not a `BatchConfig`, and an invalid `precision` or `qem_protocol`. `dry_run` applies the optimiser's program check as `run()` does ([830958b](https://github.com/QoroQuantum/divi/commit/830958b), [5f2f8c8](https://github.com/QoroQuantum/divi/commit/5f2f8c8), [c10a833](https://github.com/QoroQuantum/divi/commit/c10a833)).
* **qprog:** a Hamiltonian with imaginary round-off no longer crashes exact Trotterisation; `TrotterSpec` validates it on construction and stores real coefficients ([b09c881](https://github.com/QoroQuantum/divi/commit/b09c881)).
* **backends:** `characterize_and_validate` polls the queued job, with progress shown, before reading the report. A 402 raises `InsufficientCreditsError`, exhausted `max_retries` raises `CharacterizationSubmitError` with the job id, and interrupting the wait leaves the job running ([95f8ecb](https://github.com/QoroQuantum/divi/commit/95f8ecb)).
* **backends:** Maestro sampling counts are trimmed or padded to the circuit's classical register, so a group that skips an untouched qubit no longer breaks the expectation step ([9baf5ea](https://github.com/QoroQuantum/divi/commit/9baf5ea)).
* **pce:** the hard-CVaR cutoff no longer rounds up on a floating-point product (a fraction of 0.07 over 100 shots averaged 8 shots instead of 7), and CVaR no longer decodes each shot with its qubits reversed ([0ca011d](https://github.com/QoroQuantum/divi/commit/0ca011d)).
* **pce:** the soft loss evaluated linear terms as `x²`, which is not a relaxation of the binary objective; `BinaryOptimizationProblem` now provides `relaxed_energy` and `relaxed_energy_gradient`, including each `LinearConstraint`'s squared violation ([dff9775](https://github.com/QoroQuantum/divi/commit/dff9775)).
* **problems:** partitioning a sparse QUBO no longer permutes local-search results or drops zero-bias variables, which made `aggregate_results` raise `KeyError` ([227dc6e](https://github.com/QoroQuantum/divi/commit/227dc6e)).
* **problems:** `TSPProblem` now penalises what the XY mixer leaves open, and the CVRP one-hot layout has feasible states for two or more vehicles. `TSPProblem` is a `BinaryOptimizationProblem` with city-clustering decomposition. **Breaking:** TSP and CVRP bitstrings change, `create_cvrp_qubo` loses `demands` and `capacity`, and `TSPProblem.compute_energy` raises for a non-tour ([d328870](https://github.com/QoroQuantum/divi/commit/d328870)).
* **qprog:** LASSQD and `molecular_hamiltonian_from_pyscf` take the nuclear repulsion from the mean field, so QM/MM point charges count, and leave the caller's mean field untouched. Localisation uses PySCF's deterministic stability check, fragment ROHF handles flat instabilities, and orbital solves take a step even when the starting gradient is within tolerance ([2d295d2](https://github.com/QoroQuantum/divi/commit/2d295d2), [ea2fefd](https://github.com/QoroQuantum/divi/commit/ea2fefd), [86d214a](https://github.com/QoroQuantum/divi/commit/86d214a), [7bd5a2a](https://github.com/QoroQuantum/divi/commit/7bd5a2a)).
* numerical edge cases in several areas: NaN handling in optimisers, checkpoints and `predict()`, empty distributions, wrong-length solutions, symbolic QuEPP weights and `IterativeQAOA`'s FOURIER interpolation, which used swapped angle columns ([82a4c28](https://github.com/QoroQuantum/divi/commit/82a4c28)).

### 🔄 Changed

* **backends:** sampling counts are keyed with `c[0]` leftmost on every backend, and raw counts from `CircuitPipeline.run` put qubit 0 leftmost like its probabilities. **Breaking:** counts returned directly by `submit_circuits` and `get_job_results` change order, and `reverse_dict_endianness` is removed ([9103195](https://github.com/QoroQuantum/divi/commit/9103195), [0ca011d](https://github.com/QoroQuantum/divi/commit/0ca011d)).
* **backends:** an unset `noise_realizations` is left to Maestro 0.3.14, which chooses one realisation where it applies every channel exactly and its sampling default otherwise; Divi no longer makes that choice itself. `qoro-maestro` is pinned to `==0.3.14` ([36b4521](https://github.com/QoroQuantum/divi/commit/36b4521)).
* **qprog:** `divi.qprog` exports only `QuantumProgram`, `VariationalQuantumAlgorithm`, `ParamHistoryMode`, `EarlyStopping` and `StopReason`; algorithms, optimisers, problems, mixins and ensembles are imported from their submodules. `divi.qprog.workflows` becomes `divi.qprog.ensembles`, and LASSQD and its configuration types come from `divi.qprog.ensembles.lassqd`. Ansatz options become typed constructor arguments. **Breaking:** these import paths change, `VQE` no longer takes `ansatz_kwargs`, and ensemble, ansatz-based and LASSQD checkpoints from earlier versions do not resume ([6dec109](https://github.com/QoroQuantum/divi/commit/6dec109), [303a1bc](https://github.com/QoroQuantum/divi/commit/303a1bc)).
* **qprog:** LASSQD reports malformed or mismatched checkpoints by name, validates its configuration at construction, and steps off orbital saddle points. **Breaking:** `FullOrbitalSolve` and `SecondOrderOrbitalSolve` are renamed `LBFGSOrbitalUpdate` and `SecondOrderOrbitalUpdate`, with no aliases. The `chem` extra requires `pyscf>=2.14` ([9fa50b1](https://github.com/QoroQuantum/divi/commit/9fa50b1), [303a1bc](https://github.com/QoroQuantum/divi/commit/303a1bc), [7bd5a2a](https://github.com/QoroQuantum/divi/commit/7bd5a2a), [2d295d2](https://github.com/QoroQuantum/divi/commit/2d295d2)).
* **pipeline:** every grouping strategy now hands a shared observable to a backend that computes expectation values itself; before, only `"qwc"` did, and an explicit strategy on such a backend warned. `RosalinOptimizer` no longer requires `shot_distribution="weighted_random"` up front, and `QUIVEROptimizer`'s `adapt_M` warning is removed ([904ac3a](https://github.com/QoroQuantum/divi/commit/904ac3a)).
* **characterization:** `CharacterizationResult` exposes the service's report sections (`summary`, `problem`, `classical`, `qaoa`, `angles`, `references`, `limits`, `recommendations`, and `constraints` and `penalty` when requested) with shortcuts such as `recommended_layers` and `recommended_lambda`, and `display()` lays the report out without re-wording it. **Breaking:** the derived properties (`quality_score`, `regime`, `certificate`, `hardness`, ...) and `summary()` as a method are removed, and `CharacterizationOptions` keeps only `ansatz`, `constraints` and `n_qubits` ([c81cd6e](https://github.com/QoroQuantum/divi/commit/c81cd6e), [6fe3553](https://github.com/QoroQuantum/divi/commit/6fe3553)).
* **backends:** `AsyncJobBackend` is a `CircuitRunner` subclass that `QoroService` inherits, and job cancellation goes through one path, so a direct `poll_job_status` call without a `cancellation_event` cancels the job on any non-terminal abort. **Breaking:** duck-typed async backends must subclass `AsyncJobBackend`, and the backend `is_async` property and `QuantumProgram.cancel_unfinished_job` are removed ([94f107e](https://github.com/QoroQuantum/divi/commit/94f107e)).
* **qprog:** `_assemble_pipeline` is the public `assemble_pipeline`, a supported hook for injecting stages. **Breaking:** subclasses overriding `_assemble_pipeline` must rename it ([26f5c67](https://github.com/QoroQuantum/divi/commit/26f5c67)).
* functions that build, compute or convert have verb-first names: about 105 helpers and public functions are renamed. Public names that mirror PennyLane or orqviz keep theirs. **Breaking:** for example `bound_circuits` becomes `flatten_bound_payloads`, `global_fold` and `local_fold` become `fold_global` and `fold_local`, and `tour_cost` becomes `compute_tour_cost` ([4e08f15](https://github.com/QoroQuantum/divi/commit/4e08f15)).
* **hamiltonians:** identity terms are split off at measurement and added back exactly on every Hamiltonian path, so constant-only Hamiltonians run with zero circuits instead of raising and QDrift, Exact truncation and QuEPP never sample the constant. **Breaking:** `loss_constant` is removed from programs, problems, `IsingResult` and `DataBindingStage`, and checkpoints saved with a nonzero constant no longer restore ([0d20292](https://github.com/QoroQuantum/divi/commit/0d20292)).
* **qprog:** assigning `cost_hamiltonian` validates it against `n_qubits` and rebuilds the circuits and shift rule derived from the old value; QAOA does the same for its mixer, layer count, initial state and `trotterization_strategy`. **Breaking:** assigning PCE's `cost_hamiltonian` raises `AttributeError` ([0330e2e](https://github.com/QoroQuantum/divi/commit/0330e2e)).
* **qprog:** QAOA names its angles `γ` (cost) and `β` (mixer) in circuits and QASM, keeping the `[cost, mixer]` parameter order. A scalar-type and edge-case pass makes input checks stricter (seeds must be `int` or `None`, population sizes and `precision` reject floats and bools, complex input with an imaginary part is rejected) and numpy scalars are accepted wherever integers or floats are ([82a4c28](https://github.com/QoroQuantum/divi/commit/82a4c28)).
* **qng:** the pullback metric weights each term by its slope in the loss and scales with the loss instead of being normalised, so QNG steps no longer grow with the Hamiltonian's scale; a tuned `step_size` may need retuning ([89f2368](https://github.com/QoroQuantum/divi/commit/89f2368)).
* **circuits:** `rzz` and `rxx` stay single gates through transpilation and export (Maestro 0.3.10 parses both), and symbolic two-body terms build one `rzz` instead of a CX-RZ-CX ladder. Pauli twirling, QuEPP and the Fubini–Study metric handle them, and gzip payloads encode identically for identical input ([8ea9dc0](https://github.com/QoroQuantum/divi/commit/8ea9dc0)).
* **quepp:** `expand()` samples Pauli paths in bulk and no longer replaces the wrong gates when decomposition reorders rotations. A given seed now samples different paths; estimates are statistically unchanged ([a34393b](https://github.com/QoroQuantum/divi/commit/a34393b)).
* **performance:** smaller LUCJ circuits (one Jordan-Wigner parity ladder, layered RZZ gates), single-threaded BLAS in small numerics, cheaper circuit lowering and copying, a pooled session for unretried Qoro requests, vectorised counts post-processing, and memoised Fubini–Study block layouts ([74c739c](https://github.com/QoroQuantum/divi/commit/74c739c), [01708b2](https://github.com/QoroQuantum/divi/commit/01708b2), [92cdaf4](https://github.com/QoroQuantum/divi/commit/92cdaf4), [29b969c](https://github.com/QoroQuantum/divi/commit/29b969c), [13a1b28](https://github.com/QoroQuantum/divi/commit/13a1b28)).

### 🔧 Internal

* **deps:** `qoro-maestro` is pinned to `0.3.14` (from `0.3.5`), and the floors move to `qiskit>=2.6`, `scipy>=1.17`, `pydantic>=2.14`, `qiskit-ibm-runtime>=0.51`, `fastembed>=0.9,<0.10`, `pyscf>=2.14` and `ffsim>=0.0.85`; `platformdirs` and `threadpoolctl` become core dependencies ([31f447b](https://github.com/QoroQuantum/divi/commit/31f447b), [5ebea0a](https://github.com/QoroQuantum/divi/commit/5ebea0a), [9f41c8e](https://github.com/QoroQuantum/divi/commit/9f41c8e), [3439e34](https://github.com/QoroQuantum/divi/commit/3439e34), [7475276](https://github.com/QoroQuantum/divi/commit/7475276)).
* replace black, isort and autoflake with ruff ([a1b1b52](https://github.com/QoroQuantum/divi/commit/a1b1b52)).
* deduplicate near-identical code and tests, use absolute imports across `divi.backends`, and widen read-only parameter annotations to `Mapping`, `Sequence` and `AbstractSet` ([68fb1cd](https://github.com/QoroQuantum/divi/commit/68fb1cd), [47789eb](https://github.com/QoroQuantum/divi/commit/47789eb), [676d557](https://github.com/QoroQuantum/divi/commit/676d557)).
* notify the dashboard repository when a stable release is published, and update the license header year range ([39c52c1](https://github.com/QoroQuantum/divi/commit/39c52c1), [f6a3b2f](https://github.com/QoroQuantum/divi/commit/f6a3b2f)).

### 📝 Documentation

* strip advice and unbenchmarked claims from the guides, so each page states what a feature does; examples that ran on `QiskitSimulator` use `MaestroSimulator(force_sampling=True)` ([be5866b](https://github.com/QoroQuantum/divi/commit/be5866b)).

## [0.15.1](https://github.com/QoroQuantum/divi/compare/v0.15.0...v0.15.1) (2026-10-16)

### 🐛 Fixed

* **hamiltonians:** QDrift with `n_steps > 1` now draws fresh terms at every Trotter step instead of replaying one draw, so its error keeps falling as steps are added. A seeded `TimeEvolutionTrajectory` gives each time point its own reproducible draw. Evolution circuits are lowered to the QASM basis, fixing failures on `XZ`/`ZX` terms, and QASM angles below 0.1 keep `precision` significant figures instead of rounding towards zero. **Breaking:** custom `TrotterizationStrategy` implementations must accept an `n_steps` keyword, `TrotterizationResult.sampled_terms` is a tuple with one `SparsePauliOp` per step, and sampled evolution rejects `order != 1` ([52b58e9](https://github.com/QoroQuantum/divi/commit/52b58e9)).

### 🔄 Changed

* **ai:** divi-ai defaults to Qwen 3.5 4B, with Qwen 3.5 9B as the higher-quality tier. Model downloads are pinned to fixed revisions, retrieval grounding is tighter, and inference runs on the available physical CPU cores. **Breaking:** the `1.5b`, `3b` and `7b` models are removed; divi-ai asks you to choose again if one of them was saved ([3767472](https://github.com/QoroQuantum/divi/commit/3767472)).
* **deps:** minimum versions raised to `qiskit>=2.5`, `rich>=15.0` and `numba>=0.68.0`, and `qiskit-ibm-runtime>=0.50` in the `aer` extra ([56d2d3f](https://github.com/QoroQuantum/divi/commit/56d2d3f)).

## [0.15.0](https://github.com/QoroQuantum/divi/compare/v0.14.0...v0.15.0) (2026-10-04)

### ✨ Added

* **LASSQD:** choose how fragments are prepared (CCSD, linear method, or VQE) and how orbitals are optimized (CIAH or L-BFGS). CCSD and CIAH are now the defaults. Progress messages show what the fragment and orbital solves are doing. **Breaking:** replace the old preparation and orbital-iteration options with `preparation=` and `orbital_update=`; use `FullOrbitalSolve` to keep L-BFGS ([401f879](https://github.com/QoroQuantum/divi/commit/401f879), [654603f](https://github.com/QoroQuantum/divi/commit/654603f)).
* **qprog:** add portfolio selection and allocation problems, including return, volatility and Sharpe-ratio results, a ring XY mixer with `DickeState`, and covariance-based partitioning that combines feasible cluster solutions ([9009bdf](https://github.com/QoroQuantum/divi/commit/9009bdf), [8a0debd](https://github.com/QoroQuantum/divi/commit/8a0debd)).
* **qprog:** add `LinearConstraint` to `BinaryOptimizationProblem`; constrained QAOA and PCE results are checked or repaired against the original problem ([bff8462](https://github.com/QoroQuantum/divi/commit/bff8462)).
* **qprog:** `QNN(fit_bias=True)` fits a constant offset to reduce squared prediction error and exposes it as `fitted_bias` ([6c72f94](https://github.com/QoroQuantum/divi/commit/6c72f94)).
* **qprog:** when no initial parameters are supplied, Hartree–Fock and UCCSD ansätze start at the Hartree–Fock state instead of random angles ([05f8e66](https://github.com/QoroQuantum/divi/commit/05f8e66)).
* **qprog:** `get_correlations()` and `get_magnetisations()` read two-site correlations and single-site spin expectations from sampled results ([58b7a50](https://github.com/QoroQuantum/divi/commit/58b7a50)).
* **optimizers:** add ROSALIN and gCANS, which allocate measurement shots using gradient and variance estimates. ROSALIN enforces a total evaluation budget; VQE and QAOA gain generalized parameter-shift rules, measurement stages accept different shot counts per circuit, and programs report their actual circuit, shot, and backend-job usage ([fa66343](https://github.com/QoroQuantum/divi/commit/fa66343), [fdb399b](https://github.com/QoroQuantum/divi/commit/fdb399b)).
* **backends:** add `DeviceConfig` for per-job QPU settings and expose Maestro GPU, tensor-network, sampling and distributed-execution options. Config objects support `override(...)` and `reset(...)`, simulator seeding works, and `force_sampling=True` includes readout error in measurements ([9c43e8e](https://github.com/QoroQuantum/divi/commit/9c43e8e), [1a31047](https://github.com/QoroQuantum/divi/commit/1a31047), [60e95c7](https://github.com/QoroQuantum/divi/commit/60e95c7), [4dcd95b](https://github.com/QoroQuantum/divi/commit/4dcd95b)).
* **qprog:** add `HamiltonianProblem` and `MolecularProblem` as VQE and LASSQD inputs. **Breaking:** construct VQE with `problem=`, LASSQD with `MolecularProblem.from_molecule(...)`, and VQE sweeps with `problems=` ([610f3ae](https://github.com/QoroQuantum/divi/commit/610f3ae)).

### 🐛 Fixed

* **LASSQD:** respect supplied mean fields, core Hamiltonians and effective core potentials; initialize fragments from the reference determinant; validate fragments and returned orbital gradients; and restore completed rounds from their saved output. Exact density-matrix accumulation cuts a 64-orbital build from about 2.2 GB to 0.13 GB ([f7a63bb](https://github.com/QoroQuantum/divi/commit/f7a63bb), [ff6b4ea](https://github.com/QoroQuantum/divi/commit/ff6b4ea), [401f879](https://github.com/QoroQuantum/divi/commit/401f879)).
* **backends:** avoid duplicate Qoro jobs by not retrying creation or cancellation after timeouts, make polling honor cancellation, and split requests by their actual payload size. Qoro jobs now use the correct Maestro or vendor-specific QPU configuration ([e07ac2f](https://github.com/QoroQuantum/divi/commit/e07ac2f), [6002e63](https://github.com/QoroQuantum/divi/commit/6002e63), [a14427f](https://github.com/QoroQuantum/divi/commit/a14427f)).
* **backends:** record Maestro and Qiskit simulator time in `total_run_time`, and obtain Qoro time from the completed job result ([0b8d350](https://github.com/QoroQuantum/divi/commit/0b8d350)).
* **backends:** use Maestro's full noise simulation for noisy runs, with independent per-circuit seeds and identity gates treated as noise sites ([677f7d5](https://github.com/QoroQuantum/divi/commit/677f7d5)).
* **qprog:** prevent Qiskit transpilation from hanging in ensemble workers; keep batched results tied to the correct program and circuit; reject incompatible merged options; and report checkpoint, round and resume failures precisely ([389cc7d](https://github.com/QoroQuantum/divi/commit/389cc7d), [a39587a](https://github.com/QoroQuantum/divi/commit/a39587a), [42bfc0d](https://github.com/QoroQuantum/divi/commit/42bfc0d), [aad595e](https://github.com/QoroQuantum/divi/commit/aad595e)).
* **qprog:** reject VQA checkpoints from a different Hamiltonian or parameter count, and restore completed LASSQD rounds with the orbitals that produced their results ([931c7ee](https://github.com/QoroQuantum/divi/commit/931c7ee), [401f879](https://github.com/QoroQuantum/divi/commit/401f879)).
* **qprog:** make graph problems consistent across NetworkX and rustworkx, preserve the correct node identifiers, avoid cutting the heaviest edges, and merge edgeless clusters before building subproblems ([351f566](https://github.com/QoroQuantum/divi/commit/351f566), [a3d62a3](https://github.com/QoroQuantum/divi/commit/a3d62a3)).
* **qprog:** geometry sweeps rebuild branched molecules without reflecting them and preserve a PySCF molecule's original length unit ([4ef6ad0](https://github.com/QoroQuantum/divi/commit/4ef6ad0), [b324df2](https://github.com/QoroQuantum/divi/commit/b324df2)).
* **qprog:** validate reassigned QNN data before submitting circuits, honor `measure_all_qubits` during prediction, and retain the caller's trotterization strategy when loading QAOA state ([bf1296e](https://github.com/QoroQuantum/divi/commit/bf1296e), [4ef6ad0](https://github.com/QoroQuantum/divi/commit/4ef6ad0), [299d800](https://github.com/QoroQuantum/divi/commit/299d800)).
* **optimizers:** make the pullback metric independent of Hamiltonian scaling and warn when a QNG step moves a parameter more than π/4 ([3f11e36](https://github.com/QoroQuantum/divi/commit/3f11e36)).
* **circuits:** accept declared QASM parameter names such as `x[0]`, reject undefined QASM functions, convert a length-one scalar input to one circuit, and invalidate cached bindings when feature data changes ([4f23b25](https://github.com/QoroQuantum/divi/commit/4f23b25), [fe13407](https://github.com/QoroQuantum/divi/commit/fe13407), [e238ccd](https://github.com/QoroQuantum/divi/commit/e238ccd)).
* **reporting:** preserve bracketed status text, require a console for `ProgressSession`, and correct parameter-scan and multi-observable plots ([923d05b](https://github.com/QoroQuantum/divi/commit/923d05b), [3fad202](https://github.com/QoroQuantum/divi/commit/3fad202), [4ef6ad0](https://github.com/QoroQuantum/divi/commit/4ef6ad0)).
* **hamiltonians:** apply evolution time with the correct sign when building Trotterized circuits ([306828e](https://github.com/QoroQuantum/divi/commit/306828e)).
* **qem:** QuEPP now enumerates symbolic circuits without warning and samples concrete circuits when possible; its previous default warned and fell back on every VQE or QAOA run ([d9357f8](https://github.com/QoroQuantum/divi/commit/d9357f8)).

### 🔄 Changed

* **qprog:** `BeamSearchStrategy` now keeps up to 256 partial solutions and fetches six candidates per partition by default, instead of using a greedy beam of one. It also fetches at least `top_n` candidates; set both limits to `None` to search without beam pruning ([6423502](https://github.com/QoroQuantum/divi/commit/6423502)).
* **backends:** Pauli observables shorter than their circuit now act on the first qubits and are padded with trailing identities on every backend. Returned result keys use the padded term, and a warning reports the padding ([dbe2812](https://github.com/QoroQuantum/divi/commit/dbe2812)).
* **qprog:** import initial states from `divi.qprog.initial_states` and capability mixins from `divi.qprog.mixins`. Existing problem constructors rename `is_constrained` to `use_constrained_mixer`, `penalty_scale` or `constraint_penalty` to `penalty_weight`, and CVRP's `capacity_penalty` to `capacity_penalty_weight`. `PCE.get_top_solutions(n=0)` now returns every solution ([7c6b056](https://github.com/QoroQuantum/divi/commit/7c6b056), [53c2462](https://github.com/QoroQuantum/divi/commit/53c2462), [47a34ec](https://github.com/QoroQuantum/divi/commit/47a34ec)).
* **qprog:** VQA checkpoints now store the random-number state and Hamiltonian identity, and ensembles checkpoint after every completed round; earlier VQA checkpoints cannot be loaded. Optimization and final result collection now run as separate steps, and `ProgramEnsemble.save_state()` is removed ([931c7ee](https://github.com/QoroQuantum/divi/commit/931c7ee), [3d5db2b](https://github.com/QoroQuantum/divi/commit/3d5db2b), [a39587a](https://github.com/QoroQuantum/divi/commit/a39587a), [4ef6ad0](https://github.com/QoroQuantum/divi/commit/4ef6ad0)).
* **qprog:** IterativeQAOA's Fourier and Chebyshev starting parameters now follow the published interpolation formulas, so existing runs may follow a different path. Feature maps now reject inputs whose feature count does not match the number of qubits ([71a0dd1](https://github.com/QoroQuantum/divi/commit/71a0dd1)).
* **backends:** rename `MaestroSimulator(config=...)` and its `config` attribute to `maestro_config`. For Qoro jobs, replace `execution_config` and `override_execution_config` with `maestro_config` for simulator jobs or `device_config` for QPU jobs, and rename `override_job_config` to `job_config`. `ExecutionConfig`, `SimulationMethod` and `Simulator` are removed, `api_meta` becomes `extra_kwargs`, and `default_date` is removed. `JobConfig.shots` now defaults to 1,000, and missing calibration dates remain missing ([9c43e8e](https://github.com/QoroQuantum/divi/commit/9c43e8e), [4dcd95b](https://github.com/QoroQuantum/divi/commit/4dcd95b), [6002e63](https://github.com/QoroQuantum/divi/commit/6002e63), [0fc5fac](https://github.com/QoroQuantum/divi/commit/0fc5fac)).
* **pipeline:** use `PauliTwirlStage` in place of `PauliTwirlPass`; QEM protocols remove `dag_indices` and `select_by_dag_indices`; `DataBindingStage.name` reports the class name; and Ising conversion results remove `wires`, `term_count` and `ancilla_variables` ([b5b3c57](https://github.com/QoroQuantum/divi/commit/b5b3c57), [fe13407](https://github.com/QoroQuantum/divi/commit/fe13407), [306828e](https://github.com/QoroQuantum/divi/commit/306828e)).
* **optimizers:** SPSA, QN-SPSA and QUIVER replace rolling `blocking_history` and `blocking_tol` with an absolute `allowed_increase` setting; QUIVER also removes `lipschitz`. Set `learning_rate` explicitly when reproducing old runs ([8977575](https://github.com/QoroQuantum/divi/commit/8977575)).
* **performance:** avoid PySCF's roughly 3 GiB direct-SCF work buffer in LASSQD, reduce repeated searches and allocations in algorithm loops, and reuse embeddings for unchanged AI index chunks ([5b5955b](https://github.com/QoroQuantum/divi/commit/5b5955b), [b573744](https://github.com/QoroQuantum/divi/commit/b573744), [33b516b](https://github.com/QoroQuantum/divi/commit/33b516b)).

### 🔧 Internal

* Update qoro-maestro to 0.3.5 and send the Divi and Python versions in Qoro API User-Agent headers ([60e95c7](https://github.com/QoroQuantum/divi/commit/60e95c7), [b2a4ca1](https://github.com/QoroQuantum/divi/commit/b2a4ca1), [50d26d9](https://github.com/QoroQuantum/divi/commit/50d26d9)).
* Let manual nightly builds publish distinct hotfix pre-releases, skip test matrices on Release Please branches, and speed up tutorial CI ([baf0d3a](https://github.com/QoroQuantum/divi/commit/baf0d3a), [62f5d2c](https://github.com/QoroQuantum/divi/commit/62f5d2c), [954b66c](https://github.com/QoroQuantum/divi/commit/954b66c)).

### 📝 Documentation

* Clarify Qoro circuit packing and backend run time, simplify the README, and correct MaxCut, eigenstate, spelling and VQE sweep documentation ([98a93c5](https://github.com/QoroQuantum/divi/commit/98a93c5), [17883be](https://github.com/QoroQuantum/divi/commit/17883be), [3322be8](https://github.com/QoroQuantum/divi/commit/3322be8), [186f77b](https://github.com/QoroQuantum/divi/commit/186f77b)).

## [0.14.0](https://github.com/QoroQuantum/divi/compare/v0.13.0...v0.14.0) (2026-09-02)

### ✨ Added

* **qprog:** LASSQD — localised active-space sample-based quantum diagonalisation lands as a `ProgramEnsemble` where one round is one macro-cycle: build effective fragment integrals from the current orbitals, prepare and sample one circuit per fragment, recover the subspace with SQD, rebuild the fragment density matrices, and optimise the molecular orbitals until the energy converges. Ships active-space selection with independently localised occupied and virtual blocks, coupling-graph fragmentation, spin-polarised fragments, carryover SQD ([arXiv:2512.14936](https://arxiv.org/abs/2512.14936)), an analytic generalised-Fock orbital gradient, and a `LASSQDRoundReport` per round covering energy, per-fragment subspace sizes, orbital diagnostics and stage timings. Fragments are prepared classically by default — fragment ROHF and CCSD seed a one-repetition LUCJ operator that ffsim optimises on the exact statevector, so a round samples one circuit per fragment; `preparation_mode="vqe"` runs a full VQE loop per fragment instead. Requires the `chem` extra. Note the energy functional zeroes cross-fragment 2-RDM blocks, so it is not variational for more than one fragment ([881e72c](https://github.com/QoroQuantum/divi/commit/881e72cdeb47a0fc5a112b2fc0f3f65350cba1f6), [254604b](https://github.com/QoroQuantum/divi/commit/254604b87108ea5315b7a3a5cab447b4055f8808), [bbd05b7](https://github.com/QoroQuantum/divi/commit/bbd05b76f2e396b8dae66a0760a2331ce3105142), [b35ed3d](https://github.com/QoroQuantum/divi/commit/b35ed3d6ec69b9c48ccfd40fa2524a33744f132e), [9ec8a51](https://github.com/QoroQuantum/divi/commit/9ec8a512ba5044b62b17c031d719fc2d4f78309e), [3ba0cb7](https://github.com/QoroQuantum/divi/commit/3ba0cb7bd445c12981d286f49e50cbbebd42e6dd), [7ce78b0](https://github.com/QoroQuantum/divi/commit/7ce78b0a00a7c0273ff7e8fc865595db22c3b0e8), [22b1309](https://github.com/QoroQuantum/divi/commit/22b1309c4f3e456d157cecd658eed07edafa4990), [f7c52ac](https://github.com/QoroQuantum/divi/commit/f7c52ac8e34a42614dc26a9cd5472260e760ffb7), [58b0907](https://github.com/QoroQuantum/divi/commit/58b0907905ed3f9a705b859d66c31625ffc0536b), [698cc77](https://github.com/QoroQuantum/divi/commit/698cc773c600c00212a980700418bd88131a522f))
* **qprog:** LUCJ ansatz — a local unitary cluster Jastrow whose hopping terms stay inside one spin sector, with a full Clements brick-wall orbital rotation reaching U(n), an optional trailing rotation closing each layer, configurable `rotation_depth`, explicit Jastrow pair lists and `shared_spin_params`. Reachable through the new `VQE(ansatz_kwargs=...)`, which forwards to both `n_params_per_layer` and `build` so the parameter count and the circuit cannot disagree ([eb8f972](https://github.com/QoroQuantum/divi/commit/eb8f972b0d8b53d39559d139b064dd897f6ece04), [09cfd5f](https://github.com/QoroQuantum/divi/commit/09cfd5ffae2512e1519aa38eae17209494834c98), [8cc97d1](https://github.com/QoroQuantum/divi/commit/8cc97d118b10ffb74f19af1a39ca8a418fe65824))
* **qprog:** `ProgramEnsemble.run()` is an adaptive multi-round workflow — it drives rounds (materialise programs, dispatch, reduce results into a workflow state, check convergence), blocks until done and returns self, and Ctrl-C cancels the workflow. The previous one-shot dispatch stays available as `run_one_round(blocking=...)`, `create_programs()` now receives the current state, and `ReportingLevel`, `WorkflowStatus` and `RoundRecord`/`round_history` cover progress verbosity and per-round accounting ([ca0450d](https://github.com/QoroQuantum/divi/commit/ca0450d3fd3880afb4f5cf2bae40e0e3f793c84b))
* **qprog:** ensembles checkpoint at every round boundary and restore onto an equivalently constructed instance, so an interrupted run picks up where it stopped. Within an interrupted round only work that no valid child artefact represents is rerun; partition children become reusable because every built-in decomposition is reproducible, and non-reproducible binary decomposers are rejected before dispatch ([379b3a1](https://github.com/QoroQuantum/divi/commit/379b3a1be608dd30d81783610f63539d3209a0ef))
* **qprog:** `sampling_backend` runs a program's or ensemble's final measurement on a different backend than training, for anything exposing `sample_solution` ([4789123](https://github.com/QoroQuantum/divi/commit/4789123043c8e0ffd8363b129b566773d26a6695))
* **qprog:** `MoleculeTransformer` accepts PySCF molecules and mean fields — geometry reads and rebuilds dispatch on the molecule type, so a sweep emits the same type it was given ([c7cf7ab](https://github.com/QoroQuantum/divi/commit/c7cf7abf97fdbbd82df0c5897fc05cf0163432a0))
* **circuits:** `CircuitPayload` carries one circuit plus its labelled parameter sets, with a bound circuit as the degenerate case, and the pipeline compiles to payloads end to end. `submit_circuits` widens to accept payloads, `{label: circuit}` mappings, Qiskit circuits and bare sequences via `normalise_circuit_batch`, held across all four runners by shared contracts ([a9ca3d9](https://github.com/QoroQuantum/divi/commit/a9ca3d9b83d2652176030e40cb197a1a82e4e85e), [faed8a0](https://github.com/QoroQuantum/divi/commit/faed8a02986bca4bc3e4bbd093db12d85e8c9502), [b807301](https://github.com/QoroQuantum/divi/commit/b8073017f9ccb927a5299746a3ef422611e43385))
* **backends:** typed Qoro job status errors, with backend status normalisation consolidated in `JobStatus.coerce()` so job failures stay tied to canonical statuses ([7107838](https://github.com/QoroQuantum/divi/commit/7107838ef7bdc2a32cae4b29db835cf8add3d7ae))
* **backends:** reach maestro's `pp_*` knobs and match its config surface — the options are assigned after construction (maestro binds them as properties only, so any config carrying one previously raised `TypeError` before submitting), the `precision` and `path_integral_threshold` knobs from 0.2.19 are exposed, cadences are validated (zero aborts maestro with `SIGFPE`), and thresholds that silently do nothing without a cadence now warn ([2e313b2](https://github.com/QoroQuantum/divi/commit/2e313b24b8eb1477c5ac1bc1fe790ccd9acdb35d))
* **qasm:** `validate_qasm` and `is_valid_qasm` take an optional `parameters` collection naming identifiers allowed as bare gate arguments, so a parametric template can be validated before substitution. Undeclared identifiers are still rejected, and a placeholder no longer raises "Unknown symbol" first and masks a real syntax error behind it ([d3edce3](https://github.com/QoroQuantum/divi/commit/d3edce371e9271b64864a27b213894a1258b812c))

### 🐛 Fixed

* **qprog:** each ansatz declares its own parameter-shift rule via `Ansatz.parameter_frequencies` — the two-term ±π/2 rule is exact only when a parameter drives one gate whose generator has two distinct eigenvalues, so UCCSD's gradient was numerically zero and Hartree-Fock's off by up to 0.22, both silently. QAOA, whose layer angles have no such frequency family, now refuses a gradient instead of returning a near-zero one ([2e03d6d](https://github.com/QoroQuantum/divi/commit/2e03d6d7670f75aac2e8bd991df10901e1da2115))
* **qprog:** repair five checkpointing defects — load dispatch covers every checkpoint-capable optimizer, so `GridSearchOptimizer` checkpoints are loadable rather than writable-only; `IterativeQAOA` writes each depth to its own subdirectory and resumes the depth schedule instead of overwriting depths and restarting at 1; runs always checkpoint their final iteration, including on early stop and cancellation, with `stop_reason` surviving a reload; and latest-checkpoint resolution skips directories left incomplete by an interrupted write ([e630358](https://github.com/QoroQuantum/divi/commit/e630358efd9e1ac90a5b5cebf7b1adfec89f4887))
* **qprog:** allow beam width to exceed the number of partition candidates ([ea22b8f](https://github.com/QoroQuantum/divi/commit/ea22b8f28d76ec21c0e8176beac182a320fdaf03))
* **backends:** flatten `ham_ops` groups and stop stripping measurements — maestro splits observables on `;` only, so an unflattened `XX|YY` became one pseudo-term worth 0.0 ([f4df502](https://github.com/QoroQuantum/divi/commit/f4df5025da10d101ecfe9e81133f7bdd5f24de2a))
* **backends:** hand `on_complete` the decoded status payload — it received the raw `requests.Response` while both consumers isinstance-check a dict or list, so the callback silently did nothing and `total_run_time` stayed at zero ([d415667](https://github.com/QoroQuantum/divi/commit/d415667c9c310ed9476e9030f4678a70dee35213))
* **pipeline:** show the param-set axis for deferred-binding traces, which backends that resolve parameters themselves leave on the `MetaCircuit`, so the tree no longer under-reports the expansion ([3ddde8c](https://github.com/QoroQuantum/divi/commit/3ddde8ca5b850ca77c94bfd060c5997afc390336))
* scope the AI index and record SPSA's final exact loss — `_should_skip` received absolute paths, so a checkout directory named `divi` satisfied the allowlist for every file and `.claude/` and `exprmnts/` were indexed; SPSA and QN-SPSA best-tracked the iterate the final step reached only under `blocking`, unlike QUIVER ([231eeb6](https://github.com/QoroQuantum/divi/commit/231eeb6c912ee138f7a54c9b5e638ece6b2b9879))

### 🔄 Changed

* **deps:** PennyLane, qiskit-aer and dwave-hybrid move behind optional extras — **breaking:** PennyLane now installs via `qoro-divi[pennylane]` and is imported lazily by the code that converts PennyLane inputs, `QiskitSimulator` needs the `aer` extra, and partitioned QUBO solving needs `qubo-decompose`; each raises an error naming the install command. Together this trims over 500 MB from the core install. dimod stays in core, so unpartitioned QUBO and HUBO are unaffected, and `ai` is dropped from the `all` extra so `--all-extras --no-extra ai` works again. `HartreeFockAnsatz` is rebuilt on Qiskit primitives, reproducing the previous circuits gate for gate at identical depth and CNOT count ([171f0e6](https://github.com/QoroQuantum/divi/commit/171f0e6960cff12d1a3a2cb987c0b40e19d68359), [06eaffe](https://github.com/QoroQuantum/divi/commit/06eaffed792614d677e930de95636ac7ac808b98), [e064fc0](https://github.com/QoroQuantum/divi/commit/e064fc09ca646e14f83a38ce64eeec585e3a5349))
* **reporting:** event-driven progress sessions replace the reporter hierarchy — immutable progress events, a pure state reducer, and separate Rich and logging views, with `ProgressSession` owning the progress lifecycle including queued ensemble reporting, teardown, drain handling and non-interactive fallback. Compact, off and forced-logging behaviour is preserved ([6d2fc67](https://github.com/QoroQuantum/divi/commit/6d2fc6792c6a8f94899768bb8a283ff8d7c3462b))
* **backends:** consolidate the base contracts and group the runners — `_circuit_runner`, `_async_job_backend` and `_execution_result` merge into one `_base` module, the concrete runners move into a `runners` subpackage, and maestro's protocol facts (QASM dialect, MPS sizing, result bit order) move to `_maestro_protocol` ([4b7012f](https://github.com/QoroQuantum/divi/commit/4b7012fa715eae581de6c7405d90861ee8b50003))
* collapse duplicated pipeline, backend and ansatz plumbing — eleven near-identical blocks now have one implementation each, and two hot loops are replaced: the QWC label match becomes a dict of index queues (1.8–3.1× on that phase) and the 2-RDM spin trace four array slices (14–20×) ([4ba20f1](https://github.com/QoroQuantum/divi/commit/4ba20f14bc555b9ce37d80734595bad436af99e4))
* vectorise bitstring processing across the expectation, parity and SQD occupation paths, and harden QH1/QH2 decoding and wide histogram rendering ([3b963e5](https://github.com/QoroQuantum/divi/commit/3b963e590dad79da8352e6723648e7e3fd150306))
* self-returning methods across programs, ensembles, optimizers and config objects return `Self` instead of a stringified concrete class, which under-reported the type for every subclass; the three optimizer `copy()` overrides also build via `type(self)`, so a subclass copy keeps its type ([01c8680](https://github.com/QoroQuantum/divi/commit/01c8680e6508c79471d68577fb5f0c5b4ea6194d))

### 🔧 Internal

* **backends:** parity tests guard `MaestroConfig` against `maestro.SimulatorConfig` drift, so a renamed or newly added simulator option fails at CI instead of at execution time ([6008430](https://github.com/QoroQuantum/divi/commit/60084302044f693075e9de7197cbe9828868ac1e))
* cover the gaps the review pass found — six behaviours had no test that could fail, including every optimizer's descent from its initial cost, a second Ctrl-C during round cleanup, and the session-level HTTP retry policy ([e130afb](https://github.com/QoroQuantum/divi/commit/e130afbe6dd612bc284c085588818e1439ae1251))
* pin BLAS threads to one per process — each xdist worker otherwise spawned one thread per core, making the parallel suite slower than serial (40 s pinned against 214 s unpinned) ([07aaa77](https://github.com/QoroQuantum/divi/commit/07aaa7700282a45e749590bd20224fb223cb1557))
* **ci:** install the `chem` extra for the docs and test jobs, and repair the LASSQD docs and optional tests ([6570fd4](https://github.com/QoroQuantum/divi/commit/6570fd4882fd543156d143e6cc9ef902013300cb), [8dc9f19](https://github.com/QoroQuantum/divi/commit/8dc9f19caad9fb2c76deb1751e0276099522d2dd))

### 📝 Documentation

* reorganise and streamline the guides — the monolithic User Guide is replaced by Algorithms and Execution & Workflows sections, pipeline authoring is separated from pipeline usage, and partitioning and `MaestroSimulator` are featured in the README ([aadf9dd](https://github.com/QoroQuantum/divi/commit/aadf9dd4216df298c6dcf10b922569ac0b1f0d20))
* **qprog:** document the LASSQD workflow — a user-guide page on explicit and automatic fragment specification, the macro-cycle round model and how to read the workflow state, plus a linear-H4 tutorial ([7d953cb](https://github.com/QoroQuantum/divi/commit/7d953cb3ea74196a587cc2ffcc0fa0f44bc2f567))
* convert prose to British English across docstrings, RST, comments and user-facing message strings, and set `spelling_ignore_pypi_package_names` to `False`, since PyPI names a package for nearly every English word and the check was silently accepting "parameterized", "minimize" and "color" ([4980c43](https://github.com/QoroQuantum/divi/commit/4980c4372f1b8c3092dc23484371d636ba7c4c16))
* mark dashboard example code blocks with `.. dashboard-example:` comments and notify qoro-dash on push to main ([7378b7f](https://github.com/QoroQuantum/divi/commit/7378b7f3050c8e3fec9dcac8c5b4589c68bf4d87))

## [0.13.0](https://github.com/QoroQuantum/divi/compare/v0.12.1...v0.13.0) (2026-07-29)

### ✨ Added

* **qprog:** add Quantum Natural Gradient (QNG) optimizer and metric estimators, including QNG+QDrift via deterministic per-evaluation sampling for wide-qubit workloads ([f5a8634](https://github.com/QoroQuantum/divi/commit/f5a8634f86a93a6b6cadd97449e61d0bd932be7f), [d7c534c](https://github.com/QoroQuantum/divi/commit/d7c534c0223f6f270b9006b67d711f2f14c79c8c), [14d9369](https://github.com/QoroQuantum/divi/commit/14d9369b8ee770dfa7522f6c588a3701cb562627))
* **qprog:** add SPSA and QN-SPSA optimizers ([d769665](https://github.com/QoroQuantum/divi/commit/d7696651b56c7227112bfb67b3f23fc33d5fbe38), [a477bbf](https://github.com/QoroQuantum/divi/commit/a477bbfd7cd72a022c057d09bea53188df8af331), [e8b7a97](https://github.com/QoroQuantum/divi/commit/e8b7a973189730f16e9bed75c972866ab51414c3))
* **qprog:** add QUIVER, an adaptive directional-gradient optimizer ([2f68b8c](https://github.com/QoroQuantum/divi/commit/2f68b8ccbf27819202e9e2c1dc97b9c7db443dc3), [ade6347](https://github.com/QoroQuantum/divi/commit/ade63477d4382177e072dee8271149a8599ae810), [a3f8bdb](https://github.com/QoroQuantum/divi/commit/a3f8bdbb9fbd59de3cf0df950500459e326227c8))
* **qprog:** unified measurement API — `QuantumProgram.evaluate()` is the single entry point for measuring a program under a named `CircuitPreprocessor`, consolidating observable grouping and adaptive shot allocation in `MeasurementStage` ([485cfdd](https://github.com/QoroQuantum/divi/commit/485cfdd2905bfaa971aff7f5b08485db6ba69674), [4e791f3](https://github.com/QoroQuantum/divi/commit/4e791f37b8abd451803eb9cb3812821afefddf23))
* **qprog:** aggregation strategies are now first-class objects (`AggregationStrategy`/`BeamSearchStrategy`/`HierarchicalStrategy`); the new `HierarchicalStrategy` enumerates combinations within small groups and merges pairwise instead of greedily pruning after each partition, better preserving solution validity. **Breaking:** this replaces the `beam_width`/`n_partition_candidates` keyword arguments on `aggregate_results`/`get_top_solutions` — pass `strategy=BeamSearchStrategy(beam_width=...)` for the previous behavior ([159c4a7](https://github.com/QoroQuantum/divi/commit/159c4a735a83c2d10be255eccf50c27b3b024bb1), [927cfc6](https://github.com/QoroQuantum/divi/commit/927cfc6a738e58550d7e9403abb9a408ad26ba99), [ea657ec](https://github.com/QoroQuantum/divi/commit/ea657ecec95d2fb1eeea97b4202975e063958247))
* **qprog:** accept PySCF and OpenFermion chemistry inputs — adds an optional `chem` extra; `VQE(molecule=...)` now accepts a PySCF `Mole`/restricted mean-field, and `hamiltonian=` on VQE/TimeEvolution/QAOA accepts an OpenFermion `QubitOperator` via `to_spo` (closed-shell/RHF only for now) ([6868ea9](https://github.com/QoroQuantum/divi/commit/6868ea96cbaecde930a49daf26a6f3a8a0272dbe))
* **qprog:** measurement groups now measure only observable-relevant qubits, shrinking sampling histograms while leaving expectation values unchanged (pass `measure_all_qubits=True` to opt out); also extends PCE past 64 qubits via a limb-based mask representation ([106f218](https://github.com/QoroQuantum/divi/commit/106f218bf9679d7de79a55eb3ada9fb246efb6a0))
* **backends:** QUBO characterization result API + warm-start helper — splits the characterization client into a `divi.backends.characterization` package exposing `CharacterizationResult` (regime/certificate/AR/refuse_reason/regime_diagnostics), a pydantic `CharacterizationOptions`, and a `qaoa_initial_params()` warm-start helper ([59d40e8](https://github.com/QoroQuantum/divi/commit/59d40e8d9d0e3794e90ea34fd35b09909d03ffea))
* **characterization:** configurable presets and analysis options, plus hardened job recovery — job IDs now survive ambiguous submit/retrieve failures, existing jobs can be polled, and terminal statuses are handled consistently ([b4dfdad](https://github.com/QoroQuantum/divi/commit/b4dfdad389d0e9f0bae586dda7e80162d66781a7))
* **qprog:** `ProgramEnsemble.dry_run()` previews a whole ensemble at once, with a new `format_dry_run` rendering the reports as a tree, one summary row each, or grouped by shape so a sweep collapses to its distinct configurations ([165693f](https://github.com/QoroQuantum/divi/commit/165693fc9b4fd979fd6a5cd75d5230db79bb2852))
* **qprog:** community-based QUBO decomposition via `CommunityDecomposer` ([6286455](https://github.com/QoroQuantum/divi/commit/628645531f492f2505a38a278586fa4ac0a8d7ee), [b8d74a5](https://github.com/QoroQuantum/divi/commit/b8d74a50dc7acf0e1449543eed419f23ed36f87a))
* **characterization:** typed properties for the classical baseline and constraint diagnostics — `classical_baseline`, `relaxation_bound`, `cost_gap_normalized`, `global_flip_symmetric`, `constraint_diagnostics`, and the safe-penalty interval — surfaced in the console report ([ae4c225](https://github.com/QoroQuantum/divi/commit/ae4c22554e75bfabbe23f9a6672ef694faf8a87b))
* **pipeline:** dry-run previews now report shots and cadence alongside circuit counts, plus a fingerprint of the objective for telling two programs apart, via a documented dataclass report (replacing an under-documented `NamedTuple`) ([d3dbd66](https://github.com/QoroQuantum/divi/commit/d3dbd665a6d1e2dfc9e8659cf6a9db4858493372))
* **pipeline:** routines now declare a cadence (recurring by default), so telling a routine re-evaluated across a working set from one that runs once no longer means hardcoding a routine name like `"sample"` ([cb6dd6f](https://github.com/QoroQuantum/divi/commit/cb6dd6fc6160b60676f27dae21368d173a087afb))
* **backends:** `QoroService.max_retries` defaults to unlimited polling instead of capping at 5000 attempts, so long-running jobs are no longer dropped; passing an int still caps attempts, and progress displays render an unlimited cap as `∞` ([f042368](https://github.com/QoroQuantum/divi/commit/f0423684b66db65e1e3160838855ee84e671f120))
* **backends:** expose noise config fields and validate `ExecutionConfig` ([#90](https://github.com/QoroQuantum/divi/issues/90)) ([5f10796](https://github.com/QoroQuantum/divi/commit/5f107966ec552940f8d677f822746b2d3cf8c095))

### 🐛 Fixed

* **circuits:** give QuEPP's symbolic-angle fallbacks a warning category ([292a267](https://github.com/QoroQuantum/divi/commit/292a267f68a32422cf9c9f424f8bdc1849a1ba0d))
* **circuits:** QN-SPSA's `build_overlap_meta` keeps its backward parameters disjoint from the ansatz's ([bc8f2fd](https://github.com/QoroQuantum/divi/commit/bc8f2fd73d44ed49910eb589f955fd67dae04ab0))
* **circuits:** stop ZNE from folding the caller's DAG in place ([76c0500](https://github.com/QoroQuantum/divi/commit/76c0500302a67f845713dd703498d73bd8c5201f))
* **pipeline:** correct what the stages report about themselves ([e87bbc5](https://github.com/QoroQuantum/divi/commit/e87bbc581d633f8211a218fd221b32c25c202687))
* **pipeline:** default `param_sets` to a shape the binding stage accepts ([055e8c7](https://github.com/QoroQuantum/divi/commit/055e8c70b96bfd77c0caa0bb77e024c7ba81b275))
* **pipeline:** keep the analytic expval path when `shot_distribution` is set ([de70c67](https://github.com/QoroQuantum/divi/commit/de70c67236e9fffd52a42ae919f0ce7710f9a95f))
* **pipeline:** reject circuit bodies that share a tag ([365da61](https://github.com/QoroQuantum/divi/commit/365da61a03a0e2878f0615b8af8d178f2257ca52))
* **pipeline:** reverse counts endianness in expectation conversion ([160b224](https://github.com/QoroQuantum/divi/commit/160b2244786cd1731b61615c0b0dad1e82045a8a))
* **qprog:** isolate optimizer RNG and purify pipeline-env building ([c399229](https://github.com/QoroQuantum/divi/commit/c399229c3e7f04e2b3d270254ef0d2d784683a3e))
* **qprog:** unseeded QDrift stays cohort-consistent under QNG ([875d4e1](https://github.com/QoroQuantum/divi/commit/875d4e1ceab5d3fbc51dbeb55efa2f52e87941c2))
* **qprog:** make `max_iterations` a total for every optimizer ([25d735b](https://github.com/QoroQuantum/divi/commit/25d735b1ae710b1ac4831fad1d1823184b91c70c))
* **qprog:** reject unclaimed `run()` and ansatz keywords ([cca7a44](https://github.com/QoroQuantum/divi/commit/cca7a441e867354dd05ac0a5e5584f601ee79c86))
* **qprog:** require `BinaryOptimizationProblem` for `PCE` — **breaking:** `PCE` no longer accepts a raw QUBO/HUBO matrix and raises a clear `TypeError` instead, matching QAOA's constructor; wrap the matrix in a `BinaryOptimizationProblem` ([cdb0bed](https://github.com/QoroQuantum/divi/commit/cdb0bed5b112c8c70c801068179a3d36beb7fbe6))
* **qprog:** stop `dry_run()` from disturbing the run that follows ([5a75a90](https://github.com/QoroQuantum/divi/commit/5a75a90cb687871be3880c79bfea01f2540d18d1))
* **quepp:** stop double-counting observable coefficients ([8be41ad](https://github.com/QoroQuantum/divi/commit/8be41ad9e04a4c6732bc79ca32b05265e42ae3a2))
* resolve review findings across ZNE, QNG, sampling, and counts conversion — ZNE's k-fold pass no longer duplicates barriers/measures/resets and rejects invalid scale factors up front; QNG raises an actionable error on a singular damped metric and `run()` rejects checkpointing for optimizers that cannot save state; counts-endianness reversal now applies to any bitstring→count mapping ([c670032](https://github.com/QoroQuantum/divi/commit/c670032ce02a8ac9fae2d9cce696d3f48034946f))

### 🔄 Changed

* **hamiltonians:** compute the QDrift keep/sample split once per batch ([2c59220](https://github.com/QoroQuantum/divi/commit/2c5922097c35c068c9612a2aa232a0d2beba7083))
* **pipeline:** carry measurement metadata on `MetaCircuit` ([d1f4fae](https://github.com/QoroQuantum/divi/commit/d1f4faeaec52a8798a5d9ec27a848cbc871c6071))
* **pipeline:** clarify cache identifier names ([3471e25](https://github.com/QoroQuantum/divi/commit/3471e2562c0c3b5bc8042d4e8220be728d7f0dcb))
* **pipeline:** introduce `StageOutput` as the stage return type ([94f14fe](https://github.com/QoroQuantum/divi/commit/94f14fe631d63d279321b9bfc36222b8ef897e01))
* **qem:** extract ZNE into its own `zne.py` module and derive `QEMStage.consumes_dag_bodies` from whether the protocol mitigates, instead of inline `_NoMitigation` checks ([d5ed005](https://github.com/QoroQuantum/divi/commit/d5ed00502159fdfdb2fc8efa6125623b66670220))
* **qprog:** QN-SPSA caches its overlap circuit and rejects zero-iteration runs ([c9bbc68](https://github.com/QoroQuantum/divi/commit/c9bbc68105b6f979002f8b45f3a7cd79fb8add0c))
* **qprog:** metric estimators share a single contract ([7e64879](https://github.com/QoroQuantum/divi/commit/7e64879d4c17fd37d3aa03071644f38ec468c089))
* **qprog:** reworked how programs build and run their measurement pipelines, landing shared execution/accounting in `QuantumProgram._execute`, a reusable expectation pipeline for cost circuits, and an extracted `SolutionSamplingMixin` ([3555bde](https://github.com/QoroQuantum/divi/commit/3555bded9ddeab3577291b687fb87cba0747d071), [0503927](https://github.com/QoroQuantum/divi/commit/05039279beb614ec571e37e094cb4fd33979c6e7))
* **qprog:** a program now exposes a single derived `n_params`, replacing five hand-written `n_layers * n_params_per_layer` computations ([742fc58](https://github.com/QoroQuantum/divi/commit/742fc585e942b65dbdbd81d67e35c03e1c6a889e))
* **qprog:** split optimizers into a package (one module per optimizer plus a shared `_linalg` helper) and harden best-result selection against non-finite losses across Scipy, Pymoo, MonteCarlo, and GridSearch ([e9f14e8](https://github.com/QoroQuantum/divi/commit/e9f14e80f440814816d4bc315a4918da8af09d13))

### 🔧 Internal

* **backends:** drop xfail from noise config e2e ([fe24ddb](https://github.com/QoroQuantum/divi/commit/fe24ddbc88e46899839c231f7fa3bc2fe0062fea))
* **backends:** skip the execution-config test on a PENDING race ([52d5ef7](https://github.com/QoroQuantum/divi/commit/52d5ef78b04dc09c80a1cf08033d1875e8242e8b))
* **deps:** upgrade qiskit to 2.5 and refresh dependencies ([40c391a](https://github.com/QoroQuantum/divi/commit/40c391a06ccd253421902a11d9ce07618dc4ca3b))
* enable uv package cache in setup-divi's `astral-sh/setup-uv` step and bump `actions/checkout` to v6 across workflows ([f893bad](https://github.com/QoroQuantum/divi/commit/f893badef13e059ca58447e4b710d69562090cb7), [d1a75c7](https://github.com/QoroQuantum/divi/commit/d1a75c77bd49ad595cf42653d29ca6ff76c3833d))
* refresh references to renamed ensemble classes — `GraphPartitioningQAOA`/`QUBOPartitioningQAOA` no longer exist; the partitioning workflow is `PartitioningProgramEnsemble` ([654c4b5](https://github.com/QoroQuantum/divi/commit/654c4b56ebd19e6fca28da0b7e32c165ffaceaf1))
* update pre-commit hooks to latest and apply Python 3.13 standards ([1a57ec3](https://github.com/QoroQuantum/divi/commit/1a57ec383fa3b341bba25c87a9e5f3c5e8cdfbfe))

### 📝 Documentation

* describe the shot-distribution strategies without ranking them ([c4a0182](https://github.com/QoroQuantum/divi/commit/c4a0182305c16e4845663da4ae7588dcc65d2a69))
* fix the QEM guide's cost figures and `reduce()` contract ([d97d4e0](https://github.com/QoroQuantum/divi/commit/d97d4e0d885b0cbbd7cb4dc3c8d0e8f7ae3ac43b))

## [0.12.1](https://github.com/QoroQuantum/divi/compare/v0.12.0...v0.12.1) (2026-06-09)

### 🐛 Fixed

* **reporting:** predict() no longer leaks a progress spinner in notebooks ([3ed90f7](https://github.com/QoroQuantum/divi/commit/3ed90f770349c565e73e3449ee5968288d06a634))

### 🔧 Internal

* **deps:** bump qoro-maestro to 0.2.14 ([728c39c](https://github.com/QoroQuantum/divi/commit/728c39c2962a53f1f3a846feb2925989d2e8e2df))

## [0.12.0](https://github.com/QoroQuantum/divi/compare/v0.11.1...v0.12.0) (2026-06-05)

### ✨ Added

* **backends:** expose Maestro noise models in divi; multi-observable QEM support ([0caeaf6](https://github.com/QoroQuantum/divi/commit/0caeaf6342a55aa684e9d03b6cb1fa769a77c4a9), [42775ab](https://github.com/QoroQuantum/divi/commit/42775abb2ecfa1069f314138b8cac39d04d84172))
* **backends:** adaptive shot allocation across measurement groups via `shot_distribution` on `MeasurementStage` ([f6d5a89](https://github.com/QoroQuantum/divi/commit/f6d5a8938dd6c25354826f09c31686ec43572c57))
* **backends:** parallel observable grouping in QEM ([d70c44d](https://github.com/QoroQuantum/divi/commit/d70c44d54721969d2d95d24ab0a30e137d54e8dd))
* **dry-run:** surface shot budget, per-stage depth/width stats, and QEM variance signal in dry-run output ([2724cd6](https://github.com/QoroQuantum/divi/commit/2724cd6073fd986e017924bcc22c8b7d87ee1a45))
* **hamiltonians:** `to_spo` now accepts PennyLane operators and `{pauli_string: coeff}` dicts in addition to `SparsePauliOp` pass-through ([d2c5858](https://github.com/QoroQuantum/divi/commit/d2c5858b3c355cf6b86f4a32357b898bae46f9d1))
* **hamiltonians:** new `qubo_to_spo` helper converts a QUBO matrix to `SparsePauliOp` with the loss constant folded in as an identity term ([d2c5858](https://github.com/QoroQuantum/divi/commit/d2c5858b3c355cf6b86f4a32357b898bae46f9d1))
* **pipeline:** analytic dry runs with exact fan-out counts via `Stage.dry_expand()` ([05ef63f](https://github.com/QoroQuantum/divi/commit/05ef63f183f0b166251ee8ce56ab4ca12289f620))
* **qprog:** QNN algorithm with feature-map encoders (`AngleEmbedding`, `ZZFeatureMap`) for supervised quantum machine learning ([0af2213](https://github.com/QoroQuantum/divi/commit/0af2213f16604b65789592596b9e85ad33bc0d15))
* **qprog:** `sample_solution()` runs only the final measurement step so trained parameters can be reused without re-running optimization; extended to `ProgramEnsemble` and replaces `compute_solution()` ([c33468a](https://github.com/QoroQuantum/divi/commit/c33468a18e9e48506e4bb0e04be3f8772a96a4ae), [ad0beee](https://github.com/QoroQuantum/divi/commit/ad0beeeb7b1780ef1972734d26a2fbb9a2b7b792))
* **qprog:** strict partition ensemble postprocessing via `get_top_solutions(..., strict=True)` ([4e8fe6e](https://github.com/QoroQuantum/divi/commit/4e8fe6edab950fbc47db1088afa75eb1cd73341b))
* **qprog:** data-binding pipeline for `CustomVQA` and PennyLane circuit ingestion via `qnode_to_meta`/`qscript_to_meta` ([fc8e371](https://github.com/QoroQuantum/divi/commit/fc8e371e2b4aea333808347644347f810edb73a3))
* **qprog:** `max_concurrent_programs` on `BatchConfig` caps ensemble concurrency and prevents batch-coordinator thread exhaustion ([f05386e](https://github.com/QoroQuantum/divi/commit/f05386e77c8c806baf351c2c6bab60a8e5206edf))
* **qprog:** `create_tsp_qubo` is now importable from `divi.qprog.problems` ([425f963](https://github.com/QoroQuantum/divi/commit/425f9630a847518d9f855592ed0d0b5ed73be6c7))
* **routing:** extended TSPLIB parser — supports EXPLICIT and GEO edge-weight types with conformant rounding ([7dcfe78](https://github.com/QoroQuantum/divi/commit/7dcfe788e34e12d0c04643e4746bd07c62031ded))
* **routing:** binary CE-QAOA encoding for TSP via `encoding="binary"` on `TSPProblem` ([7dcfe78](https://github.com/QoroQuantum/divi/commit/7dcfe788e34e12d0c04643e4746bd07c62031ded))

### 🐛 Fixed

* **qprog:** `BatchConfig(max_batch_size=N)` was silently ignored — executor pool now correctly caps at `min(max_batch_size, len(programs))`, preventing both undersized batches and thread exhaustion on large ensembles ([79ebbb9](https://github.com/QoroQuantum/divi/commit/79ebbb99d86537792fcf291ee8b36355430dd1cc))
* **hamiltonians:** wire-permutation bug that mis-decoded dict-input BQM solutions ([9c33a03](https://github.com/QoroQuantum/divi/commit/9c33a037e0a97949d88d1bd8afb5321f6f43d3c1))
* **qprog:** harden `ProgramEnsemble` re-dispatch and coordinator concurrency ([a3ecdba](https://github.com/QoroQuantum/divi/commit/a3ecdbaecbe07afac148d0e6ee341b984f925d6e))
* **qaoa:** enforce cost/mixer/wire_labels qubit-count alignment at construction time ([d996899](https://github.com/QoroQuantum/divi/commit/d996899289a6f514d628068681dc63e46b708a80))
* **pipeline:** restore imag-coeff warning accidentally dropped via the tuple-flatten path ([99696c1](https://github.com/QoroQuantum/divi/commit/99696c12d8f062fd3534b8787904a43a5ffc5f1f))
* **pipeline:** surface warning when QuEPP's zero-path no-op would silently pass through noisy results ([99696c1](https://github.com/QoroQuantum/divi/commit/99696c12d8f062fd3534b8787904a43a5ffc5f1f))
* **pipeline:** take the bound path under per-group shot allocation ([1ff4275](https://github.com/QoroQuantum/divi/commit/1ff42758cfdb6605dafcd77472b7d15f0e2ef718))
* **backends:** magnitude-based truncation for factored QUBO payloads ([91061a5](https://github.com/QoroQuantum/divi/commit/91061a56e39c90c113f4acb2c43631a53e31a3fd))
* guard `shot_groups` merge kwargs and custom shot-distribution truncation ([905d3c8](https://github.com/QoroQuantum/divi/commit/905d3c888ba3b145f18d979246f409a7b1ef3455))
* `noisy_execute` should not strip measurements ([7cb2cb3](https://github.com/QoroQuantum/divi/commit/7cb2cb3b2019eaa8b1eda83732f74a8a64632774))
* set seed in `noisy_estimate_montecarlo` ([5442fe2](https://github.com/QoroQuantum/divi/commit/5442fe2790d53e0710d9bc340cc02f4286163ec7))
* stress-test hardening for ensembles, QAOA, QUBO, and reporting ([19b0e76](https://github.com/QoroQuantum/divi/commit/19b0e76a03c20b69686404c7ed79c3ea1641e2eb))
* **ZNE:** implement missing dry-run feature ([1256650](https://github.com/QoroQuantum/divi/commit/125665024befee8773b174a666791c6ce5f17dfc))

### 🔄 Changed

* **hamiltonians:** migrate Hamiltonian arithmetic to `SparsePauliOp` across trotterization, Ising-conversion, and QAOA cost-layer paths; adds thread-safe PL↔SPO cache with LRU cap ([9c33a03](https://github.com/QoroQuantum/divi/commit/9c33a037e0a97949d88d1bd8afb5321f6f43d3c1))
* **hamiltonians:** `qubo_to_ising` rewrites Pauli-sum construction from O(N²) to O(N) ([d050730](https://github.com/QoroQuantum/divi/commit/d05073098f547bfb72f1b711fecf806e16c50d7d))
* **qprog:** Qiskit-native internals for QAOA/VQE/TimeEvolution ([99ba3a6](https://github.com/QoroQuantum/divi/commit/99ba3a6214a5dbf8984e82de436a6d3d94ccd675))
* **qprog:** cancellation unified across single-program, pipeline, and ensemble run paths ([76c7b4e](https://github.com/QoroQuantum/divi/commit/76c7b4e503cab74bd9cb367f651e25706ec51fd2), [415d7e4](https://github.com/QoroQuantum/divi/commit/415d7e4e53a4ac2c96827c4da8feab4d34713441), [53c5c9f](https://github.com/QoroQuantum/divi/commit/53c5c9fe448942b5f9f196dd9bd64a1e18205eeb))
* **qprog:** introduce `ObservableMeasuringMixin` across observable-measuring programs ([41b7b70](https://github.com/QoroQuantum/divi/commit/41b7b708bcb1aaf6f7f36cec7914d2dc51a7b485))
* **qprog:** cache parametric `MetaCircuit` across `TimeEvolutionTrajectory` time points ([fa786c1](https://github.com/QoroQuantum/divi/commit/fa786c153dd62b6561c2df82c13950571a140d22))
* **qprog:** standardize precision and hoist `QuantumProgram` properties ([981657e](https://github.com/QoroQuantum/divi/commit/981657e8e7ca1ed54f9542628365e7fe2bd54290))
* **qprog:** tighten QAOA ansatz, cache safety, and doc notes ([4ae1056](https://github.com/QoroQuantum/divi/commit/4ae1056a309e2d7a570e53894a899d0771eefc66))
* **qaoa:** emit Qiskit gates directly in cost circuit construction ([83f558e](https://github.com/QoroQuantum/divi/commit/83f558e460dfe4cde3a7563ee66c2b6ee0445e70))
* **QoroService:** defer parameter binding via template submissions ([8443228](https://github.com/QoroQuantum/divi/commit/84432284e3c42fe21403054ddc06687bec9a639e))
* **maestro:** consolidate noise knobs into `MaestroConfig` ([3037c9e](https://github.com/QoroQuantum/divi/commit/3037c9e86abd8f8b5dd4448f0488794e14f4739c))
* **backends:** bandwidth-adaptive QUBO wire format for validation ([b2e5b72](https://github.com/QoroQuantum/divi/commit/b2e5b7256d6556cf67e7604c2c09a3f38c648259))
* **pipeline:** measurement grouping reported as a ÷K reduction factor in dry-run output ([115545c](https://github.com/QoroQuantum/divi/commit/115545cb991f572f3f10bbc1c68a128667ed87cb))
* **pipeline:** unify circuit-body QASM into one `MetaCircuit` field ([b7e79e9](https://github.com/QoroQuantum/divi/commit/b7e79e9b1ab19443bb3b0d3807917ba1b11b52e5))
* **reporting:** single Progress display, queue-only update lane, terminal-status enum ([51ce865](https://github.com/QoroQuantum/divi/commit/51ce8656cf750f72d503e14bf9897a8b72f1eb63))
* **ai:** hybrid retrieval with cross-encoder rerank and LLM scope classifier ([a5bfbf2](https://github.com/QoroQuantum/divi/commit/a5bfbf24ccabf67f11e139f69702e1b92252f030))
* **tutorials:** consolidate, reorganize, and de-noise tutorial notebooks ([cb3bc55](https://github.com/QoroQuantum/divi/commit/cb3bc55267598356af12e10eec8efa2ae44c864a), [bf1e468](https://github.com/QoroQuantum/divi/commit/bf1e4689aa331839ccf5de62f8c3324c16603a02))
* consolidate multi-observable handling, dedupe QuEPP/grouping paths ([4558ceb](https://github.com/QoroQuantum/divi/commit/4558cebcf2f37ce05b107609a79f0cdc5170a105))
* rename PennyLane import alias `qml` → `qp` across source, tutorials, and docs ([fcf6c08](https://github.com/QoroQuantum/divi/commit/fcf6c08ba8eb0b2062652e666f5d8e605552cedc))

### 🔧 Internal

* adopt pyrefly type checker; three-pass cleanup with tutorial-driven API hardening and type-native graph partitioning ([c278a2b](https://github.com/QoroQuantum/divi/commit/c278a2bdd9ec928c58cf3a33d52a2708d1e26dce), [a22504a](https://github.com/QoroQuantum/divi/commit/a22504ab25455c2a48906a15328b996679652ede), [000af2c](https://github.com/QoroQuantum/divi/commit/000af2c8b9b5eac184658131763256c566303286))
* add style-check workflow and pyrefly pre-commit hook ([8e14f84](https://github.com/QoroQuantum/divi/commit/8e14f841856e8886da992f48d70f92d78a58a05b))
* factor CI workflow setup into composite actions ([8a2fdf6](https://github.com/QoroQuantum/divi/commit/8a2fdf619fc351377d32ca82c76ca564efc10d19))
* **backends:** add `MaestroConfig` unit tests ([a86a27e](https://github.com/QoroQuantum/divi/commit/a86a27ed55fd048ea23e4877e06e34192cb41ce0))
* **tests:** reorganize test suite around per-package shared modules ([d263828](https://github.com/QoroQuantum/divi/commit/d2638288e1c49ae407cfc9b9e1d335a91461d5fa))
* tighten import boundaries ([0b32295](https://github.com/QoroQuantum/divi/commit/0b32295a6f28189e6d630cd835292df13f510c23))
* reduce batch size to avoid OOM issues ([394343e](https://github.com/QoroQuantum/divi/commit/394343ea0c3474c5e2e49abecec2523b1102509f))

### 📝 Documentation

* add QUBO characterization page and audit fixes ([02fc14f](https://github.com/QoroQuantum/divi/commit/02fc14f0aa8e49dbbfafda64a1164995f89557b1))
* **readme:** add Context7 callout for LLM coding agents ([9c69374](https://github.com/QoroQuantum/divi/commit/9c69374889cd812dd15cc31b0232e94f009d9e03))
* **ai:** fix llama-cpp-python install troubleshooting ([9657d84](https://github.com/QoroQuantum/divi/commit/9657d846bb1a4592eb2a8543d150f74993db70c4))

## [0.11.1](https://github.com/QoroQuantum/divi/compare/v0.11.0...v0.11.1) (2026-04-21)

### 🐛 Fixed

* **backends:** carry MaestroSimulator config via MaestroConfig ([df064d2](https://github.com/QoroQuantum/divi/commit/df064d2b5bcf721a5606a6e20959de2ef8912f0e))

## [0.11.0](https://github.com/QoroQuantum/divi/compare/v0.10.0...v0.11.0) (2026-04-20)

### ✨ Added

* **quepp:** introduce QuEPP (Quantum Enhanced Pauli Propagation) error mitigation protocol, faithful to the original paper, with Monte Carlo sampling, noise-destruction warnings, controlled-rotation decomposition, and symbolic pipeline support; error mitigation is now available on `QuantumProgram` in addition to ensemble workflows ([6fab751](https://github.com/QoroQuantum/divi/commit/6fab7515efc7cc8d10bd4884f2a709d85b5f5a83), [287a7d3](https://github.com/QoroQuantum/divi/commit/287a7d34e75bcc114d1df2bdf8a08904845e774f), [5d13847](https://github.com/QoroQuantum/divi/commit/5d13847bf23451688d8cce37ee6683f7dfa3147e), [efb3003](https://github.com/QoroQuantum/divi/commit/efb30036f69a330c479be03ad2af7c0bd74c9637), [c8498ee](https://github.com/QoroQuantum/divi/commit/c8498eee597291276ae0d43166f1cdeec6159a18), [a41b90e](https://github.com/QoroQuantum/divi/commit/a41b90e755cd25fa4e2e2de2dccdfa63eaabaa89), [08c991d](https://github.com/QoroQuantum/divi/commit/08c991d4641be079e2976e95d5be40dcdc7537c2), [d91713d](https://github.com/QoroQuantum/divi/commit/d91713d2aae53875940eba4110a129cb5da28441), [b19856c](https://github.com/QoroQuantum/divi/commit/b19856c4f94e42444337fb2e5e5c91431a1492b2), [75dfb3a](https://github.com/QoroQuantum/divi/commit/75dfb3ae10f9a52323693be8fade240bbc29e6d0), [cdc0bfa](https://github.com/QoroQuantum/divi/commit/cdc0bfad79eb35650e2b0755dbc665f05b46bd00))
* **pipeline:** add dry-run introspection, upfront stage validation that catches misconfigurations before execution instead of mid-run, PennyLane/Qiskit spec stages, and optimized stage ordering ([d65d54e](https://github.com/QoroQuantum/divi/commit/d65d54e099de5c7b42d9f8c189b7580e98c39b9b), [087e775](https://github.com/QoroQuantum/divi/commit/087e7755d84d8c130bf731eeb8fe857aff9fe2f1), [c8498ee](https://github.com/QoroQuantum/divi/commit/c8498eee597291276ae0d43166f1cdeec6159a18), [9a5eea3](https://github.com/QoroQuantum/divi/commit/9a5eea34ce078345e5022ff12d316032e37851a2))
* **circuits:** add `LocalFoldPass` and fractional ZNE folding for fine-grained noise amplification control ([e8fc658](https://github.com/QoroQuantum/divi/commit/e8fc658780ed9b3837656e671a11ddb6e3685914))
* **circuits:** introduce DAG IR as the internal circuit representation ([#76](https://github.com/QoroQuantum/divi/issues/76), [229ec28](https://github.com/QoroQuantum/divi/commit/229ec2841b53482ecae3a4747dda224b14210ab1))
* **divi-ai:** add RAG-based documentation assistant ([#71](https://github.com/QoroQuantum/divi/issues/71), [b051ff2](https://github.com/QoroQuantum/divi/commit/b051ff28c1e9330d78d434b09e5261dc058cb003), [9db0bac](https://github.com/QoroQuantum/divi/commit/9db0bac7b44b41a5c3a0681e21bf4ab5a3817a10), [2b86702](https://github.com/QoroQuantum/divi/commit/2b867026cd07316ee8022883f8d31777aa11e93c))
* **viz:** add a loss-landscape toolkit with 1D/2D/PCA param-history scans, Nudged Elastic Band (NEB) path finding, and gradient-based analysis methods ([cbd3f4a](https://github.com/QoroQuantum/divi/commit/cbd3f4ace8e9440eeb563da0d7f14500abd4f0d8), [c967efe](https://github.com/QoroQuantum/divi/commit/c967efea1de60aa8cca44918b9a7bd6ad1c9ff7b))

### 🐛 Fixed

* **backends:** handle >64-qubit histograms in the QH1 decoder ([37be427](https://github.com/QoroQuantum/divi/commit/37be427782ada673386d138a7758353bd08eda11))
* **circuits:** reject QASM3 headers in the validation parser ([3c1d93f](https://github.com/QoroQuantum/divi/commit/3c1d93f59816911387370b5dc6313a1f361f13eb))
* **ensemble:** handle `FAILED` job status with a clean shutdown instead of hanging ([5de823c](https://github.com/QoroQuantum/divi/commit/5de823c378d1a82e21db146389e42e77d8ec9cd1))
* `disable_logging()` now suppresses Rich progress spinners in addition to log output ([0fd84d8](https://github.com/QoroQuantum/divi/commit/0fd84d8e5264f9be30c3e93d82d2ed3e1603f7e0))

### 🔄 Changed

* **qprog:** `run()` now returns `self` instead of a `(count, time)` tuple, enabling method chaining; constructor kwargs are now validated strictly and unknown arguments raise an error ([e03a6b1](https://github.com/QoroQuantum/divi/commit/e03a6b1e216c9db49d81e6f28ff1bfa2e757d55a), [d7532af](https://github.com/QoroQuantum/divi/commit/d7532afbb893e6bc72079e57f70d9737478c106d), [6975d44](https://github.com/QoroQuantum/divi/commit/6975d447d8b4968bed0c25a86565bbadfcac0030))
* **problems:** remove dead code, fix ensemble solution double-counting, and harden graph partitioning edge cases ([022eef2](https://github.com/QoroQuantum/divi/commit/022eef27a804c4a18f34492a03d3eb8c9dbf2472))
* **vqa:** remove mutable `curr_params` property in favor of explicit `run(initial_params=...)`; clarify algorithm override boundaries ([abd0bee](https://github.com/QoroQuantum/divi/commit/abd0bee8ee04e3c970547fabf2a22bbd8aea3733), [c0e8ef2](https://github.com/QoroQuantum/divi/commit/c0e8ef24e5f43eef47240623532fae265edf3a3a))

### 🔧 Internal

* migrate dependency manager from Poetry to uv ([#72](https://github.com/QoroQuantum/divi/issues/72), [74aa03e](https://github.com/QoroQuantum/divi/commit/74aa03e61929bb624af08c7c54b543e0c176afbf))
* add Python 3.13 to the testing matrix ([d8966ab](https://github.com/QoroQuantum/divi/commit/d8966ab8e22f2831c09e257a5ed7ec00e3282835))
* add Read the Docs configuration and manual dry-run wheel build workflow ([ca2a876](https://github.com/QoroQuantum/divi/commit/ca2a8764a8b02d947c5a1df734c62350fca81c6f), [4ccf7e4](https://github.com/QoroQuantum/divi/commit/4ccf7e42175101595ebc341404887065da301001))
* **divi-ai:** add unit tests and pre-commit hook for tutorials CI dry-run ([076a857](https://github.com/QoroQuantum/divi/commit/076a857e63ee180e4d9205be529b45552c70ffb7), [f99ab61](https://github.com/QoroQuantum/divi/commit/f99ab617ce24c4ee40ff26f4f7b003f57a2b8c13))
* remove unnecessary postponed-annotation imports ([b52a550](https://github.com/QoroQuantum/divi/commit/b52a550869ce6a9335c108961614a006835386a0))

### 📝 Documentation

* overhaul user guide, restructure API reference, audit public docstrings, and add snippet testing ([4ef988a](https://github.com/QoroQuantum/divi/commit/4ef988a072c94309aebd79d0c5e9319d7adbf1ce), [c9ea962](https://github.com/QoroQuantum/divi/commit/c9ea962d44dafd1fd8d9c4779ec4060820348634), [a7165f5](https://github.com/QoroQuantum/divi/commit/a7165f52e464e043acffd8a29a6f351502450891), [8106560](https://github.com/QoroQuantum/divi/commit/8106560de60c4aa6c2f0eb239c924feb8999bed9))

## [0.10.0](https://github.com/QoroQuantum/divi/compare/v0.9.0...v0.10.0) (2026-03-29)

### ✨ Added

* **QAOA:** extract domain logic into `QAOAProblem` class hierarchy ([8784ad7](https://github.com/QoroQuantum/divi/commit/8784ad7bfea78d5aa3dba5d83c35f2a5f13f1480), [67311bb](https://github.com/QoroQuantum/divi/commit/67311bba814f020e13258088fa4e69d860f67351), [d162be4](https://github.com/QoroQuantum/divi/commit/d162be4909f9805d636333b2a5c0070b241b401f))
* **MaestroSimulator:** add local `CircuitRunner` interface ([083f313](https://github.com/QoroQuantum/divi/commit/083f31380394d46c96b83dea67639c452f4256ca), [8b71588](https://github.com/QoroQuantum/divi/commit/8b7158854e49346ef9ac44ef8449e85fbf066546), [3d04c11](https://github.com/QoroQuantum/divi/commit/3d04c1182b961473131eafd96ed64787aaa917bb), [def239c](https://github.com/QoroQuantum/divi/commit/def239c0f71b52f150d952f7bd015fc0f98391d8))
* **QiskitSimulator:** add exact expectation value support via Qiskit Aer statevector ([860d5d5](https://github.com/QoroQuantum/divi/commit/860d5d58d734e800fd5c51f8ae0ff7c564e31e36))
* add Numba JIT compilation for hot-path functions ([fe654e5](https://github.com/QoroQuantum/divi/commit/fe654e5898889ab1c22959382398b2bb16a8dc30))
* implement Hamiltonian observable compression ([ee5697f](https://github.com/QoroQuantum/divi/commit/ee5697f46ea59d67e962449aab4f6c7fddc129c7), [7ecdc45](https://github.com/QoroQuantum/divi/commit/7ecdc4529cda7bae79d9cc796eaf65e610761203), [627de8d](https://github.com/QoroQuantum/divi/commit/627de8d37bb887350e48439071c36dad96daf04c), [d9bb311](https://github.com/QoroQuantum/divi/commit/d9bb311ef8868efa7381763951ee652d4f45cd88))
* **QAOA:** add `IterativeQAOA` with warm-started depth progression ([0266192](https://github.com/QoroQuantum/divi/commit/026619242be1a32c22d39646b21abba7c641b9e8))
* integrate QCC ansatz into divi's `Ansatz` framework ([7390862](https://github.com/QoroQuantum/divi/commit/739086288b27957a55435a5dd27300433511adc6), [b7e8ad2](https://github.com/QoroQuantum/divi/commit/b7e8ad242a04e6f61dd68f79c6fa293ea9c031ae))
* add routing problem support (TSP, CVRP) with CE-QAOA encoding ([c563c73](https://github.com/QoroQuantum/divi/commit/c563c739acaf8058b0112c9f23b9549455a54721), [eed8593](https://github.com/QoroQuantum/divi/commit/eed8593855db1f5fcc0edffbf16b072843af6529), [909dd96](https://github.com/QoroQuantum/divi/commit/909dd96e036093aca364410671615737c3ea1f0e))
* `MaxWeightMatchingProblem`: new problem class with edge-based partitioning ([5a9a630](https://github.com/QoroQuantum/divi/commit/5a9a630045460ff37967238c41436565803c11bb), [b30a744](https://github.com/QoroQuantum/divi/commit/b30a744618fefc7057b5d2a1a614d2c35eeb4708), [3614330](https://github.com/QoroQuantum/divi/commit/36143300c260c9a6d78db9902eb4da10e1e21538))
* `GridSearchOptimizer`: new optimizer for exhaustive parameter sweeps ([a61a3b6](https://github.com/QoroQuantum/divi/commit/a61a3b6bce0d9b6b5d61eadb82ba8cd6737a70e6))

### 🐛 Fixed

* **QAOA:** handle arbitrary `decode_solution_fn` return types in final computation ([68a2dcb](https://github.com/QoroQuantum/divi/commit/68a2dcb231f29cc94f207dce62c5b95c29660aba))
* **QDrift:** use Campbell's faithful protocol for non-commuting Hamiltonians ([be2da96](https://github.com/QoroQuantum/divi/commit/be2da96768cee52eef2bc1ef956031463a49948d))

### 🔄 Changed

* **MaestroSimulator:** replaces `ParallelSimulator` as the default non-noisy simulation backend; `ParallelSimulator` has been renamed to `QiskitSimulator` ([1a48f31](https://github.com/QoroQuantum/divi/commit/1a48f311bcb196f89b657f975093d31b8c5ab4c9), [28b391d](https://github.com/QoroQuantum/divi/commit/28b391d36929a61b7da88f261273ac864556aae8), [04be83b](https://github.com/QoroQuantum/divi/commit/04be83bc96496f29b620df8bd7e7bdfa80f9c60a))
* **ProgramEnsemble:** extract shared state into `PartitioningProgramEnsemble` base class ([574a594](https://github.com/QoroQuantum/divi/commit/574a594953d9d6380d538cc6e55e9bdd1287bc3f), [2feeda1](https://github.com/QoroQuantum/divi/commit/2feeda1280cd4a3644a85228333900d086519402))
* replace string-based `initial_state` API with `InitialState` class hierarchy ([5f7c970](https://github.com/QoroQuantum/divi/commit/5f7c9709efa6c875f472514e7945fdee17d5b5e4))

### 🔧 Internal

* CI, build, and tooling fixes (nightly versioning, PyPI publish script, Poetry routine, docs workflow, autoflake config) ([07f5b73](https://github.com/QoroQuantum/divi/commit/07f5b73756ceba6e12451e4d28f5ebb48b89df97), [97e7925](https://github.com/QoroQuantum/divi/commit/97e79258745f0b76f27e176aa685911a74bdc395), [ef30e36](https://github.com/QoroQuantum/divi/commit/ef30e3607a7b778d45b0ea166ca30222007e2b3e), [c368a08](https://github.com/QoroQuantum/divi/commit/c368a08cd59322e0e3660484230e4fc0899f07ea), [89f79fb](https://github.com/QoroQuantum/divi/commit/89f79fb91751699aca45be05e38094d8eabd5a54), [18b05c3](https://github.com/QoroQuantum/divi/commit/18b05c3b4421e19c752a7a8a24438ba172ae2f20))
* update dependencies (Maestro, pydantic, mitiq, dev deps) ([3b7aae5](https://github.com/QoroQuantum/divi/commit/3b7aae540e166782ed89a1a21b01ba60c42dd995), [f850889](https://github.com/QoroQuantum/divi/commit/f850889d759c3ae3644410ae5ea86a2abe92154c), [385de04](https://github.com/QoroQuantum/divi/commit/385de04e2e4c6bdd42b29505750d4a0c700cb8d1), [6c7c151](https://github.com/QoroQuantum/divi/commit/6c7c15158a8404ed21dddd4199610809f74c6473))
* code and test cleanup (`qubo_to_ising` extraction, sparse representation removal, test reorganization) ([753b597](https://github.com/QoroQuantum/divi/commit/753b5975a630a2bb9dd97cb4d2f8a1b81ce5c4d1), [23e11e5](https://github.com/QoroQuantum/divi/commit/23e11e51d322cc428fe5af6298792123e6b0e1f1), [64bf945](https://github.com/QoroQuantum/divi/commit/64bf945c4deff9ef789d1041797414758b61b704), [c085f00](https://github.com/QoroQuantum/divi/commit/c085f008f85b16a5a9434df3f38ad83702acfd97), [1fe3d06](https://github.com/QoroQuantum/divi/commit/1fe3d060c3941583c95fec5e45bb7a90131a5848), [ba03a59](https://github.com/QoroQuantum/divi/commit/ba03a5945285f9c516c9ce2711e83d6b40335931))

### 📝 Documentation

* fix DRY violations and stale import paths ([f4adada](https://github.com/QoroQuantum/divi/commit/f4adadaebd509f519d9801e289e81bec06c3a13c))

## [0.9.0](https://github.com/QoroQuantum/divi/compare/v0.8.0...v0.9.0) (2026-03-11)

### ✨ Added

* **HUBO support:** `QAOA` and `PCE` now support Higher-Order Unconstrained Binary Optimization (HUBO) problems in addition to QUBOs ([acaed60](https://github.com/QoroQuantum/divi/commit/acaed606b51773145dc00d277d22c8b5c1f889e0))
* `GraphPartitioningQAOA`: warnings when the graph problem is incompatible with partitioning, so you can avoid invalid configurations ([02a6f8d](https://github.com/QoroQuantum/divi/commit/02a6f8d2b91232e63942ca9f925222c2a87c75ab))
* `MetaCircuit`: circuits are now immutable and parameter binding in the pipeline is faster; the previous deep-copy workaround has been removed ([08b8498](https://github.com/QoroQuantum/divi/commit/08b849832f5a0a8c34a4525c017444aafae9ce93), [2e22dce](https://github.com/QoroQuantum/divi/commit/2e22dce63a25a86418e34f7b0b5bfaad8c8fc183))
* `ProgramEnsemble` (formerly `ProgramBatch`): renamed class; ensembles that use beam-search aggregation (e.g. `GraphPartitioningQAOA`, `QUBOPartitioningQAOA`) now expose `get_top_solutions(n=...)` to return the top-N global solutions from partition results, mirroring the single-program `get_top_solutions` API ([8fed611](https://github.com/QoroQuantum/divi/commit/8fed6115d0e886e77c337367dd4e298652babd69), [e22d1e7](https://github.com/QoroQuantum/divi/commit/e22d1e7aede8476c6b6aa1c5fac84a5590d99c2c))
* **Circuit batching:** `ProgramEnsemble` can batch many circuits into fewer jobs via `BatchConfig` to improve network utilization and avoid submitting many small jobs with very few circuits ([8fed611](https://github.com/QoroQuantum/divi/commit/8fed6115d0e886e77c337367dd4e298652babd69))
* `QoroService`: support for `SimulatorCluster` and clearer separation between QPU and simulator targeting ([fa77af9](https://github.com/QoroQuantum/divi/commit/fa77af9267c9f6e74ee6e8f4ac76e6e543fa63f6))
* `QoroService`: consolidated configuration module with property-based config access and support for execution config overrides per submission ([b67bb49](https://github.com/QoroQuantum/divi/commit/b67bb49770464cd08067e31e13f4ea21a5499644))
* `QUBOPartitioningQAOA`: you can now choose between `QAOA` and `PCE` as the underlying subprogram algorithm for partitioned QUBO solving ([1e3b418](https://github.com/QoroQuantum/divi/commit/1e3b418a3abf182064c5c8cc370340b31021055d))
* **Progress reporting:** loss values are now shown in progress bars for variational algorithms ([c8ff260](https://github.com/QoroQuantum/divi/commit/c8ff260e7353da2c5ae3c2315b5699294e52d092))
* `TimeEvolutionTrajectory`: new ensemble class for applying time evolution across multiple time points in one workflow ([562751a](https://github.com/QoroQuantum/divi/commit/562751a99440ef18c6e09135189512c44c097255))

### 🐛 Fixed

* `PCE`: `PCECostStage` is no longer tied to `MeasurementStage`; QUBO matrix energy double-counting has been corrected and solutions are now returned sorted by energy ([f682872](https://github.com/QoroQuantum/divi/commit/f682872cfdea7f368f24761dd07df976636f15a5))
* `QoroService`: `ExecutionConfig` can now be passed to `submit_circuits()` and is sent inline with job init, so execution config is applied at creation time instead of requiring a separate `set_execution_config()` call after submit (which could be too late if the job started before the config was applied); job-level overrides are now via `override_job_config` (formerly `override_config`) ([b58e3f1](https://github.com/QoroQuantum/divi/commit/b58e3f1e82c2e90def27dfe727d046c388a08430))
* `QoroService`: pagination no longer uses hardcoded values ([ed4573c](https://github.com/QoroQuantum/divi/commit/ed4573cfd6ce1d2d630c4bbb343db466f6283274))

### 🔧 Internal

* **Tutorials:** Refactored CI script for running tutorials ([18a827a](https://github.com/QoroQuantum/divi/commit/18a827ac2742ada03e5938c4a2a5a40609f988f2))
* **Tutorials:** Added missing shot reduction for the QUBO partitioning tutorial ([3a3a77a](https://github.com/QoroQuantum/divi/commit/3a3a77a3ce42ad4be33f21dcada5e526e44e85b6))
* **Batching:** Added private batching option to sort circuits before execution for reproducible runs ([1a92155](https://github.com/QoroQuantum/divi/commit/1a92155a1e40f56854cc45c05ca53d2ebea52e4d))
* **Docs:** Made Sphinx build in CI auto-detect venv when `sphinx-build` is not on PATH ([6b94366](https://github.com/QoroQuantum/divi/commit/6b94366ff0e7a3cae606127a46e70d009d8b258b))
* **CI:** Introduced nightly PyPI builds ([a86b7d6](https://github.com/QoroQuantum/divi/commit/a86b7d61b64cd4a6385d9ad082c992865f3f923a))
* **Tests:** Overhauled test suite based on audit report findings ([b99bc3b](https://github.com/QoroQuantum/divi/commit/b99bc3bee9141ea445999287ec43671321f68568))
* **Tutorials:** Refactored `run_tutorials.sh` with stricter error handling for non-sed'd tutorials ([df324e2](https://github.com/QoroQuantum/divi/commit/df324e27ee68e661d5bda7b26b1097e37fc6c5ab))
* **Tutorials:** Trimmed QUBO partitioning tutorial and increased VQE hyperparameter sweep tutorial timeout ([6e81a77](https://github.com/QoroQuantum/divi/commit/6e81a77551d5262252569d3406b2ae5f34e7bd6a))
* **Tutorials:** Replaced Nelder-Mead with Pymoo DE in ZNE tutorial for more meaningful results ([a13afcc](https://github.com/QoroQuantum/divi/commit/a13afcc621fef6400d011c3d94233207b8234cec))
* **Docs:** Updated documentation workflow to use Make for Sphinx and correct artifact path ([609af8a](https://github.com/QoroQuantum/divi/commit/609af8adc4cc0db3c003fe0a5d9498cabad67d20))

### 📝 Documentation

* Expanded selected docs to improve RAG retrieval ([7c7f2b5](https://github.com/QoroQuantum/divi/commit/7c7f2b56136fabf9ed645d415a0a21cf236875aa))
* Spelling corrections ([c2febfa](https://github.com/QoroQuantum/divi/commit/c2febfa722cce13b540b736df1f3b72d5b0c0a22))

## [0.8.0](https://github.com/QoroQuantum/divi/compare/v0.7.0...v0.8.0) (2026-02-21)

### ✨ Added

* `EarlyStopping` (and `StopReason`) in `divi.qprog.early_stopping` so variational algorithms can stop when convergence is reached ([aaf70f0](https://github.com/QoroQuantum/divi/commit/aaf70f05ed39e0874211ad1e23d1d51e1f90b336))
* Pipeline execution model for composing and running multi-step workflows ([#59](https://github.com/QoroQuantum/divi/issues/59)) ([b945836](https://github.com/QoroQuantum/divi/commit/b945836924347271d06470293bb2759fa9526715))
* `beam_search_aggregate` in `divi.qprog.batch` for the aggregation step when combining results from partitioned programs into a global solution ([301ffc9](https://github.com/QoroQuantum/divi/commit/301ffc9841acd44ef8d7ea2f4773ca43a1dbd3a6))
* `ExecutionConfig` for `QoroService` to control how jobs are run ([107b6e4](https://github.com/QoroQuantum/divi/commit/107b6e4927128ab683f35b3c6c7d514ef522150f))
* `TimeEvolution` — new `QuantumProgram` subclass in `divi.qprog.algorithms` for Hamiltonian time evolution ([#57](https://github.com/QoroQuantum/divi/issues/57)) ([dec65f4](https://github.com/QoroQuantum/divi/commit/dec65f42a37f062c517c3d54b6abf109741ce4e2))

### 🐛 Fixed

* `QDrift`: Coefficients are now re-scaled correctly before sampling so the approximated dynamics stay faithful to the original ([6f5f9ab](https://github.com/QoroQuantum/divi/commit/6f5f9ab367ce6103108cb28d96aba54acac7cc60))

### 🔧 Internal

* CI and tooling: tutorial timeouts, docs script, release-please config and manifest, grouping tutorial ([3b8dbc6](https://github.com/QoroQuantum/divi/commit/3b8dbc6b3f06ec34e387bf453e614e03c8945208), [8d7ffbf](https://github.com/QoroQuantum/divi/commit/8d7ffbf0cb1762cd3dc538d199f92d2a1fd5c17c), [a3fdd17](https://github.com/QoroQuantum/divi/commit/a3fdd17f08e308b9d3b6dee17faea2bd8b1bd800), [555e9bb](https://github.com/QoroQuantum/divi/commit/555e9bbef1290cf7c52feed5ede84b95bc4ecafd), [c6cddb9](https://github.com/QoroQuantum/divi/commit/c6cddb9657ae103c563eef56992fce56b9400b80))
* L-BFGS-B test corrections ([4c02d25](https://github.com/QoroQuantum/divi/commit/4c02d258bfc574d0ab067835cb03d6ac2a74039b))
* Improved test coverage for PCE, checkpointing, grouping, and core pipeline functions ([7e61cad](https://github.com/QoroQuantum/divi/commit/7e61cadbf8eaa16bb925ba28e2784d1439aea54f))

### 📝 Documentation

* Docs now use the Furo theme ([f3d02a2](https://github.com/QoroQuantum/divi/commit/f3d02a24e787a83ab2061eb40437ebde71729211))
* Pipelines guide: text diagram replaced with a Mermaid figure ([1d2ba3e](https://github.com/QoroQuantum/divi/commit/1d2ba3e3bed306810fb5499a77e1cb3fb0a94de1))

## [0.7.0](https://github.com/QoroQuantum/divi/compare/v0.6.1...v0.7.0) (2026-02-06)

### ✨ Added

* `VQEHyperparameterSweep`: add hamiltonian support ([#39](https://github.com/QoroQuantum/divi/issues/39)) ([5d57f90](https://github.com/QoroQuantum/divi/commit/5d57f904a846868c4eb51ff9c7c6dbb75c549167))
* `ParallelSimulator`: add circuit depth tracker ([2c57445](https://github.com/QoroQuantum/divi/commit/2c57445a293a9d1b8f07d4a9dc7ce28816d51280))
* `PCE`: add polynomial encoding and tests ([8537c5c](https://github.com/QoroQuantum/divi/commit/8537c5ca9318d11a86153aed2db7981ae3745cb5))
* `QAOA`: integrate QDrift and add tests ([666a9bd](https://github.com/QoroQuantum/divi/commit/666a9bd45ac38f575e88ae327395834a9fe81084))
* **Trotterization**: introduce `TrotterizationStrategy` object and add `QDrift` as a strategy ([4293a28](https://github.com/QoroQuantum/divi/commit/4293a28e0c442bd555d07137d170fa3f30dfb781))
* `PCE`: add decode_parities_fn attribute for custom bitstring decoding ([3c91b92](https://github.com/QoroQuantum/divi/commit/3c91b92197e27f9f4d1353148b4610c992882a23))

### 🐛 Fixed

* `PCE`: add missing support for expval backends for soft energy path ([70ce1cf](https://github.com/QoroQuantum/divi/commit/70ce1cf1c24c355ad5d603a4573c2692585aebec))
* **QASM parser:** fix not allowing scientific notation ([220f466](https://github.com/QoroQuantum/divi/commit/220f4668142e8264a00da2201e90cd06cc8f4b52))

## [0.6.1](https://github.com/QoroQuantum/divi/compare/v0.6.0...v0.6.1) (2026-01-21)

### 🐛 Fixed

* `Ansatz`: fix typo in ansatz argument for all-to-all connectivity ([e35c218](https://github.com/QoroQuantum/divi/commit/e35c218214b8822fecce1695f81fc44b1853bc5a))
* `PCE`: `get_top_solutions` now provides the decoded bitstrings in `PCE` ([6d4868f](https://github.com/QoroQuantum/divi/commit/6d4868f1e1f573a354f5c13908d59916d50349c4))

### 📝 Documentation

* fix outdated docs `QAOA` example ([c739d36](https://github.com/QoroQuantum/divi/commit/c739d36267c93dd4235409c1c6115bf75ae15342))

## [0.6.0](https://github.com/QoroQuantum/divi/compare/v0.5.0...v0.6.0) (2026-01-20)

### ✨ Added

* `SolutionEntry` dataclass and top-N solutions API in `VariationalQuantumAlgorithm`: added ability to extract the top-N best solutions from optimization runs, with `SolutionEntry` exported in `divi.qprog` for public API access
* `CustomVQA` class: new variational quantum algorithm class for generic parameterized PennyLane and Qiskit circuits, enabling users to define custom variational algorithms with arbitrary circuit structures
* `PCE` (Pauli Correlation Encoding) class: new VQE variant that encodes an N-variable QUBO into O(log2(N)) qubits by mapping each variable to a parity of the measured bitstring, with tutorial and refactored `_post_process_results()` in parent class for improved extensibility
* `CircuitTag` NamedTuple: new object for more robust circuit tagging, improving circuit identification and tracking throughout the execution pipeline
* Environment variable to disable progress bars in `LoggingProgressReporter`: added ability to disable progress bars when debugging via environment variable
* `create_backend_from_properties()` helper: added factory for building a populated `GenericBackendV2` from `BackendProperties` with normalization, qubit inference, and input validation

### 🐛 Fixed

* Fixed minor bug in `VariationalQuantumAlgorithm` final parameters extraction

### 🔧 Build

* Added `__init__` files to isort's skip configuration

## [0.5.0](https://github.com/QoroQuantum/divi/compare/v0.4.2...v0.5.0) (2025-12-12)

### ✨ Added

* `BinaryQuadraticModel` support in `QAOA`: added support for `dimod.BinaryQuadraticModel` as a QUBO problem input type, replacing the removed `qiskit-optimization.QuadraticProgram` support. `QAOA` now accepts BinaryQuadraticModel objects directly, with automatic conversion to matrix format for Hamiltonian generation. Includes comprehensive test coverage and updated tutorial (`tutorials/qaoa_binary_quadratic_model.py`)
* Checkpointing support for variational quantum algorithms: added comprehensive checkpointing functionality with `CheckpointConfig` class (including `with_timestamped_dir()` method) using Pydantic for JSON validation, enabling state saving and resuming of optimization runs. Includes `save_state()` and `load_state()` methods on optimizer classes, comprehensive user guide (`docs/source/user_guide/checkpointing.rst`), and tutorial example (`tutorials/checkpointing.py`)
* `ExecutionResult` dataclass: added a unified return type for `CircuitRunner.submit_circuits()` that handles both synchronous and asynchronous execution results. This provides a consistent interface for accessing results or job IDs across different backends
* `precision` parameter to `VariationalQuantumAlgorithm`: added configurable precision for QASM parameter formatting (defaults to 8 decimal places). The precision parameter controls the number of decimal places used when converting circuit parameters to QASM strings, affecting the size of QASM circuits sent to cloud backends. Higher precision values result in longer QASM strings and increased data transfer overhead
* Job cancellation support in `QoroService`: added `cancel_job()` method to cancel pending or running jobs on the Qoro Service API. The method returns a `requests.Response` object containing cancellation details (status, job_id, circuits_cancelled). Includes comprehensive test coverage for successful cancellation, permission errors (403), and conflict errors (409) when attempting to cancel non-cancellable jobs
* Cloud job cancellation integration in `ProgramBatch`: added automatic cloud job cancellation when local batch execution is interrupted. When a `ProgramBatch` is cancelled (e.g., via KeyboardInterrupt), unstoppable futures now trigger `cancel_unfinished_job()` on their associated programs to cancel remote cloud jobs, allowing polling loops to exit gracefully. Includes `_current_execution_result` tracking in `QuantumProgram`, proper error handling for race conditions (409 Conflict) when jobs complete before cancellation, and graceful termination via `_CancelledError` exception. Includes comprehensive test coverage

### 🔄 Changed

* Refactored `CircuitRunner` interface: updated `submit_circuits()` to return `ExecutionResult` instead of a raw job ID or result list. This change standardizes the interface for both synchronous (e.g., `ParallelSimulator`) and asynchronous (e.g., `QoroService`) backends
* Improved `ParallelSimulator` runtime estimation: enhanced the runtime estimation logic in `ParallelSimulator` to better account for instruction durations and parallel execution scheduling using a Longest Processing Time (LPT) algorithm
* Refactored type hints to use `numpy.typing` for improved type safety: updated type annotations across the codebase to use numpy's typing module for better type checking and IDE support
* Adapted `ProgramBatch` workflows to support stateful optimizers: updated workflow classes (`GraphPartitioningQAOA`, `QUBOPartitioningQAOA`, `VQEHyperparameterSweep`) to properly handle optimizer state persistence
* Thread-safe QuantumScript creation: refactored circuit creation to avoid using `make_qscript` for improved thread safety in parallel execution scenarios
* Refactored logging infrastructure to use Rich library: replaced custom `OverwriteStreamHandler` with `RichHandler` from the Rich library for improved log formatting and colorization. `LoggingProgressReporter` now uses Rich's `Console.status()` for message overwriting with spinners, providing better visual feedback during job polling and iteration updates. Removed ANSI escape sequence handling in favor of Rich's markup system
* Upgraded to Qiskit v2.2: updated Qiskit dependency from `<2.0` to `^2.2` with corresponding updates to `qiskit-aer` (unconstrained) and `qiskit-ibm-runtime` (updated to `>0.42` for Qiskit v2 compatibility)
* Refactored CMA-ES implementation: migrated `PymooOptimizer` CMA-ES method from pymoo's CMAES to the dedicated `cma` library for improved performance and better algorithm support. The optimizer now uses `cma.CMAEvolutionStrategy` for CMA-ES while maintaining pymoo's DE (Differential Evolution) implementation. This change improves checkpointing reliability and algorithm behavior
* Updated dependency constraints: relaxed version constraints for `numpy`, `pymoo` (updated to `^0.6`), `black`, and `isort` to allow latest compatible versions
* Refactored `QoroService.poll_job_status()`: replaced repetitive if-statements for terminal statuses (COMPLETED, FAILED, CANCELLED) with a set-based check for cleaner, more maintainable code
* Moved reporter initialization to `QuantumProgram` base class: reporter initialization logic moved from `VariationalQuantumAlgorithm` to `QuantumProgram` to provide consistent progress reporting across all program types. This eliminates code duplication and ensures all `QuantumProgram` subclasses have reporter support
* Renamed `job_id` kwarg to `program_id` in `QuantumProgram`: changed the kwarg name from `job_id` to `program_id` to avoid confusion with `ExecutionResult.job_id` (backend job identifier). The `program_id` is used for progress tracking in batch operations, while `ExecutionResult.job_id` represents the actual backend job identifier. Updated all workflow implementations and tests accordingly
* Updated progress bar labels: changed progress bar job name display from "Job {id}" to "Program {id}" for consistency with the `program_id` naming change
* Added docstring to `ProgramBatch.aggregate_results()`: added comprehensive docstring documenting the method's purpose, validation checks, and expected subclass behavior

### 🗑️ Removed

* Removed `QuadraticProgram` support from `QAOA`: removed support for `qiskit-optimization.QuadraticProgram` as a QUBO problem input type, along with the `qiskit-optimization` dependency. Replaced with `dimod.BinaryQuadraticModel` support for better compatibility with the broader quantum optimization ecosystem. The `qiskit-optimization` dependency and related converter (`QuadraticProgramToQubo`) have been removed from the codebase
* Removed unused `mode` parameter from progress bar: removed unused `mode` field from `ProgramBatch` progress bar task creation. The field was set but never used in any progress bar rendering logic
* Removed unused `_is_local` attribute from `ProgramBatch`: removed `_is_local` attribute that was only set but never referenced anywhere in the codebase

### 🐛 Fixed

* Fixed overflow issue with batched expectation values: corrected numerical overflow problem in expectation value calculations when processing large batches
* Fixed documentation issues: corrected various documentation hiccups and formatting problems
* Fixed `_raise_with_details()` to preserve response object: updated error handling to attach the HTTP response object to `HTTPError` exceptions, enabling proper error inspection in tests and error handling code
* Fixed Qiskit v2 compatibility issues: added stevedore error suppression in `ParallelSimulator` and test configuration to handle harmless plugin loading failures caused by `ProviderV1` removal in Qiskit v2. The errors occur when IBM backend plugins attempt to load deprecated interfaces but don't affect functionality

## [0.4.2](https://github.com/QoroQuantum/divi/compare/v0.4.1...v0.4.2) (2025-11-18)

### 🐛 Fixed

* Fixed `ProgramBatch` bug where `QuantumScript` operations got intermangled due to thread-unsafe implementation.

## [0.4.1](https://github.com/QoroQuantum/divi/compare/v0.4.0...v0.4.1) (2025-11-16)

### ✨ Added

* New test files for `CircuitRunner` (54 lines), `ParallelSimulator` (320 lines), Cirq integration (160 lines), QASM validation (338 lines), progress bars (170 lines), loggers (293 lines), and reporters (190 lines)
* Python 3.12 support in CI/CD test matrix alongside Python 3.11
* Autoflake to pre-commit hooks for automatic unused import and variable removal
* Ability to disable final computation step in variational quantum algorithms via `perform_final_computation` parameter

### 🔄 Changed

* Updated Poetry from version 1.8.5 to 2.2.1
* Replaced `Circuit` class with `ExecutableQASMCircuit` and `CircuitBundle` dataclasses for immutable circuit representation
* Replaced Pennylane's `split_non_commuting` transform with manual wire-based grouping implementation for improved observable grouping performance
* Changed `is_valid_qasm()` return type from `bool | str` to `bool` for clearer API, and renamed `validate_qasm_raise()` to `validate_qasm()`
* Moved `optimizer` parameter from `VQE` and `QAOA` constructors to parent `VariationalQuantumAlgorithm` class for consistent interface
* Refactored Cirq QASM parser and export functionality: moved from `divi/extern/cirq/` to `divi/circuits/_cirq/` with rewritten parser implementation
* Reorganized QASM validation and conversion files: moved from `divi/extern/cirq/` to `divi/circuits/`
* Updated Mitiq, Cirq, and Scipy dependencies
* Enhanced API documentation: improved docstrings and updated API reference documentation

### 🗑️ Removed

* Removed redundant `extern` module (Cirq code moved to `circuits/`, Scipy COBYLA implementation removed in favor of external dependency)

### 🐛 Fixed

* Fixed `QAOA` bug for non-integer graph labels
* Fixed parameter initialization in `VariationalQuantumAlgorithm` where user-provided `initial_params` were being overwritten by automatic initialization
* Fixed test failures related to removed `_meta_circuits` attribute and incorrect parameter ordering
* Fixed Sphinx documentation configuration to read from `project` section instead of deprecated `tool.poetry` section in pyproject.toml

## [0.4.0](https://github.com/QoroQuantum/divi/compare/v0.3.5...v0.4.0) (2025-11-10)

### ✨ Added

* Support for expectation value calculation in `QoroService` (Maestro backend): ability to compute expectation values directly without sampling when backend supports it
* `JobConfig` dataclass for improved job management in `QoroService`: provides structured configuration with validation, override capabilities, and QPU system resolution
* Ability to maintain older best parameters in new Monte-Carlo population via `keep_best_params` parameter in `MonteCarloOptimizer`
* Comprehensive Sphinx documentation: user guides covering core concepts, backends, optimizers, program batches, `QAOA`, `VQE`, and error mitigation, plus complete API reference
* GitHub Actions workflow for automated Sphinx documentation deployment to GitHub Pages
* Matrix-aware dependency caching for CI/CD workflows: caching keys that account for Python version matrix
* Coverage configuration for tests: `.coveragerc` file to track test coverage
* `reverse_dict_endianness` utility function for converting probability dictionaries between endianness conventions
* `supports_expval` property to `QPUSystem` class to expose expectation value calculation capabilities
* `VariationalQuantumAlgorithm` base class: new abstract base class extracted from `QuantumProgram` containing 872 lines of common variational algorithm logic (optimization loop, parameter management, loss tracking) for better code organization and reusability
* Comprehensive test suite for v0.4.0: new test files for `Optimizer` classes, `ProgramBatch`, `QuantumProgram`, `VariationalQuantumAlgorithm`, plus reorganized existing tests into `tests/backends/`, `tests/circuits/`, and `tests/reporting/` subdirectories

### 🔄 Changed

* Converted `QPU` and `QPUSystem` classes to frozen dataclasses for immutability and cleaner code
* Refactored `CircuitRunner` backend interface: replaced `isinstance()` checks with abstract properties `is_async` and `supports_expval` to enable polymorphism without concrete class dependencies
* Enhanced optimizer callback functions: ensured consistent parameter and cost array shapes across all optimizers, and updated type hints from `Callable | None` to `Callable[[OptimizeResult], Any] | None` for better type safety
* Refactored circuit management: renamed `_circuits` to `_curr_circuits` in `QuantumProgram` and `VariationalQuantumAlgorithm` to better reflect that it stores only the current iteration's circuits
* Simplified probability storage in `VariationalQuantumAlgorithm`: changed from storing `_best_probs` and `_final_probs` dictionaries to computing them on-demand using new `_process_probability_results()` method with `reverse_dict_endianness` for consistent endianness handling, and refactored `_perform_final_computation()` to accept keyword arguments
* Updated documentation and examples: changed `best_loss` retrieval method for `VQE` and `QAOA` algorithms, and enhanced user guide with backend selection and error handling strategies
* Improved Sphinx documentation configuration: enhanced `conf.py` with better metadata extraction and API reference organization
* Refactored `QuantumProgram` class: extracted variational algorithm logic into `VariationalQuantumAlgorithm` base class, reducing `QuantumProgram` from 759 lines to a more focused abstract base class
* Streamlined CI/CD workflows: consolidated and simplified GitHub Actions workflows for testing and documentation deployment
* Refactored progress reporting: extracted reporting logic from `QuantumProgram` into abstract `ProgressReporter` base class with `QueueProgressReporter` and `LoggingProgressReporter` implementations for better separation of concerns
* Enhanced progress bar display: improved polling status to show job ID with colored formatting and removed hardcoded `max_retries` parameter in favor of dynamic task fields
* Improved logger message handling: replaced `\c` prefix magic string with cleaner `append` attribute on log records for better message overwriting control
* Changed `use_circuit_packing` parameter handling in `QoroService` to explicitly default to `False` when `None`
* Simplified GitHub Pages deployment workflow: removed redundant artifact steps and enabled cancel-in-progress for concurrent deployments
* Updated Poetry dependency group syntax in CI/CD workflows: changed from `--only docs` to `--with docs` and `--with tutorials` to `--with testing`
* Updated tutorial examples: changed `MonteCarloOptimizer` to use `population_size` parameter instead of deprecated `n_param_sets`

### 🐛 Fixed

* Fixed `QoroService.submit_circuits()` bug where `override_config` was incorrectly applied, causing wrong config values to be used for job initialization and circuit submission

## [0.3.5](https://github.com/QoroQuantum/divi/compare/v0.3.4...v0.3.5) (2025-10-15)

### ✨ Added

* Pymoo optimizers integration: added `PymooOptimizer` class supporting CMAES (Covariance Matrix Adaptation Evolution Strategy) and DE (Differential Evolution) algorithms from the pymoo library
* `batched_expectation()` function: vectorized expectation value calculation for multiple observables across multiple shot histograms using matrix operations, replacing loop-based `ExpectationMP.process_counts()` calls for improved performance
* New job results endpoint support in `QoroService`: added JSON decompression routine for handling compressed job result payloads from Qoro API
* `initial_params` parameter to `QuantumProgram.run()`: ability to initialize program parameters instead of using random initialization
* Deterministic execution mode in `ParallelSimulator`: added `_deterministic_execution` parameter and `_execute_circuits_deterministically()` method for debugging non-deterministic behavior
* Graceful shutdown handling in `ProgramBatch`: improved cancellation logic that properly tracks which futures were successfully cancelled vs unstoppable

### 🔄 Changed

* Refactored `ParallelSimulator` to use Qiskit's built-in parallelism: replaced custom parallelization with Qiskit Aer's native parallel execution capabilities
* Swapped `ProcessPoolExecutor` with `ThreadPoolExecutor` in `ParallelSimulator`: changed from process-based to thread-based parallelism for better performance and resource usage
* Improved `submit_circuits` in `ParallelSimulator`: enhanced batch transpilation and execution with better error handling
* Enhanced runtime estimation: improved variable naming and clarity in execution time calculation
* Updated all docstrings and added missing ones across the codebase
* Standardized optimizer callback function signatures and parameter handling to support Pymoo optimizers

### 🗑️ Removed

* Removed static `simulate_circuit` method from `ParallelSimulator`: consolidated circuit execution into instance methods

### 🐛 Fixed

* Fixed `QoroService` tests: updated tests to match new init/add circuit submission flow
* Fixed test failures after optimizers interface change: updated test expectations for new optimizer signatures
* Fixed and simplified Qoro API tests behavior: improved test reliability and reduced flakiness

## [0.3.4](https://github.com/QoroQuantum/divi/compare/v0.3.3...v0.3.4) (2025-10-04)

### ✨ Added

* `GenericLayerAnsatz` class: flexible ansatz that alternates single-qubit gates with optional entanglers, supporting custom gate sequences and entangling layouts (linear, brick, circular, all-to-all)
* `Ansatz` abstract base class: new abstraction for all VQE ansaetze with `n_params_per_layer()` and `build()` methods for better extensibility
* Comprehensive test suite for ansaetze: 241 lines of tests in `test_ansatze.py` covering all ansatz implementations

### 🔄 Changed

* Restructured project for better modularity: moved `exp/` directory to `extern/`, moved backend-related files (`interfaces.py`, `qoro_service.py`, `qpu_system.py`, `_parallel_simulator.py`) to `backends/` subdirectory, moved circuit-related files to `circuits/` subdirectory, and reorganized test files to match new structure
* Improved QASM validation API: changed `is_valid_qasm()` return type from `bool` to `bool | str` to return error messages, and updated `QoroService.submit_circuits()` to use this improved validation with clearer error messages
* Enhanced QASM parser error handling: added validation to prevent redefinition of built-in gates with clearer error messages including line and column numbers
* Refactored VQE to use new `Ansatz` abstraction: extracted ansatz logic into `_ansatze.py` module, reducing VQE code complexity and enabling better extensibility
* Updated tutorial examples: modified tutorial examples to use new ansatz interface

### 🐛 Fixed

* Fixed wire order handling in expectation value calculation: updated to use `cost_hamiltonian.wires` when available instead of assuming integer wire indices, enabling support for non-integer wire labels
* Fixed sparse input bug in QUBO conversion: replaced `.A1` attribute access with `.tocoo()` method for proper sparse matrix handling in `convert_qubo_matrix_to_pennylane_ising()`
* Fixed test failures related to ansatz refactoring: updated VQE and VQE sweep tests to work with new `Ansatz` abstraction interface

## [0.3.3](https://github.com/QoroQuantum/divi/compare/v0.3.2b0...v0.3.3) (2025-09-18)

### ✨ Added

* `Optimizer` abstract base class: new abstraction replacing the `Optimizer` enum, with `ScipyOptimizer` and `MonteCarloOptimizer` concrete implementations for improved flexibility and extensibility
* `ScipyMethod` enum: new enum for scipy optimization methods (Nelder-Mead, COBYLA, L-BFGS-B) used by `ScipyOptimizer`
* `ProgressReporter` abstract base class: new abstraction for progress reporting with `QueueProgressReporter` and `LoggingProgressReporter` implementations, extracted from `QuantumProgram` for better separation of concerns
* Comprehensive tests for optimizer behavior and callback consistency: added tests in `test_core.py` to verify optimizer interfaces and callback function behavior
* ZNE tests: added comprehensive test suite for Zero Noise Extrapolation functionality in `test_core.py`

### 🔄 Changed

* Refactored optimizer interface: replaced `Optimizer` enum usage throughout codebase with new `Optimizer` abstract base class and concrete implementations (`ScipyOptimizer`, `MonteCarloOptimizer`)
* Extracted progress reporting logic: moved reporting functionality from `QuantumProgram` into separate `ProgressReporter` abstraction in new `reporter.py` module
* Enhanced `poll_callback` API in `QoroService.get_job_status()`: added `status` parameter to function signature to expose job status during polling
* Optimized result processing performance: refactored `_post_process_results()` in `QuantumProgram` to use `itertools.groupby` for more efficient grouping of execution results by parameter ID and QEM index
* Updated Pennylane version to fix autoray dependency issue
* Improved VQE sweep tutorial: minor enhancements to tutorial examples

### 🐛 Fixed

* Fixed ZNE errors: corrected ZNE implementation issues in `_post_process_results()` method
* Fixed progress bar reporter bugs: corrected lambda function signature in `QoroService.get_job_status()` default callback to accept both retry count and status parameters, and fixed conditional logic in `ProgramBatch.join()` method
* Fixed expected fail detection in tests: corrected test framework configuration for proper handling of expected test failures

## [0.3.2b0](https://github.com/QoroQuantum/divi/compare/v0.3.1b0...v0.3.2b0) (2025-08-28)

### ✨ Added

* Long description for PyPI package: added comprehensive package description to `pyproject.toml` for better PyPI presentation
* `QPU` and `QPUSystem` dataclasses: new frozen dataclasses for representing Quantum Processing Units and QPU systems with parsing functionality from Qoro API JSON responses, including `qpu_systems()` method in `QoroService` to fetch available systems
* `MoleculeTransformer` class: new utility class exported from `_vqe_sweep` module for molecular transformations
* `_raise_with_details()` method in `QoroService`: improved error handling helper that provides detailed error information when circuit submission fails

### 🔄 Changed

* Refactored `QoroService` class structure: moved QPU parsing logic to `_parse_qpu_systems()` function, added support for loading auth token from `.env` file via python-dotenv, improved constructor parameter handling, and integrated new `QPU` and `QPUSystem` dataclasses
* Updated `VQE` class API: changed constructor to accept `hamiltonian` (Pennylane Operator) and `molecule` (Pennylane Molecule) objects instead of `symbols`, `bond_length`, and `coordinate_structure` parameters, with optional `n_electrons` parameter
* Revamped `VQEHyperparameterSweep` class: improved molecular manipulation accuracy through z-matrices for more precise molecular geometry transformations
* Replaced Qiskit expectation value calculation functions with Pennylane equivalents: updated codebase to use Pennylane's native expectation value calculation methods
* Replaced all instances of `Optional` type hint with pipe operator (`|`): migrated codebase-wide from `Optional[T]` to `T | None` syntax for Python 3.10+ compatibility
* Updated tutorial examples: modified all tutorial examples to use new VQE API with `Molecule` objects and `Hamiltonian` inputs, and corrected ZNE tutorial to work with updated codebase

### 🗑️ Removed

* Deleted all MLAE (Maximum Likelihood Amplitude Estimation) functionality: removed `_mlae.py` module (182 lines) and `MLAE` class, along with `mlae_example.py` tutorial

### 🐛 Fixed

* Fixed Qoro API tests: updated test expectations to match new API behavior and QASM validation integration

## [0.3.1b0](https://github.com/QoroQuantum/divi/compare/v0.2.2b1...v0.3.1b0) (2025-08-22)

### ✨ Added

* `QUBOPartitioningQAOA` class: new `ProgramBatch` implementation for solving QUBO problems using partitioning and QAOA, supporting `QUBOProblemTypes` and `BinaryQuadraticModel` inputs with configurable decomposer and composer
* `is_valid_qasm()` function: lightweight QASM validation function in `divi/exp/cirq/_validator.py` (645 lines) that returns boolean indicating QASM syntax validity using lexer and parser implementation
* QASM validation integration in `QoroService.submit_circuits()`: added automatic QASM validation check that raises `ValueError` for invalid QASM strings before submission
* Comprehensive test suite for QUBO partitioning: 218 lines of tests in `test_qubo_partitioning.py` covering `QUBOPartitioningQAOA` functionality
* Enhanced graph partitioning tests: expanded test coverage in `test_graph_partitioning.py` with 230 additional lines
* Extended VQE sweep tests: added comprehensive tests for new VQE input formats (Molecule objects and Hamiltonian inputs) in `test_vqe_sweep.py` with 473 additional lines
* `_task_fn` attribute in `ProgramBatch`: added configurable task function support for custom program execution workflows
* `reset()` method validation in `ProgramBatch.create_programs()`: added check to prevent creating programs when dictionary is not empty, requiring explicit reset

### 🔄 Changed

* Updated VQE tests: modified `test_vqe.py` (163 additional lines) to work with new VQE API accepting `Molecule` objects and `Hamiltonian` inputs instead of symbols/coords/bond_length
* Improved `ProgramBatch` cleanup logic: enhanced `__del__` method with proper manager shutdown, better queue cleanup, and improved progress bar termination handling
* Refactored `linear_aggregation()` function in graph partitioning: improved type hints and function signature for better clarity and type safety
* Enhanced error handling in `QoroService`: improved error messages and exception handling, particularly in `submit_circuits()` method
* Updated graph partitioning implementation: improved `_node_partition_graph()` function and related partitioning logic

### 🐛 Fixed

* Fixed `QoroService` endpoint: corrected API endpoint from `/qpu_systems/` to `/qpusystem/` in `qpu_systems()` method
* Fixed QPU system name property: corrected property setter logic to properly handle `None` values and prevent infinite recursion when setting system name
* Fixed system name retrieval: improved logic to use system name from root `QPUSystem` object when available
* Fixed potential issues in `QoroService`: corrected conditional logic for QPU system name handling in `submit_circuits()` method

## [0.2.2b1](https://github.com/QoroQuantum/divi/compare/v0.2.1b1...v0.2.2b1) (2025-08-08)

### ✨ Added

* COBYLA optimizer implementation: added `fmin_cobyla()` function in `divi/exp/scipy/_cobyla.py` (342 lines) using pure-Python PRIMA implementation for constrained optimization, integrated into optimizer enum as `Optimizer.COBYLA`
* `use_circuit_packing` parameter to `QoroService` constructor: added boolean flag to enable circuit packing functionality for more efficient job submission
* `draw_partitions()` method in `GraphPartitioningQAOA`: added visualization function to draw graph partitions with nodes colored by partition assignment using matplotlib
* Maximum size constraint for subgraph partitioning: added `max_n_nodes_per_cluster` parameter to `PartitioningConfig` dataclass to limit subgraph size in `_node_partition_graph()` function
* Support for pymetis and Kernighan-Lin partitioning methods: added support for additional graph partitioning algorithms beyond spectral clustering
* Apache 2.0 license headers across the codebase: added comprehensive license headers to all source files with copyright notice and full Apache 2.0 license text
* Pre-commit hook for license header insertion: added automated license header insertion to pre-commit configuration for consistent license management
* `charge` parameter to `VQE` constructor: added optional charge argument for molecular calculations (defaults to 0)
* Improved job naming for partitioning: enhanced job name generation in graph partitioning workflows for better identification
* Progress bar behavior improvements for Jupyter: added `is_jupyter` parameter to `make_progress_bar()` function with manual refresh mode and improved terminal size handling in `OverwriteStreamHandler` for Jupyter notebook compatibility
* Python-dotenv support: added `python-dotenv` dependency and support for loading environment variables from `.env` files, including `.env` in `.gitignore`

### 🔄 Changed

* Renamed `Optimizers` enum to `Optimizer`: refactored enum name for consistency across codebase
* Added `use_packing` parameter to `QoroService.submit_circuits()` method: method-level parameter to override constructor-level circuit packing setting
* Refactored partitioning method parameter handling: improved parameter validation and error messages for unsupported partitioning methods
* Improved partitioning logic: refactored `_node_partition_graph()` and `perform_partitioning()` functions to return list of subgraphs instead of partition labels, added `partition_graph_with_max_nodes()` function for recursive partitioning with size constraints, and improved edge count validation

### 🐛 Fixed

* Fixed progress bar behavior in Jupyter notebooks: corrected terminal size detection and line clearing logic in `OverwriteStreamHandler` to work properly in Jupyter environments
* Fixed logger message formatting: corrected string slicing in `OverwriteStreamHandler.emit()` to properly handle message overwriting (changed from `[2:-1]` to `[2:-2]`)
* Fixed partitioning logic: corrected edge counting and subgraph validation in `_node_partition_graph()` to properly handle empty subgraphs and edge preservation

## [0.2.1b1](https://github.com/QoroQuantum/divi/compare/v0.1.0-beta.1...v0.2.1b1) (2025-08-07)

### ✨ Added

* Circuit cutting as a service: added `CIRCUIT_CUT` job type to `QoroService` with validation to ensure only one circuit is submitted for circuit-cutting jobs
* Noisy simulation support in `ParallelSimulator`: added `qiskit_backend` parameter (supports "auto" for automatic backend selection or specific backend names) and `noise_model` parameter for simulating noisy quantum circuits using Qiskit Aer
* Zero Noise Extrapolation (ZNE) implementation: added `ZNE` class in `divi/qem.py` (187 lines) using Mitiq library with `modify_circuit()` method for circuit folding and `postprocess_results()` method for extrapolation, supporting configurable scale factors and extrapolation factories
* QASM import/export functionality for QEM support: added `cirq_circuit_from_qasm()` and `cirq_circuit_to_qasm()` functions in `divi/exp/cirq/` module for converting between Cirq circuits and QASM strings, enabling QEM protocols like ZNE to work with circuit representations
* Cirq QASM parser and lexer for QEM support: added `_lexer.py` (126 lines) and `_parser.py` (889 lines) modules with PLY-based lexer and parser implementation for parsing QASM 2.0 syntax, including support for parameterized gates with `input` and `angle` keywords, required for QEM circuit manipulation
* Progress bars with polling info: added `_pbar.py` module (73 lines) using Rich library with `make_progress_bar()` function, `ConditionalSpinnerColumn`, and `PhaseStatusColumn` classes that display job progress, polling attempts, and final status
* Enhanced logging module (`qlogger`): improved `OverwriteStreamHandler` class (85 lines) with message overwriting support using `\c` prefix for updating progress messages on the same line, and better terminal size handling
* Circuit folding with modified Cirq conversion code: enhanced QASM export to properly handle parameterized circuits by modifying Cirq's QASM conversion to preserve Sympy symbols for parameters
* `CircuitRunner` abstract base class: added `divi/interfaces.py` (21 lines) with abstract `submit_circuits()` method for abstracting circuit execution, implemented by `ParallelSimulator` and `QoroService`
* Reporter infrastructure for progress tracking: added progress reporting system in `ProgramBatch` and `QuantumProgram` classes that integrates with progress bars and logging for real-time status updates

### 🔄 Changed

* Refactored `ParallelSimulator` to implement `CircuitRunner` interface: renamed `simulate()` method to `submit_circuits()` and made class inherit from `CircuitRunner` for consistent API
* Updated `QoroService` to implement `CircuitRunner` interface: renamed `send_circuits()` method to `submit_circuits()` and made class inherit from `CircuitRunner` for consistent API
* Enhanced circuit generation and parameter handling: improved `MetaCircuit` class to properly handle parameterized circuits with `measure_all=True` and symbol preservation in QASM export
* Improved error handling and logging: enhanced error messages and logging throughout codebase, particularly in circuit execution and progress reporting
* Updated tutorial examples: modified grouping tutorial to work with new API changes

### 🐛 Fixed

* Fixed instance variable conflict in `QuantumProgram`: resolved variable naming conflicts that were causing issues in program execution
* Fixed issues with standalone Sympy symbols: corrected QASM export to properly handle Sympy symbols in parameterized circuits, preventing Pennylane errors from unresolved symbols
* Fixed bug with postprocessing function in `ProgramBatch`: corrected postprocessing logic to properly handle results from batch execution

## [0.1.0-beta.1](https://github.com/QoroQuantum/divi/compare/...v0.1.0-beta.1) (2025-06-18)

### ✨ Added

* Initial release of Divi quantum programming library
* `QuantumProgram` abstract base class: core abstraction for managing quantum computations with abstract methods for circuit generation, parameter initialization, and result processing
* `VQE` (Variational Quantum Eigensolver) class: implementation supporting multiple ansatze (UCCSD, RY, RYRZ, Hardware Efficient, QAOA, Hartree-Fock) with molecular chemistry support via symbols, bond lengths, and coordinate structures
* `QAOA` (Quantum Approximate Optimization Algorithm) class: implementation for solving combinatorial optimization problems on graphs
* `GraphPartitioningQAOA` class: `ProgramBatch` implementation for solving large graph problems by partitioning into smaller subproblems using `QAOA`
* `ProgramBatch` abstract base class: framework for higher-order computations requiring multiple quantum programs, with abstract `create_programs()` method
* `VQEHyperparameterSweep` class: functionality for performing hyperparameter sweeps on `VQE` problems with molecular transformations
* `MLAE` (Maximum Likelihood Amplitude Estimation) class: implementation for amplitude estimation (later removed in v0.3.2b0)
* `Optimizers` enum: support for Nelder-Mead, Monte Carlo, and L-BFGS-B optimization methods with parameter shift rule for gradient-based optimization
* `QoroService` class: cloud-based quantum execution backend via REST API with job submission, polling, and result retrieval
* `ParallelSimulator` class: local quantum circuit simulator using Qiskit Aer with parallel execution support
* Observable grouping: efficient expectation value calculation for `VQE` using Pennylane's `split_non_commuting` transform to group commuting observables
* QUBO and Quadratic Program support: integration with Qiskit Optimization for solving Quadratic Unconstrained Binary Optimization problems and general Quadratic Programs via `QuadraticProgramToQubo` converter
* QASM circuit generation: basic QASM string generation from quantum circuits (import/export functionality added in v0.2.1b1)
* Seeding support: reproducible simulations via `seed` parameter in `QuantumProgram` and `ParallelSimulator`
* Progress reporting: basic progress tracking infrastructure integrated into `QuantumProgram` and `ProgramBatch` classes
* Logging infrastructure: centralized logging module (`qlogger`) with `OverwriteStreamHandler` for progress message updates
* Test suite: comprehensive pytest-based test coverage for core classes including `QuantumProgram`, `VQE`, `QAOA`, `GraphPartitioningQAOA`, `ProgramBatch`, and backend classes
* Tutorial examples: demonstration scripts for `VQE`, `QAOA`, and graph partitioning workflows
* Documentation: Sphinx-based documentation framework with API reference generation
* Development tooling: Poetry for dependency management and package building, pre-commit hooks with black and isort for code formatting

### 🐛 Fixed

* Fixed measurement phase bug: corrected measurement handling in quantum circuit execution
* Fixed Monte Carlo missing losses bug: resolved issue where losses were not properly tracked in Monte Carlo optimization
* Fixed `QAOA` partitioning bugs: corrected graph partitioning logic for `QAOA`-based workflows
* Fixed circuit chunking for large payloads: improved handling of large circuit submissions to `QoroService` API
