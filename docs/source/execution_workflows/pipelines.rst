Pipelines
=========

Every quantum program in Divi executes circuits through a **circuit pipeline**.
The pipeline models the journey from a high-level specification (e.g. a
Hamiltonian or a :class:`~divi.circuits.MetaCircuit`) to final, reduced results as a sequence of
composable **stages**.

This guide explains how the pipeline works, lists the built-in stages shipped
with Divi, and shows how to inspect a program before execution. Advanced
extension examples are collected in :doc:`pipeline_authoring`.

.. note::
   If you are using built-in algorithms like :class:`~divi.qprog.algorithms.VQE`, :class:`~divi.qprog.algorithms.QAOA`, or :class:`~divi.qprog.algorithms.TimeEvolution` you
   **don't need to interact with the pipeline directly** — each algorithm
   constructs its own pipeline internally. Most of this guide is for users who
   want to understand or inspect those internals. For extensions, continue to
   :doc:`pipeline_authoring`.

   One section is for everyone: :ref:`dry-run` previews what any program would
   submit before it executes a single circuit.  You do not need to understand
   anything below to use it.


How the Pipeline Works
----------------------

A :class:`~divi.pipeline.CircuitPipeline` is an ordered list of stages.
Execution has three phases:

1. **Expand** (forward pass) — Each stage transforms its input into an
   increasingly concrete representation.  The first stage (a
   :class:`~divi.pipeline.SpecStage`) converts the initial specification into a
   keyed batch of :class:`~divi.circuits.MetaCircuit` objects.  Subsequent stages
   (all :class:`~divi.pipeline.BundleStage` instances) transform or fan-out that
   batch — for example, splitting observables into compatible measurement groups,
   binding parameter values, or applying error-mitigation circuit variants.

2. **Execute** — The final batch is compiled to OpenQASM and submitted to the
   configured backend (:class:`~divi.backends.CircuitRunner`).  This step is handled automatically.

3. **Reduce** (backward pass) — Stages are visited in *reverse* order and each
   one collapses or aggregates the raw results using a token it saved during the
   expand pass.  The pipeline returns the fully reduced result to the caller.

.. mermaid::

   flowchart TB
       subgraph row1["Expand (Forward)"]
           direction LR
           A[SpecStage] --> B[BundleStage #1]
           B --> C[BundleStage …]
       end
       subgraph row2["Execute"]
           EXEC[Execute]
       end
       subgraph row3["Reduce (Backward)"]
           direction RL
           R1[Raw results] --> R2[Intermediate result]
           R2 --> R3[Final result]
       end
       row1 --> row2
       row2 --> row3
       style row1 fill:#CC3366,stroke:#e8e8e8
       style row2 fill:#CC3366,stroke:#e8e8e8
       style row3 fill:#CC3366,stroke:#e8e8e8

Batches and results are keyed by node keys, tuples of ``(axis_name, value)``
pairs that grow as stages fan out the batch. See :ref:`pipeline-data-model` for
node keys, batches and reading a result.

Built-in Stages
---------------

Divi ships with the following built-in stages:

.. list-table::
   :header-rows: 1
   :widths: 25 10 65

   * - Stage
     - Type
     - Description
   * - :class:`~divi.pipeline.stages.CircuitSpecStage`
     - Spec
     - Passes a single :class:`~divi.circuits.MetaCircuit` through as a one-element batch.
       Used by :class:`~divi.qprog.algorithms.VQE`, :class:`~divi.qprog.algorithms.CustomVQA`, and other algorithms that receive a pre-built circuit.
   * - :class:`~divi.pipeline.stages.PennyLaneSpecStage`
     - Spec
     - Converts PennyLane ``QuantumScript`` or ``QNode`` objects into MetaCircuits.
       Supports scalar and array parameters, and ``probs()``, ``expval()``, ``counts()`` measurements.
   * - :class:`~divi.pipeline.stages.QiskitSpecStage`
     - Spec
     - Converts Qiskit ``QuantumCircuit`` objects into MetaCircuits.
       ``ParameterExpression`` objects (e.g. ``2 * theta``) are preserved as sympy expressions.
   * - :class:`~divi.pipeline.stages.TrotterSpecStage`
     - Spec
     - Generates Trotterized circuits from a Hamiltonian for time-evolution and
       :class:`~divi.qprog.algorithms.QAOA` workflows.
   * - :class:`~divi.pipeline.stages.MeasurementStage`
     - Bundle
     - Splits multi-observable Hamiltonians into compatible measurement groups
       (using qubit-wise commutativity or other strategies) and declares the
       result format (counts, probabilities, or expectation values).
   * - :class:`~divi.pipeline.stages.ParameterBindingStage`
     - Bundle
     - Substitutes symbolic parameters with concrete numerical values to produce
       one circuit variant per parameter set.
   * - :class:`~divi.pipeline.stages.DataBindingStage`
     - Bundle
     - Fans each circuit out over a batch of input samples, binding the data
       parameters per sample. Used by :class:`~divi.qprog.algorithms.QNN` and any
       data-bound :class:`~divi.qprog.algorithms.CustomVQA`; adds the
       ``data_sample`` axis.
   * - :class:`~divi.pipeline.stages.QEMStage`
     - Bundle
     - Applies a :class:`~divi.circuits.qem.QEMProtocol` (e.g. ZNE) in the
       expand pass and reduces the scaled results in the reduce pass.
       See :doc:`../algorithms/improving_results_qem` for details.
   * - :class:`~divi.pipeline.stages.PauliTwirlStage`
     - Bundle
     - Generates randomised Pauli-twirl variants of each circuit.
       Used alongside :class:`~divi.pipeline.stages.QEMStage` when the QEM
       protocol requests twirls (e.g. ``QuEPP(n_twirls=10)``).


.. _dry-run:

Dry Run
-------

A dry run is a **sanity check on the pipeline you just constructed**, performed
before a single circuit executes.  It walks each pipeline's forward pass and
reports what that pipeline *is*: which stages it contains, in what order, what
each one fans out or reduces, and the shape of the circuits that come out the
end.

The counts it reports describe one pass through the pipeline, not a full
optimisation run (see :ref:`what-a-dry-run-does-not-tell-you`).

Call :meth:`~divi.qprog.QuantumProgram.dry_run` on any quantum program, then
pass the resulting dict to :func:`~divi.pipeline.format_dry_run` for the rich
tree output:

.. code-block:: python

   from pyscf import gto

   from divi.backends import MaestroSimulator
   from divi.circuits.quepp import QuEPP
   from divi.pipeline import format_dry_run
   from divi.qprog.algorithms import VQE
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import MolecularProblem

   h2_molecule = gto.M(atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr")

   vqe = VQE(
       MolecularProblem.from_molecule(h2_molecule),
       qem_protocol=QuEPP(truncation_order=1, n_twirls=10),
       backend=MaestroSimulator(force_sampling=True),
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
   )

   # Runs the forward pass without executing circuits, then pretty-print.
   format_dry_run(vqe.dry_run())

``format_dry_run`` prints a tree per pipeline showing the per-stage factor
(fan-out or reduction) and metadata.  Here is an abridged example of the
``cost`` tree for the program above, with some metadata rows trimmed. Its
numbers depend on the ansatz and the transpiler, so your output can differ:

.. code-block:: text

   cost
   ├── CircuitSpecStage [circuit] → 15
   │   ├── n_qubits: 4
   │   ├── n_2q_gates: 17
   │   └── depth: 30
   ├── PreprocessStage [PreprocessStage] → 1
   ├── QEMStage [qem_quepp] → ×9.33333
   │   ├── protocol: quepp
   │   ├── n_paths: 9
   │   └── n_clifford_sims: 9
   ├── PauliTwirlStage [twirl] → ×10
   │   ├── n_twirls: 10
   │   └── fast_path: False
   ├── MeasurementStage [obs_group] → ÷2.8
   │   ├── strategy: qwc
   │   ├── n_groups: 5
   │   ├── n_pauli_terms: 14
   │   └── shots_per_circuit: 5000
   ├── ParameterBindingStage [param_set] → 1
   │   ├── n_param_sets: 1
   │   ├── n_bound_params: 3
   │   ├── fast_path: True
   │   └── deferred_binding: False
   ├── Total (per evaluation): 15 × 9.33333 × 10 ÷ 2.8 = 500 circuits · 2,500,000 shots
   └── Summary: avg depth 30, width 4, 8500 2q-gates total

Reading the tree: the spec stage's ``15`` is the naive baseline, one circuit per
term of the observable, identity term included (``n_pauli_terms`` counts the 14
non-identity terms). ``×K`` stages fan out (QEM paths, twirls), ``÷K`` stages
reduce (observable grouping).  The ``Total`` line is what one pass through this
pipeline submits — **one evaluation** — and the ``Summary`` line describes the
*shape* of those circuits (depth, width, entangling-gate count).

``fast_path`` and ``deferred_binding`` describe how a stage produces circuits.
``fast_path: True`` means no later stage needs circuit DAGs, so the stage binds
parameters into QASM text templates instead of circuit DAGs. ``deferred_binding: True`` means the backend
substitutes parameter values itself (``CircuitRunner.resolves_parameters``), so
the stage submits one template plus a parameter matrix instead of bound
circuits.

The name in brackets after each stage is the *axis* it fans out over — the
dimension its extra circuits vary along (``[obs_group]`` one per commuting group,
``[twirl]`` one per twirl, ``[param_set]`` one per parameter vector,
``[data_sample]`` one per feature row).  A stage that declares no axis of its own
repeats its class name there, which is why ``PreprocessStage [PreprocessStage]``
looks redundant: it restructures circuits without adding a dimension.

For most optimizers one evaluation is one parameter vector (θ).  A *population*
optimizer binds its whole working set in a single pass, so there the count covers
all of them and the line says so explicitly:
``Total (per evaluation, all 10 parameter sets)``.

.. important::

   Those shape figures are **logical**: they are measured before transpilation,
   so they model no coupling map and include no routing SWAPs.  On a device whose
   qubits are not all-to-all connected, the submitted circuit is deeper and
   carries more entangling gates than reported.

**The report stops at one evaluation.**  How many evaluations an optimizer spends
per step, and how many steps a run takes, are not modelled here.

What the report *does* say about run structure is which routines recur: a
``PER_EVALUATION`` pipeline runs every time the optimizer evaluates, a ``ONCE``
pipeline runs one time (the final readout).  The ensemble roll-up keeps the two
buckets apart.

Data-bound programs add a ``data_sample`` axis. Its size multiplies observable
groups, mitigation branches, and population parameter sets. The report lists
data and trainable parameter counts separately.

.. note::

   ``predict()`` builds an unregistered inference pipeline, so it is not
   previewed. Its circuit count is samples × measurement groups.

.. note::

   ``strategy: analytic`` means the backend
   evaluates the observable directly; ``strategy: qwc`` means sampling circuits
   were grouped. Forcing sampling selects the latter; see
   :ref:`analytic-vs-sampling`.

``dry_run()`` is print-free — it returns a ``dict[str, DryRunReport]`` keyed by
pipeline name for programmatic use, so you can assert on pipeline structure in a
test or a notebook. It reports the routines a program registers; to preview a
custom routine, see :ref:`previewing a custom routine <custom-program-dry-run>`.

.. code-block:: python

   reports = vqe.dry_run()   # `vqe` from the example above
   cost = reports["cost"]

   # What is in this pipeline, and what does each stage do to the batch?
   # `factor` is the ratio of circuits out to circuits in, so a reduction reads as
   # a fraction: the ÷2.8 of the measurement stage is factor == 1 / 2.8.
   print([(s.name, s.factor) for s in cost.stages])
   print(cost.total_circuits)        # e.g. 500 — one evaluation (this optimizer: one θ)
   print(cost.cadence)               # PipelineCadence.PER_EVALUATION

A ``ONCE`` routine runs *at most* once — ``run(perform_final_computation=False)``
skips solution sampling altogether.

Metric-Optimizer Pipelines
~~~~~~~~~~~~~~~~~~~~~~~~~~

A dry run includes the pipelines an optimizer declares through
:meth:`~divi.qprog.optimizers.Optimizer.preprocessors`. A natural-gradient or
metric-based optimizer adds a ``metric`` pipeline (the Fubini-Study estimator,
:class:`~divi.qprog.optimizers.metrics.FubiniStudyMetricEstimator`, adds one
``metric[block N]`` per commuting block). Cadence labels (``Total (per
evaluation)`` against ``Total (once)``) keep these recurring pipelines separate
from the one-time ``sample`` pipeline. The optimizer guide documents each
optimizer's evaluation budget; a dry run still covers one evaluation.

.. _what-a-dry-run-does-not-tell-you:

What a Dry Run Does Not Tell You
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A dry run describes **pipelines**, not complete runs:

- It does not multiply by ``max_iterations`` or model line searches, gradients,
  baselines, or other optimizer call patterns.
- Shot totals reflect configured budgets, not provider billing. Analytic
  backends may report configured shots while consuming none.
- Default QEM/twirling previews preserve circuit counts but may report shape
  before rewriting. Use ``force_circuit_generation=True`` for post-rewrite
  depth and gate counts.
- It checks structure, not numerical quality.

When Dry Run Falls Back
~~~~~~~~~~~~~~~~~~~~~~~

If a consuming stage lacks ``dry_expand``, Divi uses its real ``expand`` to
avoid sharing mutable DAGs and emits
:class:`~divi.pipeline.DiviPerformanceWarning`. Counts remain correct. Stage
authors should implement ``dry_expand`` or declare
``consumes_dag_bodies=False`` when the stage does not mutate DAGs.

Dry Running an Ensemble
~~~~~~~~~~~~~~~~~~~~~~~

A :class:`~divi.qprog.ensembles.ProgramEnsemble` previews all sub-programs after
``create_programs()``. :func:`~divi.pipeline.format_dry_run` selects a layout
by ensemble size, or accepts ``style=``:

- ``"verbose"`` — a full tree per program.
- ``"compact"`` — one line per pipeline and a grand total.
- ``"grouped"`` — one tree per equivalent program structure. Different
  objectives remain separate; other differences appear as ``mixed (…)``.

Failures name the sub-program instead of returning a partial report. Cadence,
width, and depth remain separate in ensemble totals. See
:ref:`ensemble-dry-run` for a runnable example.

How Existing Algorithms Build Pipelines
---------------------------------------

A program declares **which measurement protocols** it runs over its prepared
state; :meth:`~divi.qprog.QuantumProgram.evaluate` assembles and runs the single
pipeline for any protocol. A program with a ``cost`` protocol (as
:class:`~divi.qprog.algorithms.VQE` has) evaluates expectation values or a
classical objective during optimisation; a program that extracts a solution
(through :class:`~divi.qprog.mixins.SolutionSamplingMixin`) adds a ``sample``
protocol that samples the probability distribution afterwards. Each pipeline is
spec stage, then the protocol's post-spec transform, then error mitigation
(plus Pauli twirls) when the QEM protocol applies to the result format, then the
terminal measurement stage. Whether mitigation rides a protocol is decided by
the QEM protocol itself (:meth:`~divi.circuits.qem.QEMProtocol.applies_to`).
For the hooks that define these pieces, see
:ref:`how-programs-assemble-pipelines`.

``ParameterBindingStage`` runs last by default — structural stages process the
symbolic circuit once instead of repeating work per parameter set.  When using
:class:`~divi.circuits.quepp.QuEPP`, this means QuEPP cannot normalise rotation
angles. ``QuEPP(sampling="exhaustive")`` binds parameters first. The default
``QuEPP(sampling="auto")`` uses the symbolic ordering.


Extending Pipelines
-------------------

To build custom algorithms, standalone pipelines, or stages, continue to
:doc:`pipeline_authoring`. That guide owns the extension contracts and complete
authoring examples; this page stays focused on understanding and inspecting
execution.


.. _measuring-observables:

Measuring Observables on a Sampling Backend
-------------------------------------------

A backend that computes expectation values itself evaluates the observable
directly. A sampling backend (``supports_expval=False``) returns only
bitstrings, so :class:`~divi.pipeline.stages.MeasurementStage` decides which
measurement circuits to run and how to turn their counts into an expectation
value. ``grouping_strategy`` chooses the circuits and ``shot_distribution``
splits the shots between them; :data:`~divi.pipeline.GroupingStrategy` lists
every grouping strategy.

To sample on a backend that would otherwise compute expectation values, see
:ref:`analytic-vs-sampling`.

Observable Grouping
~~~~~~~~~~~~~~~~~~~

Terms that commute qubit by qubit can be read from one circuit measured in a
shared basis. The default ``"qwc"`` groups them that way, ``"wires"`` groups
only terms that act on disjoint qubits, and ``None`` runs one circuit per term.

.. _adaptive-shot-allocation:

Adaptive Shot Allocation
~~~~~~~~~~~~~~~~~~~~~~~~

By default, each measurement group receives the backend's full shot count, for
``G × shots`` total. ``shot_distribution`` instead divides one ``shots`` budget
among all groups.

.. code-block:: python

   from divi.pipeline.stages import MeasurementStage

   # Concentrate shots on dominant Hamiltonian terms
   MeasurementStage(grouping_strategy="qwc", shot_distribution="weighted")

Available strategies (see :data:`~divi.pipeline.ShotDistStrategy`):

- ``"uniform"`` — equal split across groups.
- ``"weighted"`` — proportional to coefficient L1 norm, with exact total.
- ``"weighted_random"`` — the unbiased weighted-random operator estimator of
  `Arrasmith et al. <https://arxiv.org/abs/2004.06252>`_; it uses multinomial
  allocation and is reproducible with a seeded ``env.rng``.
- A callable ``(group_l1_norms, total_shots) -> per_group_shots`` for
  fully custom allocation.

A :meth:`~divi.qprog.QuantumProgram.dry_run` exposes allocations under
``env_artifacts["per_group_shots"]``. Variational algorithms accept the same
option directly, for example ``VQE(..., shot_distribution="weighted")``.

For ``"weighted_random"``, a group receiving zero draws contributes no sample;
the measured groups are inverse-probability weighted so the complete estimator
remains unbiased even when the total budget is smaller than the number of
groups. For other distributions, a zero-shot group is skipped and contributes
zero, which is generally biased. A :class:`UserWarning` reports the omitted
fraction of the Hamiltonian L1 norm in that case.

Allocation requires a sampling backend (``supports_expval=False``);
``grouping_strategy`` alone does not force sampling, and an expval backend
ignores ``shot_distribution`` with a warning (see :ref:`analytic-vs-sampling`).

Classical Shadows
~~~~~~~~~~~~~~~~~

``grouping_strategy="shadows"`` replaces fixed groups with random Pauli
classical shadows (`Huang, Kueng and Preskill
<https://arxiv.org/abs/2002.08953>`_). Each of the backend's ``shots`` is a
snapshot that measures every qubit in a uniformly random Pauli basis. A term is
estimated from the snapshots whose basis matches it on every qubit it acts on,
weighted by the inverse of that chance (``3**k`` for a term on ``k`` qubits),
so the estimate is unbiased. Snapshots that measure the same terms share one
circuit, and snapshots that measure no term are never submitted.

.. code-block:: python

   from divi.pipeline.stages import MeasurementStage

   MeasurementStage(grouping_strategy="shadows")

Variational algorithms accept the same option, for example
``VQE(..., grouping_strategy="shadows")``.

``grouping_strategy="biased_shadows"`` draws each qubit's basis from its own
distribution instead, fitted to the observable's coefficients to minimise the
variance bound of `Hadfield et al. <https://arxiv.org/abs/2006.15788>`_. A term
is then weighted by the inverse of its own matching chance, so the estimate
stays unbiased.

``grouping_strategy="derandomised_shadows"`` fixes the bases instead, choosing
them one qubit at a time with the derandomisation of `Huang, Kueng and Preskill
<https://arxiv.org/abs/2103.07510>`_, which measures terms with larger
coefficients in more bases. A term is estimated as the mean over the snapshots
that measure it. A term that no basis measures contributes zero, and a
:class:`UserWarning` reports how many terms that applies to.

- ``shots`` is the number of snapshots. Random bases are redrawn on every
  evaluation; derandomised bases are the same on every evaluation.
- Shadows take no ``shot_distribution`` and no ``COUNTS`` or ``PROBS``
  ``result_format_override``.
- A backend that computes expectation values itself returns the exact value,
  and a :class:`UserWarning` reports that no shadow was measured.
- Derandomised shadows raise with
  :class:`~divi.qprog.optimizers.RosalinOptimizer`, which draws its own random
  measurements.
- A :meth:`~divi.qprog.QuantumProgram.dry_run` reports ``snapshots`` and
  ``empty_snapshots``, the snapshots that measured no term and were not
  submitted.


What's Next
-----------

- :doc:`../api_reference/pipeline` — pipeline and stage classes
- :doc:`pipeline_authoring` — custom algorithms, standalone pipelines, and
  stage-author contracts
- :doc:`../algorithms/improving_results_qem` — :class:`~divi.circuits.qem.QEMProtocol` and error mitigation
- :doc:`../api_reference/qprog/algorithms` — :class:`~divi.qprog.algorithms.CustomVQA` and custom circuits
- :doc:`program_ensembles` — parameter sweeps and orchestration
