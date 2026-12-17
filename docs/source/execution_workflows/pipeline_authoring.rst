Pipeline Authoring
==================

This guide is for users implementing a custom algorithm, standalone pipeline,
or pipeline stage. Read :doc:`pipelines` first for the expand → execute → reduce
model, built-in stages, and dry-run inspection.

The examples progress from the supported high-level extension point
(:class:`~divi.qprog.algorithms.CustomVQA`) to custom specifications, bundle
stages, and full :class:`~divi.qprog.QuantumProgram` subclasses. Stage-author
contracts, validation, reducer helpers, and dry-run metadata follow the examples.

Start with CustomVQA
--------------------

Use :class:`~divi.qprog.algorithms.CustomVQA` when you already have a
parameterised PennyLane ``QuantumScript`` or Qiskit ``QuantumCircuit``. It
provides optimisation, histories, and checkpointing without custom pipeline
code; :doc:`framework_integration` has complete examples. Its cost pipeline is:

.. code-block:: text

   CircuitSpecStage → PreprocessStage → QEMStage → MeasurementStage → ParameterBindingStage

The :class:`~divi.qprog.algorithms.CustomVQA`,
:class:`~divi.qprog.algorithms.VQE`, and :class:`~divi.qprog.algorithms.QNN`
constructors also forward these options to
:class:`~divi.pipeline.stages.MeasurementStage`:

- ``grouping_strategy`` — how observable terms are measured; see
  :ref:`measuring-observables`.
- ``shot_distribution`` — a named or callable allocation strategy; see
  :ref:`adaptive-shot-allocation`.

Example::

    vqe = VQE(problem, ..., shot_distribution="weighted", grouping_strategy="qwc")


Feeding Parameter Values to a Standalone Pipeline
--------------------------------------------------

A standalone :class:`~divi.pipeline.CircuitPipeline` reads parameters from
``PipelineEnv.param_sets`` with shape ``(n_param_sets, n_params)``; its
:meth:`~divi.pipeline.CircuitPipeline.run` method has no ``params=`` argument.

The following example evaluates ⟨Z⟩ for two angles of a single-qubit Ry
rotation:

.. code-block:: python

   import numpy as np
   from qiskit import QuantumCircuit
   from qiskit.circuit import Parameter
   from qiskit.converters import circuit_to_dag
   from qiskit.quantum_info import SparsePauliOp

   from divi.circuits import MetaCircuit
   from divi.pipeline import CircuitPipeline, PipelineEnv
   from divi.pipeline.stages import CircuitSpecStage, MeasurementStage, ParameterBindingStage
   from divi.backends import MaestroSimulator

   ry_theta = Parameter("ry_theta")
   ry_qc = QuantumCircuit(1)
   ry_qc.ry(ry_theta, 0)

   ry_meta = MetaCircuit(
       circuit_bodies=(((), circuit_to_dag(ry_qc)),),
       observable=SparsePauliOp("Z"),
       parameters=(ry_theta,),
   )

   ry_pipeline = CircuitPipeline(stages=[
       CircuitSpecStage(),
       MeasurementStage(),
       ParameterBindingStage(),   # reads env.param_sets; placed last
   ])

   ry_env = PipelineEnv(
       backend=MaestroSimulator(),
       param_sets=[[0.0], [np.pi / 2]],   # 2 param sets, 1 param each
   )
   ry_result = ry_pipeline.run(initial_spec=ry_meta, env=ry_env)

   # EXPVALS remain lists inside PipelineResult; extract the first value.
   by_idx = {idx: v[0] for idx, v in ry_result.group_by_param_set().items()}
   # ⟨Z⟩ for theta=0 (|0⟩) ≈ 1.0; for theta=π/2 (|+y⟩) ≈ 0.0
   assert abs(by_idx[0] - 1.0) < 0.15, f"Expected ~1.0, got {by_idx[0]}"
   assert abs(by_idx[1] - 0.0) < 0.15, f"Expected ~0.0, got {by_idx[1]}"

Other useful :class:`~divi.pipeline.PipelineEnv` fields:

- ``shots_override`` — per-run shot count without backend mutation.
- ``collect_variance`` — records ``"cost_variance"`` in ``env.artifacts``: each
  result's shot-noise variance, keyed as the results are, carried through the
  stages after the measurement (a covariance matrix for a result of several
  numbers, ``nan`` with a warning where it cannot be carried);
  :meth:`~divi.qprog.QuantumProgram.evaluate` sets it for
  ``return_variance=True``.
- ``axes_to_preserve`` — axes that reduction must retain (see
  :meth:`~divi.qprog.QuantumProgram.evaluate_by_branch`).
- ``feature_batch`` — input matrix for
  :class:`~divi.pipeline.stages.DataBindingStage`.
- ``rng`` — generator for stochastic stage decisions.


Converting External Circuits
----------------------------

Use :class:`~divi.pipeline.stages.PennyLaneSpecStage` or
:class:`~divi.pipeline.stages.QiskitSpecStage` to run external circuits without
a ``QuantumProgram``. Both accept a circuit, sequence, or mapping. For example:

.. code-block:: python

   from qiskit import QuantumCircuit
   from divi.pipeline import CircuitPipeline, PipelineEnv
   from divi.pipeline.stages import QiskitSpecStage, MeasurementStage
   from divi.backends import MaestroSimulator

   qc = QuantumCircuit(2, 2)
   qc.h(0)
   qc.cx(0, 1)
   qc.measure([0, 1], [0, 1])

   pipeline = CircuitPipeline(stages=[
       QiskitSpecStage(),
       MeasurementStage(),
   ])

   env = PipelineEnv(backend=MaestroSimulator())
   result = pipeline.run(initial_spec=qc, env=env)
   print(result.value)  # {"00": ~0.5, "11": ~0.5}

.. tip::

   ``result.value`` squeezes a single expectation to ``float`` and returns a
   list for several expectations or a dict for probabilities/counts. Both
   dicts are keyed by bitstrings with qubit 0 leftmost.
   ``evaluate(...)`` instead returns unsqueezed values keyed by parameter-set
   index, such as ``{0: [1.0]}``.


.. _pipeline-data-model:

Node Keys and Batches
---------------------

Batches and results are keyed by **node keys** so that multi-stage expansion
and reduction stay consistent:

- **NodeKey** (from :mod:`divi.pipeline`): a tuple of ``(axis_name, value)``
  pairs. A single-circuit batch has a key like ``(("circuit", 0),)``. As stages
  fan out the batch, axes are appended, for example
  ``(("circuit", 0), ("obs_group", 2))`` after measurement grouping. Keys are
  preserved from the spec stage's ``expand`` through execute and into each
  stage's reduction.
- **MetaCircuitBatch**: a ``dict[NodeKey, MetaCircuit]``. The spec stage produces
  it; bundle stages consume and produce batches keyed by the same or extended
  keys.
- **Flow**: spec ``expand`` yields one batch of
  :class:`~divi.circuits.MetaCircuit`; bundle stages add axes (parameter sets,
  measurement groups); execute compiles to OpenQASM and runs on the backend;
  **reduce**, in reverse order, collapses results back to the final shape.
- **Reading single-circuit results**: use
  :attr:`~divi.pipeline.PipelineResult.value` for the natural shape: a scalar
  for a single-observable expectation value, a ``list[float]`` for several
  observables, a ``dict`` for probabilities and counts. ``result[()]`` is the
  pipeline-internal form after the spec stage strips its own axis. It exists
  only when the spec stage defines a ``reduce`` that collapses its axis; a spec
  stage without ``reduce`` leaves the axis in the key, so ``result[()]`` does
  not exist.


Writing a Custom SpecStage
--------------------------

For full control you can write a custom :class:`~divi.pipeline.SpecStage` and
construct a :class:`~divi.pipeline.CircuitPipeline` directly.

A ``SpecStage`` must implement ``expand``; combining results is optional:

- ``expand(spec, env)`` — Convert an input specification into a keyed batch of
  :class:`~divi.circuits.MetaCircuit` objects and return a
  :class:`~divi.pipeline.StageOutput`.
- ``reduce(results, env, token, *, key)`` — Combine one group of results:
  ``results`` maps each child's value on the stage's axis to its result, in
  arrival order. Defining it has the pipeline group the results that differ only
  on that axis and call it once per group; a stage without it passes its results
  through unchanged. ``env`` is the run's environment, the same for every group.
  ``key`` maps each other axis the group's results carry to its value there, so
  a group belonging to one parameter set finds that set's row of
  ``env.param_sets`` under ``key["param_set"]``. ``token`` is the stage's
  own token from ``expand``. A
  stage that sets ``tokens_by_item = True`` returns from ``expand`` a dict from
  the label of each circuit it received (its node key then the body tag it was
  handed) to that circuit's entry, and its ``reduce`` gets the entry of the
  group's circuit instead; a group with no entry raises
  :class:`~divi.pipeline.ContractViolation`.

Each :class:`~divi.pipeline.CircuitPipeline` memoizes its forward pass and
reuses it on identical inputs, so a deterministic stage needs no extra
declaration. Override ``cache_key_extras`` to list any live ``env`` inputs
``expand`` reads beyond its batch — for example ``env.backend.shots`` or
``env.evaluation_counter`` — so the cache invalidates when they change; set
``volatile`` to re-run the stage on every forward pass. Stages that decide the
measurement record that metadata — the result format and any per-group shot
allocation — on each :class:`~divi.circuits.MetaCircuit` they emit.

The following example implements a spec stage that creates a simple
Bell-state circuit and measures its probabilities:

.. code-block:: python

   from qiskit import QuantumCircuit
   from qiskit.converters import circuit_to_dag

   from divi.circuits import MetaCircuit
   from divi.pipeline import (
       CircuitPipeline,
       PipelineEnv,
       SpecStage,
       StageOutput,
   )
   from divi.pipeline.abc import MetaCircuitBatch
   from divi.pipeline.stages import MeasurementStage
   from divi.backends import MaestroSimulator

   class BellSpecStage(SpecStage):
       """Spec stage that produces a Bell-state circuit."""

       def __init__(self):
           super().__init__(name="bell")

       @property
       def axis_name(self):
           return "bell"

       def expand(self, spec, env):
           # Build the Bell-state circuit as a Qiskit QuantumCircuit and
           # lower it to a DAG — MetaCircuit stores tagged DAGs as its
           # working IR. The empty tuple ``()`` is this body's tag
           # (``QASMTag``); downstream stages extend the tag as they
           # rewrite the body.
           qc = QuantumCircuit(2)
           qc.h(0)
           qc.cx(0, 1)
           meta = MetaCircuit(
               circuit_bodies=(((), circuit_to_dag(qc)),),
               measured_wires=(0, 1),   # probs() over both qubits
           )

           # NodeKey: tuple of (axis_name, value); one entry for a single circuit
           batch: MetaCircuitBatch = {(("bell", 0),): meta}
           return StageOutput(batch=batch)

       def reduce(self, results, env, token, *, key):
           # One group per key without the "bell" axis, so the single
           # circuit's result collapses to key ().
           (value,) = results.values()
           return value


   # Build a minimal pipeline
   pipeline = CircuitPipeline(stages=[
       BellSpecStage(),
       MeasurementStage(),   # Declares probability-mode results
   ])

   # Run the pipeline
   env = PipelineEnv(backend=MaestroSimulator())
   result = pipeline.run(initial_spec=None, env=env)

   # BellSpecStage reduces the "bell" axis away, so the result collapses
   # to key () — use result.value for the natural dict shape.
   probs = result.value   # ≈ {"00": ~0.5, "11": ~0.5}
   assert isinstance(probs, dict)
   assert set(probs.keys()) == {"00", "11"} or len(probs) >= 1
   # result[()] is equivalent when the spec axis has been stripped.
   assert result[()] == probs

A ``BundleStage`` is inserted between the spec stage and the measurement stage.


Writing a Custom BundleStage
----------------------------

A :class:`~divi.pipeline.BundleStage` fans out a :class:`~divi.circuits.MetaCircuit`
batch by appending axis-tagged bodies to ``meta.circuit_bodies`` — it does **not**
extend the ``NodeKey`` in ``expand``.  The axis name (returned by the stage's
``axis_name`` property) appears as a new ``(axis_name, idx)`` pair appended to
each body's ``QASMTag`` tuple.  After execute, the pipeline strips that suffix
from each result key and hands the stage's ``reduce`` each group of results
that differ only in it, which it collapses into one value.

The canonical reference is :class:`~divi.pipeline.stages.PauliTwirlStage`:
its ``_expand_structural`` method iterates ``meta.circuit_bodies``, computes
twirl variants, and emits one MetaCircuit per parent key with all variants as
separate tagged bodies via ``meta.set_circuit_bodies(tuple(updated_bodies))``.

The following minimal example replicates each circuit body twice along a
``"replica"`` axis and averages the results in ``reduce``:

.. code-block:: python

   from qiskit import QuantumCircuit
   from qiskit.converters import circuit_to_dag
   from qiskit.quantum_info import SparsePauliOp

   from divi.circuits import MetaCircuit
   from divi.pipeline import (
       BundleStage,
       CircuitPipeline,
       PipelineEnv,
       StageOutput,
       average_values,
   )
   from divi.pipeline.abc import MetaCircuitBatch
   from divi.pipeline.stages import CircuitSpecStage, MeasurementStage
   from divi.backends import MaestroSimulator

   N_REPLICAS = 2

   class ReplicaBundleStage(BundleStage):
       """Fan out each circuit into N identical replicas and average results."""

       def __init__(self, n: int = N_REPLICAS):
           super().__init__(name="replica")
           self._n = n

       @property
       def axis_name(self):
           return "replica"

       @property
       def consumes_dag_bodies(self):
           # Re-tags the incoming DAGs without reading or mutating them, so
           # upstream stages can keep their analytic dry path.
           return False

       def expand(self, batch: MetaCircuitBatch, env: PipelineEnv) -> StageOutput:
           out: MetaCircuitBatch = {}
           for parent_key, meta in batch.items():
               # Fan out: append (axis_name, idx) to each body's QASMTag.
               # Each entry in circuit_bodies is (QASMTag, DAGCircuit).
               new_bodies = []
               for body_tag, dag in meta.circuit_bodies:
                   for i in range(self._n):
                       # Extend the tag tuple with the replica axis label.
                       new_tag = (*body_tag, (self.axis_name, i))
                       new_bodies.append((new_tag, dag))
               # set_circuit_bodies returns a new immutable MetaCircuit copy.
               out[parent_key] = meta.set_circuit_bodies(tuple(new_bodies))
           return StageOutput(batch=out)

       def reduce(self, results, env, token, *, key):
           # Average one circuit's replicas in any result format.
           return average_values(list(results.values()))


   # Build and run a minimal pipeline using the custom bundle stage.
   # CircuitSpecStage wraps the MetaCircuit and assigns the "circuit" axis;
   # ReplicaBundleStage appends a "replica" axis to each body.
   qc = QuantumCircuit(1)
   qc.h(0)
   meta = MetaCircuit(
       circuit_bodies=(((), circuit_to_dag(qc)),),
       observable=SparsePauliOp("Z"),
   )

   pipeline = CircuitPipeline(stages=[
       CircuitSpecStage(),
       ReplicaBundleStage(n=N_REPLICAS),
       MeasurementStage(),
   ])

   env = PipelineEnv(backend=MaestroSimulator())
   result = pipeline.run(initial_spec=meta, env=env)
   expval = result.value   # scalar float — averaged over N_REPLICAS replicas
   assert isinstance(expval, float)

The key mechanic: ``set_circuit_bodies`` replaces the body list on an
**immutable** :class:`~divi.circuits.MetaCircuit` (backed by
``dataclasses.replace``), so each stage works on its own copy.  The tag suffix
``(axis_name, idx)`` is the pipeline's bookkeeping token; the pipeline strips
it to find each group of replicas, and :func:`~divi.pipeline.average_values`
averages them in any result format.


.. _how-programs-assemble-pipelines:

How Programs Assemble a Pipeline
--------------------------------

A program declares **how it prepares its state** and **which measurement
protocols** it runs over that state. State preparation is two hooks:
``_spec_stage`` returns the :class:`~divi.pipeline.SpecStage` and
``_initial_spec`` returns its seed. A
:class:`~divi.pipeline.CircuitPreprocessor` pairs a post-spec ``MetaCircuit``
transform with a :class:`~divi.pipeline.ResultFormat` and an optional terminal
stage; each one is a measurement protocol.

.. code-block:: python

   # Simplified from quantum_program.py / variational_quantum_algorithm.py
   def _spec_stage(self):
       return CircuitSpecStage()                  # SpecStage → MetaCircuit batch

   def _initial_spec(self):
       # VariationalQuantumAlgorithm: returns self.cost_circuit (the cost ansatz).
       # A subclass can return another seed, such as a Hamiltonian.
       return self.cost_circuit

   def cost_preprocessor(self):
       # Public + overridable, e.g. to read raw counts instead.
       # identity transform, EXPVALS, recurring per evaluation (the defaults)
       return CircuitPreprocessor("cost", cache_key="cost")

   # A caller (e.g. an optimizer) measures the prepared state through one verb:
   #   losses = program.evaluate(params, program.cost_preprocessor())

``assemble_pipeline`` builds the single pipeline: spec stage, the protocol's
``PreprocessStage`` (its post-spec transform), error mitigation (plus Pauli
twirls) when the QEM protocol applies to the result format, then the terminal
measurement. :class:`~divi.qprog.VariationalQuantumAlgorithm` appends a
:class:`~divi.pipeline.stages.ParameterBindingStage` last; the base
:class:`~divi.qprog.QuantumProgram` does not (see below).

.. _custom-program-dry-run:

``dry_run()`` reports the routines a program *registers*, which is what
``_preprocessors()`` returns, not every pipeline the program runs. Calling
:meth:`~divi.qprog.QuantumProgram.evaluate` with an ad-hoc preprocessor
registers nothing, so a custom program that only does that returns ``{}``. To
make a routine previewable, add it to ``_preprocessors()``:

.. skip: next

.. code-block:: python

   def _preprocessors(self):
       return (*super()._preprocessors(), self._my_routine())

Optimizers that measure extra quantities, such as a metric, evaluate them with a
dynamic :class:`~divi.pipeline.CircuitPreprocessor` and declare them through
:meth:`~divi.qprog.optimizers.Optimizer.preprocessors`; the program folds those
into its own set, so a dry run includes them.


Custom QuantumProgram with ``evaluate``
---------------------------------------

For full control over state preparation and measurement, subclass
:class:`~divi.qprog.QuantumProgram` directly and implement ``_spec_stage`` and
``_initial_spec``.  Call :meth:`~divi.qprog.QuantumProgram.evaluate` with a
:class:`~divi.pipeline.CircuitPreprocessor` to measure the prepared state.

:meth:`~divi.qprog.QuantumProgram.run` is ``@abstractmethod`` — every
``QuantumProgram`` subclass must implement it, even as a thin wrapper, or
instantiation raises ``TypeError: Can't instantiate abstract class``.

``_initial_spec`` is only required when your subclass calls ``evaluate``; it
is intentionally not abstract so programs that never call ``evaluate`` (e.g.
those that assemble their own pipeline directly inside ``run``) do not need to
implement it.

A :class:`~divi.circuits.MetaCircuit` for EXPVALS mode is constructed with an
``observable`` keyword (a ``SparsePauliOp``); for PROBS/COUNTS mode use
``measured_wires`` instead, the qubits to sample in result-key order: bit ``k``
of every key is wire ``measured_wires[k]``.

Direct ``QuantumProgram`` subclasses with parameterised seed circuits must
override ``assemble_pipeline`` to add :class:`~divi.pipeline.stages.ParameterBindingStage`
themselves — the base class does not append one.  Skipping it raises
:class:`~divi.pipeline.abc.ContractViolation` at execution time.

.. code-block:: python

   import numpy as np
   from qiskit import QuantumCircuit
   from qiskit.circuit import Parameter
   from qiskit.converters import circuit_to_dag
   from qiskit.quantum_info import SparsePauliOp

   from divi.circuits import MetaCircuit
   from divi.backends import MaestroSimulator
   from divi.pipeline import (
       CircuitPipeline,
       CircuitPreprocessor,
       ResultFormat,
   )
   from divi.pipeline.stages import (
       CircuitSpecStage,
       MeasurementStage,
       ParameterBindingStage,
   )
   from divi.qprog import QuantumProgram

   class SingleQubitRotation(QuantumProgram):
       """Minimal QuantumProgram subclass: parameterized Ry rotation, measures Z."""

       def __init__(self, backend):
           super().__init__(backend=backend)
           theta = Parameter("theta")
           qc = QuantumCircuit(1)
           qc.ry(theta, 0)
           self._meta = MetaCircuit(
               circuit_bodies=(((), circuit_to_dag(qc)),),
               observable=SparsePauliOp("Z"),
               parameters=(theta,),
           )
           self._result = None

       def has_results(self) -> bool:
           return self._result is not None

       def _spec_stage(self):
           return CircuitSpecStage()

       def _initial_spec(self):
           return self._meta

       def assemble_pipeline(self, spec_stage, terminal_stage, *, result_format, extra_stages=()):
           # Direct QuantumProgram subclasses with parameterized circuits must add
           # ParameterBindingStage — the base class does not.
           return CircuitPipeline(stages=[
               spec_stage,
               *extra_stages,
               *self._build_mitigation_stages(result_format),
               terminal_stage,
               ParameterBindingStage(),   # last keeps binding on its fast path
           ])

       def run(self):
           preprocessor = CircuitPreprocessor(
               name="cost",
               # cadence defaults to PER_EVALUATION (recurring); pass
               # PipelineCadence.ONCE for a routine that runs a single time.
               result_format=ResultFormat.EXPVALS,
               terminal_stage=MeasurementStage(),
           )
           # evaluate() returns {param_set_idx: value} — value is unsqueezed:
           # a list[float] for EXPVALS, not a scalar.
           params = np.array([[0.0]])   # shape (n_param_sets=1, n_params=1)
           raw = self.evaluate(params, preprocessor)
           # raw == {0: [1.0]}  for theta=0 (|0⟩ state, ⟨Z⟩=1.0) — unsqueezed list
           self._result = raw[0][0]    # index the list to get the scalar

   program = SingleQubitRotation(backend=MaestroSimulator())
   program.run()
   # ⟨Z⟩ for theta=0 (|0⟩ state) ≈ 1.0
   assert abs(program._result - 1.0) < 0.15

``evaluate()`` returns ``{param_set_idx: value}`` where ``value`` is the
**unsqueezed** pipeline-internal form — e.g. ``{0: [1.0]}`` for a single
expectation value, not ``{0: 1.0}``.  Use
:attr:`~divi.pipeline.PipelineResult.value` (on the result of ``pipeline.run(...)``)
for the auto-squeezed scalar, or index the list directly as shown above.


Injecting a Custom Stage into an Optimizer-Driven Algorithm
-----------------------------------------------------------

This section reuses ``ReplicaBundleStage`` from `Writing a Custom BundleStage`_.

:class:`~divi.qprog.QuantumProgram` assembles every program's pipeline in
:meth:`~divi.qprog.QuantumProgram.assemble_pipeline`, which
:class:`~divi.qprog.VariationalQuantumAlgorithm` (the base of
:class:`~divi.qprog.algorithms.CustomVQA`, :class:`~divi.qprog.algorithms.VQE`,
:class:`~divi.qprog.algorithms.QNN`, etc.) inherits.  The ``extra_stages``
keyword is the injection seam: stages passed there are inserted directly after
the spec stage, so they always run before mitigation, the terminal measurement
and parameter binding.  Stages keep the tuple order, and the program's own
stages (such as its preprocessor stage) are already in it, so appending puts a
custom stage after them.  To inject a custom stage into a VQA-family program,
override :meth:`~divi.qprog.QuantumProgram.assemble_pipeline` and delegate to
``super()``:

.. code-block:: python

   from qiskit import QuantumCircuit
   from qiskit.circuit import Parameter
   from divi.qprog.algorithms import CustomVQA
   from divi.qprog.optimizers import ScipyOptimizer, ScipyMethod
   from divi.pipeline import ResultFormat
   from divi.backends import MaestroSimulator

   # ReplicaBundleStage is defined in the preceding custom-stage example.

   class ReplicatedCustomVQA(CustomVQA):
       """CustomVQA subclass that replicates every circuit N times."""

       def __init__(self, *args, n_replicas: int = 2, **kwargs):
           super().__init__(*args, **kwargs)
           self._n_replicas = n_replicas

       def assemble_pipeline(self, spec_stage, terminal_stage, *, result_format, extra_stages=()):
           return super().assemble_pipeline(
               spec_stage,
               terminal_stage,
               result_format=result_format,
               extra_stages=(*extra_stages, ReplicaBundleStage(n=self._n_replicas)),
           )

   # A minimal two-qubit circuit; the basis measurement reads as a sum of Z.
   circuit = QuantumCircuit(2, 2)
   circuit.ry(Parameter("theta"), 0)
   circuit.ry(Parameter("phi"), 1)
   circuit.cx(0, 1)
   circuit.measure([0, 1], [0, 1])

   program = ReplicatedCustomVQA(
       circuit,
       param_shape=(2,),
       n_replicas=2,
       max_iterations=3,
       backend=MaestroSimulator(),
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       seed=42,
   )

   # Verify the custom stage is present in the cost pipeline. ``dry_run`` is the
   # public way to introspect the assembled stages (no private access needed).
   # ``StageInfo.name`` is the stage *class* name (``type(stage).__name__``), not
   # the ``name=`` you may pass to a stage's constructor — match the class name.
   stage_names = [s.name for s in program.dry_run()["cost"].stages]
   assert "ReplicaBundleStage" in stage_names, f"Expected ReplicaBundleStage in {stage_names}"

   program.run()
   assert program.best_loss is not None

The ``extra_stages`` tuple is passed through every ``assemble_pipeline``
override in the MRO, so multiple mixins can each add their own stages
without conflicting.  The library uses the seam itself: the base
:class:`~divi.qprog.QuantumProgram` passes each program's preprocessor stage
through it, and :class:`~divi.qprog.mixins.DataBindingMixin` prepends its
data-binding stage when a feature batch is active.


Stage-Author Toolkit
--------------------

``reduce`` already receives one group, so a stage needs only to combine its
results. :func:`~divi.pipeline.average_values` averages a group's values and **works with
any result format**: scalars arithmetically, per-observable lists element-wise,
and probability or counts histograms over the union of their bitstrings, as in
the ``ReplicaBundleStage`` above.

.. code-block:: python

   from divi.pipeline import average_values

   assert average_values([1.0, 3.0]) == 2.0

Each stage names its own fan-out axis (returned from ``axis_name``). A finished
:class:`~divi.pipeline.PipelineResult` is keyed by the axes left in each key;
:meth:`~divi.pipeline.PipelineResult.group_by_param_set` reads one result per
parameter set, in index order, and
:meth:`~divi.pipeline.PipelineResult.group_by_branch_and_param_set` does the same when
other axes were preserved.

**Contributing dry-run metadata.** The per-stage ``metadata`` that
:func:`~divi.pipeline.format_dry_run` renders under each stage comes from the
stage's ``introspect(batch, env, token)`` method.  The base ``Stage`` returns
``{}`` (no metadata); override it to surface stage-specific detail in the
dry-run tree and on :attr:`StageInfo.metadata <divi.pipeline.StageInfo>`.  It is
called after ``expand`` with the post-expand batch, so it can report shapes the
stage just produced:

.. code-block:: python

   from typing import Any
   from divi.pipeline.abc import MetaCircuitBatch, PipelineEnv, StageToken

   def introspect(
       self, batch: MetaCircuitBatch, env: PipelineEnv, token: StageToken
   ) -> dict[str, Any]:
       return {"n_variants": self._n}


.. _differentiating-through-a-stage:

Differentiating Through a Stage
-------------------------------

A program's gradients and Hessians pass through the ``reduce`` of every stage in
its pipeline. The pipeline compiles the stages, once per structure of results it
sees, into a chain of operations over one flat array of numbers, and each stage
contributes the derivative of its operation. How a stage's operation is found
depends on the stage:

- **Built-in stages** hold their own weights: stacking a spec stage's circuits,
  averaging twirls or sampled Hamiltonians, the measurement stage's combination of
  terms into expectation values, ZNE's built-in linear and Richardson
  extrapolators, and a data-binding mean, sum or supervised loss. QuEPP's
  corrected path sum is not linear, but carries its own exact derivative. A
  subclass that overrides ``reduce`` loses them and is treated like any custom
  stage.
- **A custom ``reduce``** is called as written, group by group, and
  differentiated numerically by calling it at nearby values. It should be a smooth
  function of its group's values: where it is not, the derivative is unreliable
  and a warning says so. It runs many times, but a warning it raises itself shows
  once, on the run that gives the value, not on every call made to differentiate
  it. A shot-noise variance is not carried through it: results that pass
  through a custom ``reduce`` report ``nan``, with a warning naming the stage.

Results that are histograms, and runs that draw ``estimator_samples``, have no
derivative, and a stage cannot change that. A stage can refuse a derivative of
its own by overriding ``reject_derivative(env)`` to raise
:class:`~divi.pipeline.ContractViolation`, and a Hessian alone by overriding
``reject_curvature(env)``; the pipeline calls both before submitting anything.

Where the backend offers adjoint differentiation, the pipeline lets it
differentiate the circuits only if every stage leaves them as they are. A custom
stage does not by default: it is differentiated by the parameter-shift rule. If
yours only reads the results, or adds an axis that leaves the one measured
circuit as it is, set the class attribute ``preserves_adjoint = True``. Its
``reduce`` is then part of the chain the adjoint job is weighted by, and Divi
runs the circuits once before the adjoint job, so that the weights follow the
values.


Stage Validation
----------------

The pipeline validates stage ordering at construction time.  Built-in stages
declare their own constraints — for example, :class:`~divi.pipeline.stages.QEMStage`
with QuEPP requires a measurement-handling stage after it.  The pipeline also
validates that at least one stage handles measurement before custom ``validate``
hooks run, so a custom constraint requiring a ``MeasurementStage`` after it is
ruled out and unreachable.

Custom stages can participate in this by overriding the ``validate`` method.
This example also reuses ``ReplicaBundleStage`` from
`Writing a Custom BundleStage`_:

.. code-block:: python

   import pytest
   from divi.pipeline import BundleStage, CircuitPipeline, StageOutput
   from divi.pipeline.abc import ContractViolation, MetaCircuitBatch
   from divi.pipeline.stages import CircuitSpecStage, MeasurementStage

   class LeadingStage(BundleStage):
       """Pass-through stage that must run before any ReplicaBundleStage.

       This constraint is custom — the built-in pipeline check only validates
       structural rules (one SpecStage first, one measurement stage).
       """

       def __init__(self):
           super().__init__(name="leading")

       @property
       def axis_name(self):
           return "leading"

       def validate(self, before, after):
           # Ordering constraint: no ReplicaBundleStage may precede this stage.
           if any(type(s).__name__ == "ReplicaBundleStage" for s in before):
               raise ContractViolation(
                   "LeadingStage must come before any ReplicaBundleStage."
               )

       def expand(self, batch: MetaCircuitBatch, env) -> StageOutput:
           return StageOutput(batch=batch)

   # ReplicaBundleStage is defined in Writing a Custom BundleStage above.
   # Both pipelines below have a SpecStage first and one MeasurementStage,
   # satisfying the built-in structural check; the difference is only ordering.

   # Valid: LeadingStage before ReplicaBundleStage — no ContractViolation.
   pipeline_ok = CircuitPipeline(stages=[
       CircuitSpecStage(),
       LeadingStage(),
       ReplicaBundleStage(n=2),
       MeasurementStage(),
   ])

   # Wrong ordering: ReplicaBundleStage before LeadingStage — constraint fires.
   with pytest.raises(ContractViolation):
       CircuitPipeline(stages=[
           CircuitSpecStage(),
           ReplicaBundleStage(n=2),
           LeadingStage(),
           MeasurementStage(),
       ])

The ``before`` and ``after`` arguments are tuples of stage instances, so you can
inspect any property (``handles_measurement``, ``axis_name``, protocol
attributes, etc.) to decide whether the pipeline is valid.  Violations raise
:class:`~divi.pipeline.abc.ContractViolation` with an actionable error message.

Stages that don't override ``validate`` impose no constraints — the default is a
no-op.


What's Next
-----------

- :doc:`pipelines` — architecture, dry-run inspection, and adaptive shot
  allocation
- :doc:`../api_reference/pipeline` — pipeline and stage classes
- :doc:`../algorithms/improving_results_qem` — :class:`~divi.circuits.qem.QEMProtocol` and error mitigation
- :doc:`../api_reference/qprog/algorithms` — :class:`~divi.qprog.algorithms.CustomVQA` and custom circuits
- :doc:`program_ensembles` — parameter sweeps and orchestration
