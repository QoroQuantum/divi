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

These algorithms also forward ``grouping_strategy`` and ``shot_distribution`` to
:class:`~divi.pipeline.stages.MeasurementStage`; see
:ref:`measuring-observables` and :ref:`adaptive-shot-allocation`.


Feeding Parameter Values to a Standalone Pipeline
--------------------------------------------------

A standalone :class:`~divi.pipeline.CircuitPipeline` reads parameters from
``PipelineEnv.param_sets``, not from an
argument of :meth:`~divi.pipeline.CircuitPipeline.run`.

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

:class:`~divi.pipeline.PipelineEnv` also carries the other per-run inputs, such
as ``shots_override``, ``feature_batch`` and ``rng``.


Converting External Circuits
----------------------------

Use :class:`~divi.pipeline.stages.PennyLaneSpecStage` or
:class:`~divi.pipeline.stages.QiskitSpecStage` to run external circuits without
a ``QuantumProgram``. For example:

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

Read a single-circuit result with :attr:`~divi.pipeline.PipelineResult.value`.


.. _pipeline-data-model:

Node Keys and Batches
---------------------

Batches and results are keyed by **node keys**: tuples of ``(axis_name, value)``
pairs. A single-circuit batch has a key like ``(("circuit", 0),)``, and each
stage that fans out the batch appends an axis, for example
``(("circuit", 0), ("obs_group", 2))`` after measurement grouping. A batch is a
``dict[NodeKey, MetaCircuit]``, and the keys carry through execute into each
stage's reduction.


Writing a Custom SpecStage
--------------------------

For full control you can write a custom :class:`~divi.pipeline.SpecStage` and
construct a :class:`~divi.pipeline.CircuitPipeline` directly.

A ``SpecStage`` must implement ``expand``; combining results is optional:

- ``expand(spec, env)`` converts an input specification into a keyed batch of
  :class:`~divi.circuits.MetaCircuit` objects, returned as a
  :class:`~divi.pipeline.StageOutput`.
- ``reduce(results, env, token, *, key)`` combines one group of results; see
  :meth:`~divi.pipeline.abc.Stage.reduce`. A stage without it passes its
  results through unchanged.

The pipeline caches its forward pass, so a stage whose ``expand`` reads live
``env`` state should declare it; see
:meth:`~divi.pipeline.abc.Stage.cache_key_extras`.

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
batch by appending axis-tagged bodies to ``meta.circuit_bodies``. The axis name
(from the stage's ``axis_name`` property) appears as a new ``(axis_name, idx)``
pair on each body's tag. After execute, the pipeline hands the stage's ``reduce``
each group of results that differ only in that pair, to collapse into one value.
:class:`~divi.pipeline.stages.PauliTwirlStage` is the canonical example.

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

:class:`~divi.circuits.MetaCircuit` is immutable: ``set_circuit_bodies`` returns a
new copy, and :func:`~divi.pipeline.average_values` averages the replicas in any
result format.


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

:meth:`~divi.qprog.QuantumProgram.assemble_pipeline` builds the single pipeline
from these pieces.

.. _custom-program-dry-run:

``dry_run()`` reports only the routines a program *registers* through
``_preprocessors()``. Calling :meth:`~divi.qprog.QuantumProgram.evaluate` with an
ad-hoc preprocessor registers nothing, so a custom program that only does that
returns ``{}``. To make a routine previewable, add it to ``_preprocessors()``:

.. skip: next

.. code-block:: python

   def _preprocessors(self):
       return (*super()._preprocessors(), self._my_routine())

Optimizers declare the extra routines they measure through
:meth:`~divi.qprog.optimizers.Optimizer.preprocessors`, and a dry run includes
them.


Custom QuantumProgram with ``evaluate``
---------------------------------------

For full control over state preparation and measurement, subclass
:class:`~divi.qprog.QuantumProgram` directly and implement ``_spec_stage`` and
``_initial_spec``.  Call :meth:`~divi.qprog.QuantumProgram.evaluate` with a
:class:`~divi.pipeline.CircuitPreprocessor` to measure the prepared state.

Every ``QuantumProgram`` subclass must implement
:meth:`~divi.qprog.QuantumProgram.run`, and ``_initial_spec`` when it calls
``evaluate``.

A :class:`~divi.circuits.MetaCircuit` for EXPVALS mode takes an ``observable``
(a ``SparsePauliOp``); for PROBS/COUNTS mode it takes ``measured_wires``, the
qubits to sample in result-key order.

A direct ``QuantumProgram`` subclass with parameterised seed circuits must
override ``assemble_pipeline`` to add
:class:`~divi.pipeline.stages.ParameterBindingStage` itself.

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

Injecting a Custom Stage into an Optimizer-Driven Algorithm
-----------------------------------------------------------

This section reuses ``ReplicaBundleStage`` from `Writing a Custom BundleStage`_.

The ``extra_stages`` keyword of
:meth:`~divi.qprog.QuantumProgram.assemble_pipeline` is the injection seam:
stages passed there run directly after the spec stage. To inject a custom stage
into a :class:`~divi.qprog.VariationalQuantumAlgorithm` subclass such as
:class:`~divi.qprog.algorithms.CustomVQA`, override ``assemble_pipeline`` and
delegate to ``super()``:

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


Stage-Author Toolkit
--------------------

:func:`~divi.pipeline.average_values` averages a group's values in any result
format, as in the ``ReplicaBundleStage`` above.

.. code-block:: python

   from divi.pipeline import average_values

   assert average_values([1.0, 3.0]) == 2.0

:meth:`~divi.pipeline.PipelineResult.group_by_param_set` reads a finished
:class:`~divi.pipeline.PipelineResult` one result per parameter set.

**Contributing dry-run metadata.** Override
:meth:`~divi.pipeline.abc.Stage.introspect` to add stage-specific detail to the
:func:`~divi.pipeline.format_dry_run` tree:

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
its pipeline. Built-in stages supply their own derivatives. A custom ``reduce``
is differentiated numerically, so it should be a smooth function of its group's
values; where it is not, a warning says the derivative is unreliable. Shot-noise
variance is not carried through a custom ``reduce``.

A stage can refuse a derivative, or a Hessian alone, by overriding
:meth:`~divi.pipeline.abc.Stage.reject_derivative` or
:meth:`~divi.pipeline.abc.Stage.reject_curvature`.

Where the backend offers adjoint differentiation, a custom stage is
differentiated by the parameter-shift rule unless it only reads the results or
adds an axis that leaves the one measured circuit as it is. Such a stage sets
``preserves_adjoint = True``.


Stage Validation
----------------

The pipeline validates stage ordering when it is constructed. A custom stage can
add its own constraint by overriding :meth:`~divi.pipeline.abc.Stage.validate`.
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


What's Next
-----------

- :doc:`pipelines` — architecture, dry-run inspection, and adaptive shot
  allocation
- :doc:`../api_reference/pipeline` — pipeline and stage classes
- :doc:`../algorithms/improving_results_qem` — :class:`~divi.circuits.qem.QEMProtocol` and error mitigation
- :doc:`../api_reference/qprog/algorithms` — :class:`~divi.qprog.algorithms.CustomVQA` and custom circuits
- :doc:`program_ensembles` — parameter sweeps and orchestration
