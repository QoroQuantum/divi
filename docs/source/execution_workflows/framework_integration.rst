PennyLane & Qiskit Integration
==============================

Divi is framework-agnostic at its input boundary. You can author circuits in
either PennyLane or Qiskit and hand them to Divi, which compiles, batches, and
runs them through the same pipeline the built-in algorithms use. This guide
covers how external circuits enter Divi and how to wrap your own circuit as an
optimisable program — including QML-style data binding for quantum neural
networks.

.. note::
   For the logical circuit IR these inputs are converted into, see the
   :class:`~divi.circuits.MetaCircuit` discussion in :doc:`core_concepts`.

.. tip::
   **Two ways to do QML in Divi.** :class:`~divi.qprog.algorithms.QNN`
   (:doc:`../algorithms/quantum_neural_networks`) composes a feature map and
   ansatz. The ``CustomVQA`` data-binding path on this page takes your own
   circuit with data parameters marked by hand.

How External Circuits Enter Divi
--------------------------------

Every pipeline begins with a :class:`~divi.pipeline.SpecStage` that converts a
circuit spec into a :class:`~divi.circuits.MetaCircuit` batch. Two of these
stages bridge directly from the major quantum frameworks:

- :class:`~divi.pipeline.stages.PennyLaneSpecStage` — converts a PennyLane
  ``QuantumScript`` or ``QNode`` into a MetaCircuit.
- :class:`~divi.pipeline.stages.QiskitSpecStage` — converts a Qiskit
  ``QuantumCircuit`` into a MetaCircuit.

:class:`~divi.qprog.algorithms.CustomVQA`
selects the right one based on the object you pass it, then drives the resulting
circuit through binding, execution, and reduction — the same machinery used
throughout Divi. For manual construction, see :doc:`pipeline_authoring`.

Bring Your Own Circuit with CustomVQA
-------------------------------------

Built-in algorithms like :class:`~divi.qprog.algorithms.VQE`,
:class:`~divi.qprog.algorithms.QAOA`, and
:class:`~divi.qprog.algorithms.TimeEvolution` generate their circuits
automatically.

When you need a **custom ansatz or circuit**, use
:class:`~divi.qprog.algorithms.CustomVQA`. It lets you define your own circuit
template and Hamiltonian while Divi handles compilation, execution, and
optimisation:

.. dashboard-example: custom

.. code-block:: python

   import pennylane as qp
   from divi.qprog.algorithms import CustomVQA
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   qscript = qp.tape.QuantumScript(
       ops=[
           qp.RY(0.0, wires=0),
           qp.RX(0.0, wires=1),
           qp.CNOT(wires=[0, 1]),
       ],
       measurements=[qp.expval(qp.Z(0) @ qp.Z(1) + 0.5 * qp.X(0))],
   )

   program = CustomVQA(
       qscript=qscript,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       backend=MaestroSimulator(),
   )
   program.run(perform_final_computation=False)

In this example, the ``0.0`` values in ``ops`` are placeholders. ``CustomVQA``
optimises only the gate parameters; the Hamiltonian coefficient ``0.5`` stays
fixed.

``CustomVQA`` also accepts a PennyLane ``QNode`` and a Qiskit
``QuantumCircuit``; for the latter, add measurements with
``circuit.measure_all()`` or ``circuit.measure(i, i)``. See
:class:`~divi.qprog.algorithms.CustomVQA` for the arguments that shape the
parameters and observable.

Data Binding (Quantum Neural Networks)
--------------------------------------

For QML-style workflows, some parameters are *data* — bound from a classical
feature batch every iteration — and only the rest are trained. For a
multi-argument QNode (a feature map plus a trainable ansatz), declare the weight
shapes with ``arg_shapes`` and name the data argument with ``data``:

.. code-block:: python

   import numpy as np
   import pennylane as qp
   from divi.qprog.algorithms import CustomVQA
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   n_qubits = 3

   @qp.qnode(qp.device("default.qubit", wires=n_qubits))
   def circuit(inputs, weights):
       qp.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
       qp.StronglyEntanglingLayers(weights, wires=range(n_qubits))
       return qp.expval(qp.Z(0) @ qp.Z(1) @ qp.Z(2))

   feature_batch = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

   program = CustomVQA(
       qscript=circuit,
       arg_shapes={"weights": (1, n_qubits, 3)},
       data="inputs",
       feature_batch=feature_batch,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       backend=MaestroSimulator(),
       max_iterations=2,
   )
   program.run(perform_final_computation=False)

For a Qiskit circuit, pass ``data`` as parameter indices instead of an
argument name. The indices refer to ``list(qc.parameters)``, which Qiskit sorts
by parameter name, so look each index up rather than counting:

.. code-block:: python

   from qiskit.circuit import Parameter, QuantumCircuit

   x, w0, w1 = Parameter("x"), Parameter("w0"), Parameter("w1")
   qc = QuantumCircuit(2, 2)
   qc.ry(x, 0)
   qc.ry(w0, 1)
   qc.cx(0, 1)
   qc.rz(w1, 0)
   qc.measure([0, 1], [0, 1])

   program = CustomVQA(
       qscript=qc,
       data=[list(qc.parameters).index(x)],
       feature_batch=feature_batch[:, :1],
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       backend=MaestroSimulator(),
       max_iterations=2,
   )
   program.run(perform_final_computation=False)

.. note::
   **Structural arguments** — qubit or layer counts used only for control flow,
   like ``n_qubits`` above — are neither data nor weights. Close over them in
   the enclosing scope or give them a Python default.

For **supervised** training, pass ``labels`` alongside the feature batch. This
is the same supervised interface as :class:`~divi.qprog.algorithms.QNN` — see
:doc:`../algorithms/quantum_neural_networks`.

For the full tutorial, see `custom_vqa.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/advanced/custom_vqa.py>`_.

Next Steps
----------

- :doc:`../algorithms/quantum_neural_networks` — the curated ``QNN`` primitive for QML
- :doc:`core_concepts` — the :class:`~divi.circuits.MetaCircuit` IR these inputs
  compile to, and the variational run lifecycle
- :doc:`pipeline_authoring` — manual pipelines and custom stages
- :doc:`../api_reference/qprog/algorithms` — full
  :class:`~divi.qprog.algorithms.CustomVQA` API
