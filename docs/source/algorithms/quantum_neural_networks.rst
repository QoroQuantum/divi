Quantum Neural Networks
=======================

:class:`~divi.qprog.algorithms.QNN` is Divi's primitive for
quantum machine learning. It trains the weights of a parameterised circuit over
a batch of classical feature vectors. By default it minimises the expectation
value of a chosen observable averaged across the batch (unsupervised); pass
``labels`` to train a **supervised** loss instead. The quick start uses this
supervised path; unsupervised reduction is described under
`The Observable and the Loss`_.

Unlike :doc:`../execution_workflows/framework_integration` (where you bring your own circuit via
:class:`~divi.qprog.algorithms.CustomVQA`), ``QNN`` **builds the circuit for
you** from two composable pieces:

- a :class:`~divi.qprog.algorithms.FeatureMap` — the *data* layer. It encodes
  each feature vector into circuit parameters that are bound from data, never
  optimised.
- an :class:`~divi.qprog.algorithms.Ansatz` — the *trainable* layer. Any Divi
  ansatz works; its parameters are the weights the optimizer updates.

Quick Start
-----------

Train a tiny 2-qubit classifier on four labelled samples:

.. code-block:: python

   import numpy as np
   from qiskit.circuit.library import CXGate, RYGate, RZGate

   from divi.qprog.algorithms import QNN, AngleEmbedding, GenericLayerAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   n_qubits = 2

   # Two loose clusters: (n_samples, n_features).
   X_train = np.array([[0.1, 0.2], [0.3, 0.5], [2.0, 2.1], [2.3, 2.4]])
   y_train = np.array([-1.0, -1.0, 1.0, 1.0])

   program = QNN(
       n_qubits=n_qubits,
       feature_map=AngleEmbedding(rotation="Y"),
       ansatz=GenericLayerAnsatz(
           gate_sequence=[RYGate, RZGate],
           entangler=CXGate,
           entangling_layout="linear",
       ),
       feature_batch=X_train,
       labels=y_train,
       loss_fn="squared_error",
       n_layers=2,
       loss_reduction="mean",
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(),
       seed=1997,
   )

   # The trained weights are the answer, so skip the solution-sampling step.
   program.run(perform_final_computation=False)

   print(f"Best loss: {program.best_loss:.4f}")
   best_weights = program.best_params

:attr:`~divi.qprog.VariationalQuantumAlgorithm.best_params` holds only the
**weights**; the feature columns never appear in it. See
:ref:`reading results <reading-results>` for the loss history.

Inference
---------

After ``run()``, score a fresh feature batch with
:meth:`~divi.qprog.mixins.DataBindingMixin.predict`. It returns a class label
per row, or the raw ``⟨H⟩`` scores with ``return_scores=True`` (for regression
or your own threshold):

.. invisible-code-block: python

   import numpy as np
   from qiskit.circuit.library import CXGate, RYGate, RZGate
   from divi.qprog.algorithms import QNN, AngleEmbedding, GenericLayerAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   program = QNN(
       n_qubits=2,
       feature_map=AngleEmbedding(rotation="Y"),
       ansatz=GenericLayerAnsatz(
           gate_sequence=[RYGate, RZGate], entangler=CXGate,
           entangling_layout="linear",
       ),
       feature_batch=np.array([[0.1, 0.2], [2.0, 2.1]]),
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       backend=MaestroSimulator(),
   )
   trained_weights = np.array([0.5, 1.0, 1.5, 2.0])

.. code-block:: python

   X_new = np.array([[0.15, 0.25], [2.1, 2.2]])

   labels = program.predict(X_new, params=trained_weights)   # {-1, +1} per row
   scores = program.predict(X_new, params=trained_weights, return_scores=True)  # raw ⟨H⟩ per row

The same method is available on :class:`~divi.qprog.algorithms.CustomVQA` when
it has a data axis.

Feature Maps
------------

A feature map encodes a feature vector into a parametric circuit. Built-in maps:

- :class:`~divi.qprog.algorithms.AngleEmbedding` — one single-qubit rotation per
  feature.
- :class:`~divi.qprog.algorithms.ZZFeatureMap` — the ZZ entangling encoding of
  Havlíček et al.; needs at least two qubits.

To write your own encoding, subclass
:class:`~divi.qprog.algorithms.FeatureMap`. Feature maps are not layered, so
data re-uploading (interleaving encoding with trainable layers) needs your own
circuit: use ``CustomVQA`` with data binding
(:doc:`../execution_workflows/framework_integration`).

The Observable and the Loss
---------------------------

``observable`` produces one prediction per sample. It defaults to the all-qubit
parity ``Z ⊗ Z ⊗ … ⊗ Z``, a single readout in ``[-1, 1]``; pass a
:class:`~qiskit.quantum_info.SparsePauliOp` such as
``SparsePauliOp.from_list([("ZI", 1.0)])`` to read a single qubit instead.
Unsupervised mode minimises this expectation directly; supervised mode compares
it with each label through ``loss_fn``, and ``loss_reduction`` aggregates the
per-sample values.

Supervised Loss and Readout
---------------------------

With ``labels``, each sample's prediction is compared to its label by
``loss_fn``. The default squared error with the default ``"mean"`` reduction is
mean-squared error:

.. code-block:: python

   import numpy as np
   from qiskit.circuit.library import CXGate, RYGate, RZGate

   from divi.qprog.algorithms import QNN, AngleEmbedding, GenericLayerAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   X_train = np.array([[0.1, 0.2], [0.3, 0.5], [2.0, 2.1], [2.3, 2.4]])
   y_train = np.array([-1.0, -1.0, 1.0, 1.0])  # one label per sample

   clf = QNN(
       n_qubits=2,
       feature_map=AngleEmbedding(rotation="Y"),
       ansatz=GenericLayerAnsatz(
           gate_sequence=[RYGate, RZGate],
           entangler=CXGate,
           entangling_layout="linear",
       ),
       feature_batch=X_train,
       labels=y_train,
       loss_fn="squared_error",  # default; or a callable (pred, label) -> float
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(),
       seed=1997,
   )
   clf.run(perform_final_computation=False)

For multi-class problems, train one QNN per class on ``+1`` (this class) versus
``-1`` (all others) labels, score a batch with each via
``predict(X, return_scores=True)``, and take the class with the highest score.

:class:`~divi.qprog.algorithms.CustomVQA`'s data-binding path
(:doc:`../execution_workflows/framework_integration`) takes the same ``labels`` /
``loss_fn`` pair when you bring your own circuit.

Fitted Bias
-----------

Pass ``fit_bias=True`` to add a classical bias ``b`` to every prediction. It
lets the readout reach labels outside the observable's range, e.g. ``2`` /
``3`` labels with a ``[-1, 1]`` observable: the bias shifts the readout window
but does not widen it. ``b`` is set in closed form rather than optimised, so
``best_params`` still holds only the weights. See the
:class:`~divi.qprog.algorithms.QNN` ``fit_bias`` argument for what it requires.

.. code-block:: python

   import numpy as np
   from qiskit.circuit.library import CXGate, RYGate, RZGate
   from qiskit.quantum_info import SparsePauliOp

   from divi.qprog.algorithms import QNN, AngleEmbedding, GenericLayerAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.backends import MaestroSimulator

   X_train = np.array([[0.1, 0.2], [0.3, 0.5], [2.0, 2.1], [2.3, 2.4]])
   y_train = np.array([2.0, 2.0, 3.0, 3.0])  # outside ⟨Z⟩'s range [-1, 1]

   biased = QNN(
       n_qubits=2,
       feature_map=AngleEmbedding(rotation="Y"),
       ansatz=GenericLayerAnsatz(
           gate_sequence=[RYGate, RZGate],
           entangler=CXGate,
           entangling_layout="linear",
       ),
       feature_batch=X_train,
       labels=y_train,
       observable=SparsePauliOp.from_list([("ZI", 1.0)]),
       fit_bias=True,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=5,
       backend=MaestroSimulator(),
       seed=1997,
   )
   biased.run(perform_final_computation=False)

   b = biased.fitted_bias                                # bias at best_params
   scores = biased.predict(X_train, return_scores=True)  # ⟨H⟩ + b per row
   classes = biased.predict(X_train)                     # 2 or 3 per row

:attr:`~divi.qprog.mixins.DataBindingMixin.fitted_bias` holds ``b`` at
``best_params``.

Mini-Batches and Epochs
-----------------------

``feature_batch`` and ``labels`` are plain attributes. To train on successive
mini-batches, assign the next batch and call ``run()`` again with a larger
``max_iterations`` (it is cumulative across runs). The next run continues from
the optimizer's state when it carries one, as
:class:`~divi.qprog.optimizers.MonteCarloOptimizer` does; otherwise pass
``initial_params=program.final_params``. ``best_params`` is the lowest loss over
all batches, so take the weights from ``final_params`` instead.

Reloading a Trained QNN
-----------------------

Training with a ``checkpoint_config`` lets
:meth:`~divi.qprog.VariationalQuantumAlgorithm.load_state` rebuild the program.
Inference needs neither ``feature_batch`` nor ``labels``: pass the circuit
arguments (and ``fit_bias`` if you used it) and call ``predict``. To resume
training, pass ``feature_batch`` and ``labels`` again. See
:doc:`../execution_workflows/resuming_long_runs` for checkpoints in general.

.. skip: next

.. code-block:: python

   from divi.qprog.checkpointing import CheckpointConfig
   from divi.qprog.optimizers import MonteCarloOptimizer

   # X_train, y_train, X_new and the imports as in the examples above.
   circuit = dict(
       n_qubits=2,
       feature_map=AngleEmbedding(rotation="Y"),
       ansatz=GenericLayerAnsatz(gate_sequence=[RYGate, RZGate], entangler=CXGate),
       n_layers=2,
   )
   clf = QNN(
       **circuit,
       feature_batch=X_train,
       labels=y_train,
       optimizer=MonteCarloOptimizer(),
       max_iterations=5,
       backend=MaestroSimulator(),
   )
   clf.run(
       perform_final_computation=False,
       checkpoint_config=CheckpointConfig(checkpoint_dir="qnn_checkpoints"),
   )

   reloaded = QNN.load_state("qnn_checkpoints", backend=MaestroSimulator(), **circuit)
   classes = reloaded.predict(X_new)

Next Steps
----------

- :doc:`../execution_workflows/framework_integration` — bring-your-own-circuit data binding with
  ``CustomVQA``
- :doc:`../execution_workflows/optimizers` — gradient sources and early stopping;
  :doc:`../api_reference/qprog/optimizers` — the optimizer classes
- :doc:`../api_reference/qprog/algorithms` — full ``QNN``, ``FeatureMap``, and
  ``Ansatz`` API
- `qnn_classifier.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/advanced/qnn_classifier.py>`_
  — the runnable end-to-end tutorial
