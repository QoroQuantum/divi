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

Data parameters and weights remain disjoint. In unsupervised mode, the pipeline
reduces per-sample expectations directly. With labels, ``loss_fn`` first turns
each prediction-label pair into a loss, then ``loss_reduction`` aggregates it.
The optimizer sees one scalar per weight candidate, never the data axis.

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

   # Two loose clusters: (n_samples, n_features). n_features must equal
   # feature_map.n_params(n_qubits).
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

   # QNNs return their answer as the trained weights, so the solution-sampling
   # "final computation" step that combinatorial VQAs use is unnecessary.
   program.run(perform_final_computation=False)

   print(f"Best loss: {program.best_loss:.4f}")
   best_weights = program.best_params

The optimizer view (:attr:`~divi.qprog.VariationalQuantumAlgorithm.best_params`)
contains only the **weights** —
``ansatz.n_params_per_layer(n_qubits) * n_layers`` of them. The feature columns
never appear in the parameter vector.

The training history is in ``losses_history`` and ``min_losses_per_iteration``;
see :ref:`reading results <reading-results>` in core concepts.

Progress is rendered for each run in a terminal or Jupyter; see
:ref:`logging in batch jobs <reporting-without-a-terminal>` otherwise.

Inference
---------

After ``run()``, score a fresh feature batch with
:meth:`~divi.qprog.mixins.DataBindingMixin.predict`. It binds each row's
features with the trained weights, estimates the cost observable per sample, and
returns a class label: one of the two training labels for the default
squared-error loss, otherwise the sign of the score. For continuous / regression
output — or to apply a custom threshold — pass ``return_scores=True`` to get the
raw ``⟨H⟩`` value per sample instead.  Either
way ``predict`` returns a ``numpy.ndarray`` of shape ``(n_samples,)``:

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

When called after training, ``params`` defaults to ``best_params``. Pass
``return_scores=True`` to :meth:`~divi.qprog.mixins.DataBindingMixin.predict` for the
continuous scores if you want to apply your own decision threshold. The same method is
available on :class:`~divi.qprog.algorithms.CustomVQA` when it has a data axis.

**Regression use.** ``return_scores=True`` returns the raw ⟨H⟩ value per sample —
a continuous output in the observable's readout range.  For the default all-qubit
parity observable (``Z ⊗ Z ⊗ … ⊗ Z``) that range is ``[-1, 1]``.  A
`Fitted Bias`_ shifts the readout.

**Low-dimensional inputs.** A custom
:class:`~divi.qprog.algorithms.FeatureMap` subclass can map fewer inputs to more
qubits; see `Feature Maps`_.

Feature Maps
------------

A feature map encodes a feature vector into a parametric circuit. Built-in maps:

- :class:`~divi.qprog.algorithms.AngleEmbedding` — one single-qubit rotation per
  feature, ``R(x_i)`` on qubit ``i``. Choose the axis with
  ``rotation="X" | "Y" | "Z"`` (default ``"Y"``).
- :class:`~divi.qprog.algorithms.ZZFeatureMap` — the ZZ entangling encoding of
  Havlíček et al. (Hadamards, ``RZ(2·x_i)`` per qubit, then
  ``RZZ(2·(π−x_i)(π−x_j))`` over an entangling layout). Select the pair pattern
  with ``entangling_layout="linear" | "circular" | "all-to-all"``. Requires at
  least two qubits.

Both built-in maps consume **one feature per qubit**, so ``feature_batch`` must
have ``n_qubits`` columns. More generally, its column count must equal
``feature_map.n_params(n_qubits)``; a mismatch raises ``ValueError`` at
construction. Feature maps are *not* layered — a single application encodes the
vector once, and the ansatz is applied after it. To write your own encoding,
subclass :class:`~divi.qprog.algorithms.FeatureMap` and implement ``n_params``
and ``build``. Data re-uploading (interleaving encoding with trainable layers)
needs your own circuit: use ``CustomVQA`` with data binding
(:doc:`../execution_workflows/framework_integration`).

The Observable and the Loss
---------------------------

``observable`` produces one prediction per sample, as a
:class:`~qiskit.quantum_info.SparsePauliOp` acting on ``n_qubits`` qubits. It
defaults to the all-qubit parity ``Z ⊗ Z ⊗ … ⊗ Z``, which gives a single
readout in ``[-1, 1]`` informed by every qubit. Pass your own to change the
readout, e.g. ``SparsePauliOp.from_list([("ZI", 1.0)])`` to read a single qubit.
Unsupervised mode minimises this expectation directly; supervised mode compares
it with each label through ``loss_fn``.

``loss_reduction`` aggregates per-sample expectations in unsupervised mode and
per-sample losses in supervised mode:

- ``"mean"`` (default) — average over the batch.
- ``"sum"`` — total over the batch.
- a callable ``np.ndarray (n_samples,) -> float`` — any custom aggregation.

Supervised Loss and Readout
---------------------------

The quick start passes ``labels`` with shape ``(n_samples,)``, aligned with
``feature_batch``'s rows. Each sample's prediction — the cost observable's
expectation value, in ``[-1, 1]`` for the default parity observable — is
compared to its label by ``loss_fn``, and those per-sample losses are then
aggregated by ``loss_reduction``. The default ``loss_fn="squared_error"`` with
the default ``"mean"`` reduction is mean-squared error:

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

``observable`` must be a single :class:`~qiskit.quantum_info.SparsePauliOp`;
a list raises ``TypeError``. A multi-term ``SparsePauliOp`` is evaluated
together and its weighted sum is the one scalar prediction per sample.

For multi-class problems, train one QNN per class on ``+1`` (this class) versus
``-1`` (all others) labels, score a batch with each via
``predict(X, return_scores=True)``, and take the class with the highest score.

:class:`~divi.qprog.algorithms.CustomVQA`'s data-binding path
(:doc:`../execution_workflows/framework_integration`) takes the same ``labels`` /
``loss_fn`` pair when you bring your own circuit.

Fitted Bias
-----------

Pass ``fit_bias=True`` to add a classical bias ``b`` to every prediction, so
each sample predicts ``⟨H⟩ + b``, where ``⟨H⟩`` is the observable's expectation
including any constant term. It lets the readout reach labels outside the
observable's range, e.g. ``2`` / ``3`` labels with a ``[-1, 1]`` observable:
the bias shifts the readout window, whose width stays that of the
observable's range.

``b`` is **not** an optimizer parameter. For squared error it has a closed
form: every cost evaluation uses ``mean(labels - ⟨H⟩)`` over the batch, the
optimal ``b`` for the current weights, and
``best_params`` still holds only the weights. ``fit_bias`` therefore requires
``labels`` for at least two samples, ``loss_fn="squared_error"``, and
``loss_reduction="mean"`` or ``"sum"``; any other combination raises
``ValueError``. With a single sample the bias would absorb the whole error and
the loss would always be zero.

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
``best_params``:

- ``run()`` fits it when it finishes, with one scoring pass over the training
  batch. Checkpoints store it; a program restored without it fits it on first
  read from the ``feature_batch`` and ``labels`` it holds then.
- ``predict`` adds the stored value to every row, whatever ``params`` you pass.
  Assigning new ``feature_batch`` or ``labels`` afterwards, e.g. to score a
  validation split, leaves it unchanged.
- Reading ``fitted_bias`` before training raises ``RuntimeError``.

Mini-Batches and Epochs
-----------------------

``feature_batch`` and ``labels`` are plain attributes. To train on successive
mini-batches, assign the next batch (same column count, ``labels`` aligned) and
call ``run()`` again with a larger ``max_iterations``: ``max_iterations`` is
cumulative across ``run()`` calls. The next run continues from the optimizer's
state when its ``has_resume_state`` is ``True``; otherwise it draws fresh
starting parameters, so pass ``initial_params=program.final_params``. Only
optimizers that support checkpointing, such as
:class:`~divi.qprog.optimizers.MonteCarloOptimizer`, carry resume state;
``ScipyOptimizer`` does not.
``best_loss`` and ``best_params`` hold the lowest loss over all
iterations whichever batch produced it, so losses from different batches
compete; take the weights from ``final_params`` instead.

Reloading a Trained QNN
-----------------------

Training with a ``checkpoint_config`` stores the weights, optimizer state, seed
and iteration budget. :meth:`~divi.qprog.VariationalQuantumAlgorithm.load_state`
rebuilds the program from them and takes the remaining constructor arguments
again. Inference needs neither ``feature_batch`` nor ``labels``: pass only
``n_qubits``, ``feature_map``, ``ansatz`` (and ``observable`` and ``n_layers`` if
you set them) and call ``predict``. ``fit_bias`` must still be passed to
``load_state`` and match the training run. With the default squared-error loss,
the classes of a two-label problem come from the label values stored in the
checkpoint; with any other loss, ``predict`` returns ±1 by the sign of the
score. A program built without a ``feature_batch`` cannot ``run()`` or
``dry_run()``.

To resume training, pass ``feature_batch`` again, with the training ``labels``
and loss arguments if the run was supervised. A checkpoint written mid-run does not store the fitted bias, so
reading ``fitted_bias`` from one needs ``feature_batch`` and ``labels`` too.
``optimizer``, ``seed`` and ``max_iterations`` come from the checkpoint; passing
them raises ``TypeError``. Training with a checkpoint directory needs a
:class:`~divi.qprog.optimizers.CheckpointableOptimizer` such as
:class:`~divi.qprog.optimizers.MonteCarloOptimizer`; ``ScipyOptimizer`` raises
``ValueError``. See :doc:`../execution_workflows/resuming_long_runs` for
checkpoints in general.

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
