# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared data-binding wiring for VQA subclasses that fan a data axis out.

Both :class:`~divi.qprog.algorithms.QNN` and
:class:`~divi.qprog.algorithms.CustomVQA` (when given a feature batch) fan a
classical feature batch across a parameterised circuit. The shared behaviour —
inserting a :class:`~divi.pipeline.stages.DataBindingStage` into the cost
pipeline, resolving optional supervised labels, and sampled-class inference via
:meth:`DataBindingMixin.predict` — lives in :class:`DataBindingMixin`.

Each subclass still builds its own data/weight parameter split and composed
circuit; the mixin only orchestrates the data axis on top of that state. Every
attribute of that state carries a class-level default here, so the data-free
case (a plain ``CustomVQA``) reads as an ordinary attribute access rather than
a defaulted lookup.
"""

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from qiskit.converters import circuit_to_dag

from divi.circuits import MetaCircuit
from divi.pipeline import (
    CircuitPipeline,
    CircuitPreprocessor,
    ResultFormat,
    extract_param_set_idx,
)
from divi.pipeline.abc import Stage
from divi.pipeline.stages import (
    DataBindingStage,
    LossReductionFn,
    PreprocessStage,
    SampleLossFn,
    resolve_loss_reduction,
    resolve_sample_loss,
)
from divi.qprog._parameter_space import ParameterSpace
from divi.qprog._program_checkpoint import require_state_keys
from divi.reporting._events import discard_progress_event

if TYPE_CHECKING:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    from qiskit.dagcircuit import DAGCircuit

    from divi.qprog.variational_quantum_algorithm import VariationalQuantumAlgorithm

    # Type-check the mixin as if it were mixed into the VQA host, so ``super()``
    # calls and the inherited attributes/methods it relies on resolve. At
    # runtime the base is ``object`` — it is a genuine mixin.
    _MixinBase = VariationalQuantumAlgorithm
else:
    _MixinBase = object


class DataBindingMixin(_MixinBase):
    """Shared data-axis behaviour for VQA subclasses that fan a feature batch out.

    Mixed in *before* :class:`~divi.qprog.VariationalQuantumAlgorithm` so its
    :meth:`assemble_pipeline` cooperatively wraps the base one (mirroring how
    :class:`~divi.qprog.mixins.ObservableMeasuringMixin` sits ahead of
    ``QuantumProgram``). It owns the orchestration common to
    :class:`~divi.qprog.algorithms.QNN` and
    :class:`~divi.qprog.algorithms.CustomVQA`; each subclass still constructs the
    ``_data_symbols`` / ``_weight_symbols`` split and the ``_composed_circuit``
    itself and sets the attributes ``build_data_binding_stage`` reads.

    The mixin declares no ``__init__``: the data-binding state is populated
    during each subclass's own construction, so there is no init ordering to
    coordinate.
    """

    # Emitted by QNN/CustomVQA when a supervised loss_fn is set without labels.
    _LOSS_FN_IGNORED_MSG = (
        "loss_fn was provided but labels is None, so loss_fn is ignored. Pass "
        "labels (with a feature_batch) to train a supervised loss."
    )

    # Data-binding state each subclass populates; the defaults describe a host
    # with no data axis, which sets only the subset it needs.
    _data_symbols: tuple["Parameter", ...] = ()
    _weight_symbols: tuple["Parameter", ...] = ()
    _composed_circuit: "QuantumCircuit"
    _composed_dag: "DAGCircuit | None" = None
    feature_batch: npt.NDArray[np.float64] | None = None
    labels: npt.NDArray[np.float64] | None = None
    _sample_loss_fn: Callable[[float, float], float] | None = None
    _loss_reduction_fn: Callable[[np.ndarray], float]
    _fit_bias: bool = False

    @property
    def sample_loss(self) -> Callable[[float, float], float] | None:
        """Per-sample supervised loss ``(prediction, label) -> float``.

        ``None`` for the unsupervised objective, which is also the value for a
        host with no data axis at all. Resolved from the constructor's
        ``loss_fn`` when ``labels`` are supplied.
        """
        return self._sample_loss_fn

    def _build_parameter_space(self) -> ParameterSpace:
        """The derived frequencies of the weights, without the data symbols."""
        meta = self.cost_circuit
        data = set(self._data_symbols)
        return ParameterSpace(
            tuple(
                frequency
                for parameter, frequency in zip(
                    meta.parameters, meta.parameter_frequencies
                )
                if parameter not in data
            )
        )

    @property
    def fit_bias(self) -> bool:
        """Whether predictions carry a fitted bias (see :attr:`fitted_bias`)."""
        return self._fit_bias

    @property
    def fitted_bias(self) -> float:
        """The bias ``mean(labels - ⟨H⟩)`` over the training batch at
        ``best_params``.

        ``run()`` fits it when it finishes. A program restored from an
        iteration checkpoint, which does not store it, fits it on first read:
        one scoring pass over the ``feature_batch`` and ``labels`` it holds at
        that moment.

        Raises:
            RuntimeError: If the program was not constructed with
                ``fit_bias=True``, or has no trained weights yet.
        """
        if not self._fit_bias:
            raise RuntimeError("fitted_bias requires constructing with fit_bias=True.")
        if "fitted_bias" not in self._results:
            if not len(self._best_params):
                raise RuntimeError(
                    "The fitted bias needs trained weights; call run() first."
                )
            self._results["fitted_bias"] = self._fit_bias_at_best_params()
        return self._results["fitted_bias"]

    def _fit_bias_at_best_params(self) -> float:
        feature_batch, labels = self.feature_batch, self.labels
        if feature_batch is None or labels is None:
            raise RuntimeError("Fitting a bias requires a feature_batch and labels.")
        scores = self._scores(feature_batch, None)
        return float(np.mean(labels - scores))

    def _finalize(self, perform_final_computation: bool) -> None:
        super()._finalize(perform_final_computation)
        # Fits the bias even when the final computation is skipped.
        if self._fit_bias and len(self._best_params):
            self._results["fitted_bias"] = self._fit_bias_at_best_params()

    def _save_subclass_state(self) -> dict[str, Any]:
        state = {**super()._save_subclass_state(), "fit_bias": self._fit_bias}
        if "fitted_bias" in self._results:
            state["fitted_bias"] = self._results["fitted_bias"]
        return state

    def _load_subclass_state(self, state: Mapping[str, Any]) -> None:
        super()._load_subclass_state(state)
        require_state_keys(state, "fit_bias")
        if state["fit_bias"] != self._fit_bias:
            raise ValueError(
                f"The checkpoint was trained with fit_bias={state['fit_bias']}, but "
                f"this program was constructed with fit_bias={self._fit_bias}; "
                "pass the same fit_bias to load_state()."
            )
        if "fitted_bias" in state:
            self._results["fitted_bias"] = state["fitted_bias"]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The cooperative super() calls below only run if DataBindingMixin
        # precedes the host VQA base in the MRO. A base that defines
        # ``assemble_pipeline`` placed *ahead* of the mixin would shadow it
        # and silently skip data binding (training on a data-free circuit), so
        # reject that ordering loudly at class-definition time.
        mro = cls.__mro__
        mixin_idx = mro.index(DataBindingMixin)
        if any("assemble_pipeline" in vars(c) for c in mro[1:mixin_idx]):
            raise TypeError(
                f"{cls.__name__} must list DataBindingMixin before "
                f"{mro[1].__name__}, which otherwise shadows the mixin's "
                f"assemble_pipeline and silently disables data binding."
            )

    def _build_data_binding_stage(self) -> DataBindingStage:
        """Build the :class:`DataBindingStage` for this program's data axis.

        The per-run ``feature_batch`` and ``labels`` are *not* passed here — the
        mixin injects them into the :class:`~divi.pipeline.abc.PipelineEnv`, and
        the stage reads them at run time; the circuit, weight parameters, and
        rendering precision all come from the MetaCircuit batch.
        """
        return DataBindingStage(
            data_params=self._data_symbols,
            loss_reduction=self._loss_reduction_fn,
            sample_loss=self._sample_loss_fn,
            fit_bias=self._fit_bias,
        )

    def assemble_pipeline(
        self,
        spec_stage: Stage,
        terminal_stage: Stage,
        *,
        result_format: ResultFormat,
        extra_stages: Sequence[Stage] = (),
    ) -> CircuitPipeline:
        """Insert :class:`~divi.pipeline.stages.DataBindingStage` ahead of
        mitigation when a data axis is active, so the data axis fans out before
        any stage that walks ``circuit_bodies`` (QEM/twirling/measurement) sees
        the bodies. With no feature batch (a plain ``CustomVQA``), or for a
        routine whose parameter sets already carry each sample's data, this is
        a no-op delegating to the base assembler.
        """
        binds_sample_rows = any(
            isinstance(stage, PreprocessStage) and stage.preprocessor.binds_sample_rows
            for stage in extra_stages
        )
        if self.feature_batch is not None and not binds_sample_rows:
            extra_stages = (self._build_data_binding_stage(), *extra_stages)
        return super().assemble_pipeline(
            spec_stage,
            terminal_stage,
            result_format=result_format,
            extra_stages=extra_stages,
        )

    def _build_pipeline_env(self, **overrides):
        """Inject the per-run data axis (``feature_batch`` / ``labels``) into the
        env so :class:`~divi.pipeline.stages.DataBindingStage` can read them,
        alongside the ``param_sets`` the base VQA adds. No-op when there is no
        data binding (a plain ``CustomVQA``)."""
        if self.feature_batch is not None:
            overrides.setdefault("feature_batch", self.feature_batch)
            overrides.setdefault("labels", self.labels)
        return super()._build_pipeline_env(**overrides)

    def _resolve_supervision(
        self,
        labels: npt.ArrayLike | None,
        loss_fn: SampleLossFn,
        n_samples: int,
    ) -> tuple[np.ndarray | None, Callable[[float, float], float] | None]:
        """Validate optional supervised labels and resolve the per-sample loss.

        Returns ``(None, None)`` for the unsupervised case. Otherwise returns the
        ``(n_samples,)`` label array and the resolved per-sample loss callable,
        raising if the label count does not match the sample count.

        Does not warn about an ignored ``loss_fn``: each constructor emits that
        warning itself so its ``stacklevel`` points at the user's call.
        """
        if labels is None:
            return None, None
        arr = np.asarray(labels, dtype=np.float64).reshape(-1)
        if arr.shape[0] != n_samples:
            raise ValueError(
                f"labels has {arr.shape[0]} entries but feature_batch has "
                f"{n_samples} samples."
            )
        self._require_finite_labels(arr)
        return arr, resolve_sample_loss(loss_fn)

    @staticmethod
    def _require_finite_labels(labels: np.ndarray) -> None:
        n_bad = int(np.count_nonzero(~np.isfinite(labels)))
        if n_bad:
            raise ValueError(
                f"labels must be finite; {n_bad} of {labels.size} entries are NaN "
                "or infinite."
            )

    def _validate_state(self) -> None:
        """Re-validate the data axis before previewing or training on it.

        ``feature_batch`` and ``labels`` are public attributes, so a batch swapped
        in after construction (a train/validation split) can leave the program in a
        state its constructor would have rejected. Left unchecked, a preview is
        not merely incomplete but wrong: dropping the batch removes the data axis
        and under-reports by its whole size.
        """
        super()._validate_state()
        data_symbols = self._data_symbols
        batch = self.feature_batch
        if batch is None:
            if data_symbols:
                raise ValueError(
                    f"{type(self).__name__} binds {len(data_symbols)} data "
                    "parameter(s) but feature_batch is None. Assign a feature "
                    "batch; a data-bound circuit cannot run without one, and "
                    "previewing without it silently drops the data axis."
                )
            return
        # The coercion the constructor applies, so the same batch is rejected here.
        batch = self._validate_feature_batch(batch, len(data_symbols))
        labels = self.labels
        supervised = self._sample_loss_fn is not None
        if labels is None:
            if supervised:
                raise ValueError(
                    f"{type(self).__name__} was constructed with labels and has a "
                    "per-sample loss, but labels is now None. The run would train "
                    "the unsupervised objective while the report calls it "
                    "supervised. Rebuild the program for an unsupervised loss "
                    "rather than clearing labels."
                )
            return
        if not supervised:
            n_labels = np.asarray(labels).reshape(-1).shape[0]
            raise ValueError(
                f"{type(self).__name__} was constructed without labels, so it has "
                f"no per-sample loss to apply to the {n_labels} labels now "
                "assigned; the run would fail after submitting every circuit. Pass "
                "labels (and loss_fn, if not the default) to the constructor "
                "rather than assigning them later."
            )
        n_labels = np.asarray(labels).reshape(-1).shape[0]
        if n_labels != batch.shape[0]:
            raise ValueError(
                f"labels has {n_labels} entries but feature_batch has "
                f"{batch.shape[0]} samples; the run would fail after submitting "
                "every circuit."
            )
        if self._fit_bias and n_labels < 2:
            raise ValueError(
                f"fit_bias requires at least 2 samples, but {n_labels} is now assigned."
            )
        self._require_finite_labels(np.asarray(labels, dtype=np.float64).reshape(-1))

    @staticmethod
    def _validate_feature_batch(
        feature_batch: npt.ArrayLike, n_data_params: int
    ) -> np.ndarray:
        """Coerce ``feature_batch`` to a 2D ``(n_samples, n_data_params)`` array."""
        arr = np.asarray(feature_batch, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"feature_batch must be 2D (n_samples, n_data_params); "
                f"got shape {arr.shape}."
            )
        if arr.shape[1] != n_data_params:
            raise ValueError(
                f"feature_batch has {arr.shape[1]} columns but the circuit "
                f"binds {n_data_params} data parameters."
            )
        if arr.shape[0] == 0:
            raise ValueError("feature_batch must contain at least one sample.")
        return arr

    def _set_loss_reduction(self, loss_reduction: LossReductionFn) -> None:
        """Store the user-facing reduction and its resolved callable."""
        self.loss_reduction = loss_reduction
        self._loss_reduction_fn = resolve_loss_reduction(loss_reduction)

    def _cost_meta_circuit(self, parameters: Iterable["Parameter"]) -> MetaCircuit:
        """Cost MetaCircuit for the composed circuit in the given parameter order.

        The (composed circuit, observable, precision) construction lives here;
        the parameter *order* stays subclass-owned (QNN: data+weights; CustomVQA:
        the original circuit order). The composed DAG is converted once.
        """
        dag = self._composed_dag
        if dag is None:
            dag = circuit_to_dag(self._composed_circuit)
            self._composed_dag = dag
        return MetaCircuit(
            circuit_bodies=(((), dag),),
            parameters=tuple(parameters),
            observable=self.cost_hamiltonian,
            precision=self._precision,
        )

    def predict(
        self,
        features: npt.ArrayLike,
        params: npt.NDArray[np.float64] | None = None,
        *,
        return_scores: bool = False,
    ) -> np.ndarray:
        """Predict for a feature batch with trained weights.

        Each row of ``features`` is bound into the composed circuit alongside the
        weights and the cost observable's expectation is estimated from shots —
        the same score the loss optimises. By default the sign of that score is the
        class label: ``+1`` for a non-negative score, ``-1`` otherwise. Pass
        ``return_scores=True`` to get the continuous scores instead (e.g. for a
        custom decision threshold or a regression-style output). The sign rule
        suits ``-1``/``+1`` labels only; for ``0``/``1`` labels the scores are
        mostly non-negative, so the sign is almost always ``+1``. Pass
        ``return_scores=True`` and threshold at ``0.5`` instead.

        This works for any observable (the expectation is measured directly,
        with no computational-basis decoding), and shares the measurement
        machinery the rest of the program uses.

        Args:
            features: Shape ``(n_samples, n_data_params)`` (or a single
                ``(n_data_params,)`` row) feature batch.
            params: Trained weights of shape ``(n_layers * n_params_per_layer,)``.
                Defaults to ``self.best_params``.
            return_scores: When ``True``, return the continuous per-sample score
                ``⟨H⟩`` (plus :attr:`fitted_bias` when
                :attr:`fit_bias` is set) instead of the sign-thresholded label.
                The bias is always the one fitted at ``best_params``, even
                when ``params`` is given.

        Returns:
            numpy.ndarray: Shape ``(n_samples,)`` — class labels in
                ``{-1.0, +1.0}`` by default, or continuous scores when
                ``return_scores`` is ``True``. A row whose score is NaN has no
                class: its label is NaN, and a ``UserWarning`` reports how many
                rows are affected.

        Raises:
            RuntimeError: If the program has no data axis, or if it has not
                been trained yet and either ``params`` is ``None`` or
                :attr:`fit_bias` is set.
            ValueError: On a feature-column or weight-length mismatch.
        """
        bias = self.fitted_bias if self._fit_bias else 0.0
        scores = self._scores(features, params) + bias
        if return_scores:
            return scores
        undefined = np.isnan(scores)
        if undefined.any():
            warnings.warn(
                f"{int(undefined.sum())} of {scores.size} scores are NaN, so those "
                "rows have no class and their labels are NaN. Pass "
                "return_scores=True to inspect the scores.",
                UserWarning,
                stacklevel=2,
            )
        return np.where(undefined, np.nan, np.where(scores >= 0.0, 1.0, -1.0))

    def _scores(
        self, features: npt.ArrayLike, params: npt.NDArray[np.float64] | None
    ) -> np.ndarray:
        """Per-row ``⟨H⟩``, without any fitted bias."""
        if not self._data_symbols:
            raise RuntimeError(
                "predict() requires a data axis, but this program was created "
                "without a feature_batch."
            )
        feature_arr = np.atleast_2d(np.asarray(features, dtype=np.float64))
        n_data = len(self._data_symbols)
        if feature_arr.shape[1] != n_data:
            raise ValueError(
                f"features has {feature_arr.shape[1]} columns but the circuit "
                f"binds {n_data} data parameters."
            )

        if params is None:
            # Read the private attribute directly: the public ``best_params``
            # property warns when untrained, but here an empty value is an
            # expected branch we turn into a clear error.
            if len(self._best_params) == 0:
                raise RuntimeError(
                    "predict() needs trained weights but none are available. "
                    "Pass params=... or call run() first."
                )
            weights = np.asarray(self._best_params, dtype=np.float64).reshape(-1)
        else:
            weights = np.asarray(params, dtype=np.float64).reshape(-1)
        n_weights = len(self._weight_symbols)
        if weights.shape[0] != n_weights:
            raise ValueError(
                f"params has {weights.shape[0]} weights but the circuit has "
                f"{n_weights} weight parameters."
            )

        # Each sample binds as one (data + weights) param-set row, data first —
        # no DataBindingStage, no reduction.
        joined = np.hstack([feature_arr, np.tile(weights, (feature_arr.shape[0], 1))])
        return self._measure_observable_for(joined)

    def _measure_observable_for(
        self, param_sets: npt.NDArray[np.float64]
    ) -> np.ndarray:
        """Run the cost pipeline for the given rows and return per-row ``⟨H⟩``.

        The prediction routine's pipeline is the training one (QEM, twirling,
        measurement, binding, and any stages a subclass adds in
        :meth:`assemble_pipeline`) without the data-binding fan-out, so the
        measurement model matches training exactly: each joined
        ``(data, weights)`` row is bound directly, and that row's result is the
        sample's prediction. Adds to the execution totals, without progress
        output or any change to optimizer or solution state.
        """
        result = self._execute(
            self._build_preprocessor_pipeline(self._build_prediction_preprocessor()),
            self._initial_spec(),
            param_sets=np.atleast_2d(param_sets),
            progress_emitter=discard_progress_event,
        )
        indexed = {
            extract_param_set_idx(key): float(value[0]) for key, value in result.items()
        }
        return np.asarray([indexed[i] for i in range(len(indexed))], dtype=np.float64)

    def _build_prediction_preprocessor(self) -> CircuitPreprocessor:
        """The routine measuring each ``(data, weights)`` row's prediction."""
        parameters = self._data_symbols + self._weight_symbols
        return CircuitPreprocessor(
            "predict",
            preprocess=lambda meta: replace(meta, parameters=parameters),
            cache_key="predict",
            binds_sample_rows=True,
        )

    def _build_expectation_rows(
        self, param_sets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """One ``(data, weights)`` row per sample of each parameter set, set by
        set, when a feature batch is bound."""
        feature_batch = self.feature_batch
        if feature_batch is None:
            return super()._build_expectation_rows(param_sets)
        features = self._validate_feature_batch(feature_batch, len(self._data_symbols))
        return np.hstack(
            [
                np.tile(features, (len(param_sets), 1)),
                np.repeat(param_sets, len(features), axis=0),
            ]
        )

    def _build_expectation_preprocessor(self) -> CircuitPreprocessor:
        """The prediction routine when a feature batch is bound."""
        if self.feature_batch is None:
            return super()._build_expectation_preprocessor()
        return self._build_prediction_preprocessor()

    def _build_loss_of_predictions(
        self,
    ) -> Callable[[npt.NDArray[np.float64]], float]:
        """The data-binding loss as a function of each sample's prediction."""
        stage, labels = self._build_data_binding_stage(), self.labels
        return lambda predictions: stage.compute_loss(predictions, labels)

    def _compute_sample_weight(self, n_samples: int) -> float | None:
        """Each sample's weight in a mean or sum reduction, or ``None`` for a
        custom reduction."""
        if self.loss_reduction == "mean":
            return 1.0 / n_samples
        if self.loss_reduction == "sum":
            return 1.0
        return None

    def _compute_loss_slopes(
        self,
        param_sets: npt.NDArray[np.float64],
        expectations: Callable[[], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """The loss's slope in each sample's prediction, one row per parameter
        set, when a feature batch is bound.

        A mean or sum reduction weighs each sample's own slope; a custom
        reduction is differentiated numerically as a whole.
        """
        feature_batch, labels = self.feature_batch, self.labels
        sample_loss = self._sample_loss_fn
        if feature_batch is None:
            return super()._compute_loss_slopes(param_sets, expectations)
        predictions = expectations()
        weight = self._compute_sample_weight(len(feature_batch))
        if weight is None:
            return self._compute_numeric_loss_slopes(
                self._build_loss_of_predictions(), predictions
            )
        if labels is None or sample_loss is None:
            return np.full_like(predictions, weight)
        if sample_loss is resolve_sample_loss("squared_error"):
            residuals = predictions - labels
            if self._fit_bias:
                residuals = residuals - residuals.mean(axis=1, keepdims=True)
            return 2 * weight * residuals
        return weight * self._compute_elementwise_slopes(
            np.vectorize(sample_loss), predictions, (labels,)
        )

    def _compute_loss_curvature(
        self,
        center: npt.NDArray[np.float64],
        expectations: Callable[[], npt.NDArray[np.float64]],
        jacobian: Callable[[], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """The loss's curvature in the predictions, carried through their
        Jacobian, when a supervised loss or custom reduction is bound.

        A mean or sum reduction curves only along each sample; a custom
        reduction is differentiated numerically as a whole.
        """
        feature_batch, labels = self.feature_batch, self.labels
        sample_loss = self._sample_loss_fn
        if feature_batch is None:
            return super()._compute_loss_curvature(center, expectations, jacobian)
        weight = self._compute_sample_weight(len(feature_batch))
        if weight is None:
            return self._compute_numeric_loss_curvature(
                self._build_loss_of_predictions(), expectations(), jacobian()
            )
        if labels is None or sample_loss is None:
            return super()._compute_loss_curvature(center, expectations, jacobian)
        directions = jacobian()
        if sample_loss is resolve_sample_loss("squared_error"):
            if self._fit_bias:
                directions = directions - directions.mean(axis=1, keepdims=True)
            return 2 * weight * directions @ directions.T
        curvatures = self._compute_elementwise_curvatures(
            np.vectorize(sample_loss), expectations(), (labels,)
        )
        return (directions * (weight * curvatures)) @ directions.T
