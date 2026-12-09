# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Pipeline stage that binds a classical data batch into a QNN circuit.

The composed QNN circuit is parametric in two disjoint groups of Qiskit
``Parameter`` objects: data parameters (fed from a classical feature batch
at every cost evaluation) and weight parameters (updated by the optimizer).
:class:`DataBindingStage` owns the ``data_sample`` axis: during *expand*
it replaces each MetaCircuit's bodies with one variant per sample — data
parameters baked into the DAG as floats, weight parameters left in place —
and during *reduce* it averages the per-sample results back into one
scalar per remaining label.

Idiomatically equivalent to :class:`PauliTwirlStage`: a stage that fans
out along its own axis on the forward pass and contracts it on the
backward pass. Downstream stages
(:class:`~divi.pipeline.stages.MeasurementStage`,
:class:`~divi.pipeline.stages.ParameterBindingStage`) see a clean
weight-only parametric DAG.
"""

import hashlib
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from qiskit.circuit import Parameter
from qiskit.dagcircuit import DAGCircuit
from scipy.sparse import csr_matrix

from divi.circuits import MetaCircuit, QASMTemplate, render_template
from divi.circuits._conversions import (
    _assert_finite,
    _format_bound_param,
    _real_float_array,
    bind_parameters_in_dag,
)
from divi.circuits._qasm_template import _template_cached
from divi.pipeline._chain import (
    _Centre,
    _DenseOnly,
    _Groups,
    _Operation,
    _Pointwise,
    build_mean_affine,
)
from divi.pipeline._numerical_derivatives import (
    compute_elementwise_curvatures,
    compute_elementwise_slopes,
)
from divi.pipeline.abc import (
    BundleStage,
    GroupResults,
    MetaCircuitBatch,
    PipelineEnv,
    Stage,
    StageOutput,
    StageToken,
)
from divi.pipeline.stages._qasm_cache import _qasm_body_cached

DATA_AXIS = "data_sample"

#: Aggregation across the data-sample axis. ``"mean"``/``"sum"`` or a callable
#: ``(n_samples,) → float``.
LossReductionFn = Literal["mean", "sum"] | Callable[[npt.NDArray[np.float64]], float]


#: Per-sample supervised loss comparing a prediction to its label. The string
#: ``"squared_error"`` selects ``(prediction - label) ** 2``; with the default
#: ``"mean"`` reduction this yields mean-squared error.
SampleLossFn = Literal["squared_error"] | Callable[[float, float], float]


def _mean_reduction(arr: npt.NDArray[np.float64]) -> float:
    return float(np.mean(arr))


def _sum_reduction(arr: npt.NDArray[np.float64]) -> float:
    return float(np.sum(arr))


def _squared_error(prediction: float, label: float) -> float:
    return (prediction - label) ** 2


def compute_squared_error_slope(
    prediction: npt.NDArray[np.float64], label: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return 2 * (prediction - label)


def compute_squared_error_curvature(
    prediction: npt.NDArray[np.float64], label: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.full_like(prediction, 2.0)


def _evaluate_sample_loss(
    loss: Callable[[float, float], float],
    predictions: npt.NDArray[np.float64],
    labels: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """``loss`` of each prediction against its label."""
    return np.fromiter(
        (loss(float(pred), float(label)) for pred, label in zip(predictions, labels)),
        dtype=np.float64,
        count=len(predictions),
    )


def _fn_name(fn: Callable) -> str:
    """Display name for a resolved loss / reduction callable."""
    return getattr(fn, "__name__", type(fn).__name__).lstrip("_")


def resolve_sample_loss(
    loss: SampleLossFn,
) -> Callable[[float, float], float]:
    """Resolve a ``SampleLossFn`` literal/callable to a concrete callable.

    User-supplied callables are wrapped in ``float(...)`` so the per-sample loss
    is a plain Python float regardless of the numpy types it returns. A custom
    callable must return a finite value — a NaN/Inf result is not guarded and
    propagates into the reduction and on to the optimizer.
    """
    if loss == "squared_error":
        return _squared_error
    if callable(loss):

        def _user_loss(prediction: float, label: float) -> float:
            return float(loss(prediction, label))

        # Carry the wrapped callable's name so introspection names the user's loss
        # rather than this wrapper, which every custom loss would share.
        _user_loss.__name__ = getattr(loss, "__name__", "custom")
        return _user_loss
    raise ValueError(f"loss_fn must be 'squared_error' or a callable; got {loss!r}.")


def resolve_loss_reduction(
    reduction: LossReductionFn,
) -> Callable[[npt.NDArray[np.float64]], float]:
    """Resolve a ``LossReductionFn`` literal/callable to a concrete callable.

    User-supplied callables are wrapped in ``float(...)`` so naked numpy
    reductions (e.g. ``loss_reduction=np.mean``) — which return a 0-d
    ``ndarray`` — produce a plain Python float, matching the contract that
    downstream stages and ``losses_history`` expect.
    """
    if reduction == "mean":
        return _mean_reduction
    if reduction == "sum":
        return _sum_reduction
    if callable(reduction):

        def _user_reduction(arr: npt.NDArray[np.float64]) -> float:
            return float(reduction(arr))

        _user_reduction.__name__ = getattr(reduction, "__name__", "custom")
        return _user_reduction
    raise ValueError(
        f"loss_reduction must be 'mean', 'sum', or a callable; got {reduction!r}."
    )


class DataBindingStage(BundleStage):
    """Bind a classical feature batch into a parametric circuit.

    :meth:`expand` creates one variant per row of ``env.feature_batch``, binding
    ``data_params`` while leaving weight parameters symbolic. It uses QASM
    templates unless a downstream stage requires concrete DAG bodies.
    :meth:`reduce` collapses the resulting data-sample axis with
    ``loss_reduction``, optionally applying a supervised ``sample_loss`` first.

    Args:
        data_params: Parameters corresponding to feature-batch columns.
        loss_reduction: Aggregation across per-sample results.
        sample_loss: Optional supervised loss applied per prediction and label.
        fit_bias: Shift predictions by ``mean(labels - predictions)`` before
            ``sample_loss``.
    """

    preserves_adjoint = True

    @property
    def axis_name(self) -> str:
        return DATA_AXIS

    def __init__(
        self,
        data_params: tuple[Parameter, ...],
        loss_reduction: Callable[[npt.NDArray[np.float64]], float],
        sample_loss: Callable[[float, float], float] | None = None,
        fit_bias: bool = False,
    ) -> None:
        super().__init__(name=type(self).__name__)
        self.data_params = tuple(data_params)
        self._data_param_names = tuple(p.name for p in self.data_params)
        self.loss_reduction = loss_reduction
        self.sample_loss = sample_loss
        self.fit_bias = fit_bias

        # Defaults to template fast path; flipped by ``validate`` when a
        # DAG-walking stage (QEM/PauliTwirl) sits between us and PB.
        self._use_template_path: bool = True

    def _read_feature_batch(
        self, env: PipelineEnv, *, assert_finite: bool = True
    ) -> np.ndarray:
        """Read and validate the run's feature batch from the env.

        ``assert_finite`` is turned off by the dry/analytic path, which uses
        only the sample count and never renders the values into circuits.
        """
        if env.feature_batch is None:
            raise ValueError("DataBindingStage requires env.feature_batch to be set.")
        arr = _real_float_array(env.feature_batch, source="env.feature_batch")
        if arr.ndim != 2:
            raise ValueError(f"feature_batch must be 2D; got shape {arr.shape}.")
        if arr.shape[1] != len(self.data_params):
            raise ValueError(
                f"feature_batch has {arr.shape[1]} columns but "
                f"{len(self.data_params)} data parameters were declared."
            )
        if assert_finite:
            _assert_finite(arr, source="env.feature_batch")
        return arr

    def _weight_params(self, mc: MetaCircuit) -> tuple[Parameter, ...]:
        """Weights = the incoming MetaCircuit's parameters minus ``data_params``.

        Order is preserved, so the surviving weights match the column order the
        optimizer's ``param_sets`` use.
        """
        data_set = set(self.data_params)
        return tuple(p for p in mc.parameters if p not in data_set)

    def validate(self, before: Sequence[Stage], after: Sequence[Stage]) -> None:
        """Use the template path unless a downstream stage consumes DAG bodies."""
        super().validate(before, after)

        self._use_template_path = not any(
            isinstance(stage, BundleStage) and stage.consumes_dag_bodies
            for stage in after
        )

    def _bind_sample_dag(self, sample: np.ndarray, body_dag: DAGCircuit) -> DAGCircuit:
        """Rebuild ``body_dag`` with this sample's data values bound in place.

        Used by the eager path. Binds the data parameters directly in the DAG
        (weights stay symbolic) via :func:`~divi.circuits.bind_parameters_in_dag`
        — no round-trip through a ``QuantumCircuit``. The returned DAG escapes
        the stage only via the ``expand`` batch dict, so no per-sample DAG state
        lives on ``self``.
        """
        substitution = {
            param: float(value) for param, value in zip(self.data_params, sample)
        }
        return bind_parameters_in_dag(body_dag, substitution)

    def _render_sample_body(
        self, sample: np.ndarray, template: QASMTemplate, precision: int
    ) -> str:
        """Render one sample's partial QASM body (data substituted, weights
        left as placeholders). Used by the template path."""
        formatted = tuple(_format_bound_param(float(v), precision) for v in sample)
        return render_template(template, formatted)

    def cache_key_extras(self, env: PipelineEnv) -> tuple[Hashable, ...]:
        """Key the forward-pass cache on the feature batch's contents, so a batch
        assigned (or edited in place) between runs is re-expanded."""
        if env.feature_batch is None:
            return ()
        features = np.ascontiguousarray(env.feature_batch, dtype=np.float64)
        return (features.shape, hashlib.blake2b(features.tobytes()).hexdigest())

    def expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        feature_batch = self._read_feature_batch(env)
        if self._use_template_path:
            return self._expand_template(batch, feature_batch)
        return self._expand_eager(batch, feature_batch)

    def _expand_template(
        self, batch: MetaCircuitBatch, feature_batch: np.ndarray
    ) -> StageOutput[MetaCircuitBatch]:
        """Fast path: per-sample partial QASM bodies + shared parametric DAG.

        All variants share the incoming body DAG reference in
        ``circuit_bodies``; the per-sample data substitution lives in
        ``qasm_bodies`` keyed by ``body_tag``.
        :class:`~divi.pipeline.stages.ParameterBindingStage` consults that field
        before falling back to deriving a body from the DAG.
        """
        out: MetaCircuitBatch = {}
        for key, mc in batch.items():
            weight_params = self._weight_params(mc)
            fanned_bodies: list[tuple] = []
            partial_bodies: list[tuple] = []
            for body_tag, body_dag in mc.circuit_bodies:
                template = _template_cached(
                    _qasm_body_cached(body_dag, mc.precision),
                    self._data_param_names,
                )
                for sample_idx, sample in enumerate(feature_batch):
                    tag = (*body_tag, (DATA_AXIS, sample_idx))
                    fanned_bodies.append((tag, body_dag))
                    partial_bodies.append(
                        (tag, self._render_sample_body(sample, template, mc.precision))
                    )
            out[key] = replace(
                mc,
                circuit_bodies=tuple(fanned_bodies),
                parameters=weight_params,
                qasm_bodies=tuple(partial_bodies),
            )
        return StageOutput(batch=out)

    def _expand_eager(
        self, batch: MetaCircuitBatch, feature_batch: np.ndarray
    ) -> StageOutput[MetaCircuitBatch]:
        """Fallback path: one bound DAG per sample.

        Used when a DAG-walking stage (e.g. QEM, Pauli twirl) sits
        between this stage and ParameterBinding — those stages need
        per-sample concrete DAGs to fold or twirl.
        """
        out: MetaCircuitBatch = {}
        for key, mc in batch.items():
            weight_params = self._weight_params(mc)
            fanned = tuple(
                (
                    (*body_tag, (DATA_AXIS, sample_idx)),
                    self._bind_sample_dag(sample, body_dag),
                )
                for body_tag, body_dag in mc.circuit_bodies
                for sample_idx, sample in enumerate(feature_batch)
            )
            out[key] = replace(mc, circuit_bodies=fanned, parameters=weight_params)
        return StageOutput(batch=out)

    def dry_expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Dry path: share the incoming parametric DAG across all sample
        variants. Per-sample data substitution is skipped — dry-run only
        needs correct circuit counts and depth/width stats, both of which
        are invariant under data binding.
        """
        n_samples = self._read_feature_batch(env, assert_finite=False).shape[0]
        out: MetaCircuitBatch = {}
        for key, mc in batch.items():
            weight_params = self._weight_params(mc)
            fanned = tuple(
                ((*body_tag, (DATA_AXIS, sample_idx)), body_dag)
                for body_tag, body_dag in mc.circuit_bodies
                for sample_idx in range(n_samples)
            )
            out[key] = replace(mc, circuit_bodies=fanned, parameters=weight_params)
        return StageOutput(batch=out)

    def reduce(
        self,
        results: GroupResults,
        env: PipelineEnv,
        token: StageToken,
        *,
        key: Mapping[str, Any],
    ) -> Any:
        """The loss over the samples, in sample order (robust to a dropped one)."""
        return self._reduce_one(
            [results[idx] for idx in sorted(results)], labels=env.labels
        )

    def _build_operations(
        self, groups: _Groups, token: StageToken, env: PipelineEnv
    ) -> list[_Operation] | None:
        """The loss as operations: the unsupervised reduction as one map; a
        supervised mean or sum as centring (with ``fit_bias``), the sample loss
        pointwise, then the sum or mean."""
        if self.loss_reduction not in (_mean_reduction, _sum_reduction):
            raise _DenseOnly("a custom loss reduction is not known to be linear")
        reduction = build_mean_affine(
            groups, divide=self.loss_reduction is _mean_reduction, vector_only=True
        )
        if env.labels is None and not self.fit_bias:
            return [reduction]
        if env.labels is None or self.sample_loss is None:
            raise _DenseOnly("a supervised loss needs labels and a sample loss")
        labels = np.asarray(env.labels, dtype=np.float64).reshape(-1)
        sample_labels = groups.read_labels()
        if (
            (groups.layout.sizes[groups.rows] != 1).any()
            or (groups.sizes != len(labels)).any()
            or not self._is_one_label_per_sample(groups, sample_labels, len(labels))
        ):
            raise _DenseOnly("a group does not hold one prediction per label")
        n_numbers = int(groups.layout.offsets[-1])
        slots = groups.layout.offsets[groups.rows]
        label_of_slot = np.empty(n_numbers)
        label_of_slot[slots] = labels[sample_labels]
        operations: list[_Operation] = []
        if self.fit_bias:
            group_of_slot = np.empty(n_numbers, dtype=np.intp)
            group_of_slot[slots] = groups.group_ids
            operations.append(
                _Centre(
                    csr_matrix(
                        (np.ones(n_numbers), (group_of_slot, np.arange(n_numbers))),
                        shape=(len(groups.first), n_numbers),
                    ),
                    groups.sizes.astype(np.float64),
                    np.full(n_numbers, labels.mean()),
                    groups.layout,
                )
            )
        operations.append(
            self._build_pointwise_loss(groups, label_of_slot, self.sample_loss)
        )
        operations.append(reduction)
        return operations

    @staticmethod
    def _is_one_label_per_sample(
        groups: _Groups, sample_labels: npt.NDArray[np.intp], n_samples: int
    ) -> bool:
        """Whether every group holds each sample label ``0 .. n_samples - 1``
        once."""
        if ((sample_labels < 0) | (sample_labels >= n_samples)).any():
            return False
        keyed = groups.group_ids * n_samples + sample_labels
        return len(np.unique(keyed)) == len(keyed)

    @staticmethod
    def _build_pointwise_loss(
        groups: _Groups,
        label_of_slot: npt.NDArray[np.float64],
        loss: Callable[[float, float], float],
    ) -> _Pointwise:
        """``loss`` as an operation on each prediction beside its label."""
        args, param_labels = (label_of_slot,), groups.read_param_labels()
        if loss is _squared_error:
            return _Pointwise(
                _squared_error,
                compute_squared_error_slope,
                compute_squared_error_curvature,
                args,
                param_labels,
                groups.layout,
            )
        elementwise = np.vectorize(loss, otypes=[np.float64])
        return _Pointwise(
            partial(_evaluate_sample_loss, loss),
            lambda x, y: compute_elementwise_slopes(elementwise, x, (y,)),
            lambda x, y: compute_elementwise_curvatures(elementwise, x, (y,)),
            args,
            param_labels,
            groups.layout,
        )

    def _reduce_one(self, samples: Sequence[Any], labels: npt.ArrayLike | None) -> Any:
        """Apply ``loss_reduction`` to one group's per-sample values.

        :class:`~divi.pipeline.stages.MeasurementStage` returns a per-observable
        list of floats — usually length 1 for a QNN that targets a single
        cost observable. Reduce each observable's per-sample series
        independently so the multi-observable shape is preserved end-to-end.
        Scalar inputs (rare upstream path) are handled symmetrically.

        When ``labels`` is given, each per-sample prediction is first mapped
        through ``sample_loss`` against its label, so the reduction aggregates a
        supervised training loss.
        """
        # Per-observable values (a sequence of observables) have ndim >= 1;
        # scalars — Python float, numpy scalar, or 0-d array — have ndim 0
        # and take the scalar branch.
        first = samples[0]
        if np.ndim(first) > 0:
            values = np.asarray(samples, dtype=np.float64)
            n_obs = values.shape[1]
            # Defensive stage-level invariant: QNN/CustomVQA always target a
            # single cost observable, so this never fires through their public
            # APIs — it only guards direct DataBindingStage use with a
            # multi-observable measurement, where "the prediction" is ambiguous.
            if labels is not None and n_obs != 1:
                raise ValueError(
                    f"Supervised labels require a single cost observable so each "
                    f"sample has one prediction; got {n_obs} observables."
                )
            return [self.compute_loss(values[:, i], labels) for i in range(n_obs)]
        return self.compute_loss(np.asarray(samples, dtype=np.float64), labels)

    def compute_loss(
        self, predictions: npt.NDArray[np.float64], labels: npt.ArrayLike | None
    ) -> float:
        """The reduced loss of one observable's per-sample ``predictions``."""
        if labels is not None:
            labels = np.asarray(labels, dtype=np.float64).reshape(-1)
        return float(
            self.loss_reduction(self._compute_per_sample_loss(predictions, labels))
        )

    def _compute_per_sample_loss(
        self, predictions: npt.NDArray[np.float64], labels: np.ndarray | None
    ) -> npt.NDArray[np.float64]:
        """Map predictions to per-sample losses against ``labels``.

        Returns ``predictions`` unchanged in the unsupervised case
        (``labels is None``); otherwise applies ``sample_loss`` element-wise
        against the aligned labels (after the ``fit_bias`` shift).
        """
        if labels is None:
            if self.fit_bias:
                raise ValueError("fit_bias requires env.labels to be set.")
            return predictions
        if self.sample_loss is None:
            raise ValueError(
                "env.labels were provided but the stage has no sample_loss."
            )
        if predictions.shape[0] != labels.shape[0]:
            raise ValueError(
                f"got {predictions.shape[0]} per-sample predictions but "
                f"{labels.shape[0]} labels."
            )
        if self.fit_bias:
            predictions = predictions + float(np.mean(labels - predictions))
        sample_loss = self.sample_loss
        if sample_loss is _squared_error:
            return (predictions - np.asarray(labels, dtype=np.float64)) ** 2
        return np.asarray(
            [
                sample_loss(float(pred), float(label))
                for pred, label in zip(predictions, labels)
            ],
            dtype=np.float64,
        )

    def introspect(
        self, batch: MetaCircuitBatch, env: PipelineEnv, token: StageToken
    ) -> dict[str, Any]:
        n_samples = 0 if env.feature_batch is None else len(env.feature_batch)
        return {
            "n_samples": n_samples,
            "n_data_params": len(self.data_params),
            # Supervision governs the loss and decides which optimizers are legal
            # at all (a labelled batch rejects every metric estimator), yet it is
            # otherwise invisible: the two trees are identical without it.
            "supervised": self.sample_loss is not None,
            # Two arms of a loss ablation are otherwise indistinguishable: the loss
            # does not change the circuits, so without these rows a grouped report
            # presents them as one configuration.
            "loss_reduction": _fn_name(self.loss_reduction),
            **(
                {"loss_fn": _fn_name(self.sample_loss)}
                if self.sample_loss is not None
                else {}
            ),
            "fit_bias": self.fit_bias,
            "path": "template" if self._use_template_path else "eager",
        }
