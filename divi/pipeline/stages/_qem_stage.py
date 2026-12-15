# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from divi._warnings import find_outside_divi_stacklevel
from divi.circuits import MetaCircuit
from divi.circuits.qem import (
    OBSERVABLE_OVERRIDE,
    QEMContext,
    QEMProtocol,
)
from divi.circuits.quepp import QuEPP
from divi.circuits.zne import ZNE
from divi.pipeline._chain import (
    _Affine,
    _Dense,
    _DenseOnly,
    _FallbackAffine,
    _Groups,
    _Operation,
    build_member_sum_affine,
)
from divi.pipeline._compilation import _list_item_labels
from divi.pipeline._layout import (
    Shape,
    Template,
    build_vector_template,
    count_numbers,
    cumulate,
    gather_slots,
    is_vector,
)
from divi.pipeline.abc import (
    PARAM_SET_AXIS,
    BundleStage,
    ContractViolation,
    DiviPerformanceWarning,
    GroupResults,
    MetaCircuitBatch,
    PipelineEnv,
    Stage,
    StageOutput,
    StageToken,
)
from divi.pipeline.stages._pauli_twirl_stage import PauliTwirlStage

QEM_AXIS = "qem"

#: The context key under which the stage records the circuit's parameters, in
#: the column order of the parameter sets.
_PARAMETER_ORDER = "parameter_order"


def _find_extrapolation_channels(
    template: Shape,
) -> tuple[npt.NDArray[np.intp], Template] | None:
    """Where an extrapolation reads each number it returns within a member of shape
    ``template``, and the shape it returns; ``None`` when it does not extrapolate
    that shape number by number."""
    if template is None or is_vector(template):
        size = count_numbers(template)
        return np.arange(size), build_vector_template(size)
    if template.kind != "dict" or not template.keys:
        return None
    keys, children = template.keys, template.children
    if not all(map(is_vector, children)):
        return None
    order = sorted(range(len(keys)), key=keys.__getitem__)
    sizes = [count_numbers(child) for child in children]
    starts = cumulate(sizes)[:-1]
    positions = np.concatenate([starts[i] + np.arange(sizes[i]) for i in order])
    returned = Template(
        "dict",
        tuple(keys[i] for i in order),
        tuple(build_vector_template(sizes[i]) for i in order),
    )
    return positions, returned


def _build_extrapolation_affine(
    groups: _Groups,
    labels: npt.NDArray[np.intp],
    weights: Sequence[npt.NDArray[np.float64]],
) -> _Affine:
    """Each group's members, taken in label order, combined number by number with
    the group's ``weights``: a dict of per-observable numbers combines each.

    Raises:
        _DenseOnly: If a group's weights do not match its members, or its members
            differ in shape or are not numbers.
    """
    if any(len(w) != size for w, size in zip(weights, groups.sizes)):
        raise _DenseOnly("a group does not hold one result per weight")
    layout = groups.layout
    channels = {}
    for template_id in set(
        layout.template_ids[groups.rows[groups.starts[:-1]]].tolist()
    ):
        found = _find_extrapolation_channels(layout.templates[template_id])
        if found is None:
            raise _DenseOnly("a group's values are not extrapolated number by number")
        channels[template_id] = found
    member_weights = np.empty(len(groups.rows))
    member_weights[groups.sort_members(labels)] = np.concatenate(weights)
    return build_member_sum_affine(groups, member_weights, channels)


def _read_parameter_values(
    context: QEMContext, env: PipelineEnv, param_set: int
) -> dict[Parameter, float]:
    """The circuit's parameters of ``context`` mapped to row ``param_set`` of
    ``env.param_sets``."""
    values = np.asarray(env.param_sets[param_set], dtype=float)
    return dict(zip(context[_PARAMETER_ORDER], values.tolist()))


@dataclass(frozen=True, eq=False)
class _ExactReduction(_Dense):
    """The protocol's own ``reduce`` per group, pulled back through its Jacobian
    in the results, and differentiated in the parameters through its context."""

    def pull_back(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The cotangent of the input ``x`` for the output's ``cotangent``, one
        column each when it holds several."""
        stage = cast(QEMStage, self.stage)
        pulled = np.zeros((len(x), *cotangent.shape[1:]))
        for group, seed, rows, results, context in self._probe_ordered_groups(
            x, cotangent, env
        ):
            bound = stage._bind_context(context, env, self.groups.read_param_set(group))
            jacobian = np.asarray(stage.protocol.compute_jacobian(results, bound))
            pulled[gather_slots(self.groups.layout, np.asarray(rows))] = np.tensordot(
                jacobian.reshape(len(jacobian), -1), seed, axes=(0, 0)
            )
        return pulled

    def compute_parameter_gradient(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """``cotangent`` times the output's derivative in the parameters through
        the protocol's context, at fixed results ``x``, by parameter set."""
        stage = cast(QEMStage, self.stage)
        gradients: dict[int, npt.NDArray[np.float64]] = {}
        for group, seed, _, results, context in self._probe_ordered_groups(
            x, cotangent, env
        ):
            param_set = self.groups.read_param_set(group)
            if param_set is None:
                raise ContractViolation(
                    "Pipeline derivatives need each result to carry its parameter "
                    "set; add a ParameterBindingStage."
                )
            jacobian = stage.protocol.compute_parameter_jacobian(
                results, context, _read_parameter_values(context, env, param_set)
            )
            if jacobian is not None:
                gradients[param_set] = gradients.get(param_set, 0.0) + seed @ jacobian
        return gradients

    def _probe_ordered_groups(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> Iterator[tuple[int, npt.NDArray[np.float64], list, list, QEMContext]]:
        """Each group ``cotangent`` seeds: its seed, its rows and results in axis
        order, as :meth:`QEMStage.reduce` takes them, and its unbound context."""
        contexts = self.groups.select_entries(self.stage, self.token)
        for group, seed, rows, children, _ in self._probe_seeded_groups(
            x, cotangent, env
        ):
            ordered = sorted(zip(children, rows))
            yield (
                group,
                seed,
                [row for _, row in ordered],
                [children[label] for label, _ in ordered],
                contexts[group],
            )


class QEMStage(BundleStage):
    """BundleStage that applies a QEM protocol to each circuit body.

    Threads ``QEMContext`` objects through the ``StageToken`` so that
    ``reduce`` can pass them back to the protocol together with the
    quantum results.

    Args:
        protocol: The mitigation protocol to apply.
    """

    tokens_by_item = True

    @property
    def axis_name(self) -> str:
        return f"{QEM_AXIS}_{self.protocol.name}"

    def __init__(self, protocol: QEMProtocol) -> None:
        self.protocol = protocol
        super().__init__(name=type(self).__name__)

    def validate(self, before: Sequence[Stage], after: Sequence[Stage]) -> None:
        # QuEPP's reduce uses classical simulation tied to the full
        # Hamiltonian, so observable groups must be recombined first.
        if isinstance(self.protocol, QuEPP):
            if not any(
                isinstance(s, BundleStage) and s.handles_measurement for s in after
            ):
                raise ContractViolation(
                    "QEMStage with QuEPP requires a measurement-handling "
                    "stage after it so that observable groups are "
                    "recombined before QEM reduction."
                )

        if self.protocol.n_twirls > 0:
            if not any(isinstance(s, PauliTwirlStage) for s in after):
                raise ContractViolation(
                    f"QEMStage with n_twirls={self.protocol.n_twirls} "
                    "requires a PauliTwirlStage after it in the pipeline."
                )

        if isinstance(self.protocol, QuEPP) and self.protocol.requires_bound_params:
            warnings.warn(
                "QuEPP with sampling='exhaustive' enumerates all Pauli "
                "paths and scales poorly with truncation_order and circuit "
                "depth. Consider the default sampling='auto' unless you "
                "specifically need deterministic enumeration. "
                "To suppress this warning, pass "
                "suppress_performance_warnings=True to CircuitPipeline, or "
                "filter DiviPerformanceWarning via warnings.filterwarnings "
                "(import it from divi.pipeline).",
                DiviPerformanceWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )

    def _expand_bodies(
        self, meta: MetaCircuit, protocol_fn
    ) -> tuple[tuple[tuple, ...], list[QEMContext]]:
        """Apply ``protocol_fn`` to each body DAG and return tagged results + contexts.

        ``protocol_fn`` is ``self.protocol.expand`` for a real run and
        ``self.protocol.dry_expand`` for a dry run; the outer iteration,
        axis tagging, and context bookkeeping stay identical either way.
        """
        observable = meta.observable
        ctxs: list[QEMContext] = []
        bodies: list[tuple] = []

        for tag, dag in meta.circuit_bodies:
            expanded_dags, ctx = protocol_fn(dag, observable)
            ctxs.append(ctx)
            for i, expanded in enumerate(expanded_dags):
                bodies.append(((*tag, (self.axis_name, i)), expanded))

        return tuple(bodies), ctxs

    def _resolve_observable_override(
        self, ctxs: Sequence[QEMContext]
    ) -> tuple[SparsePauliOp, ...] | None:
        """The observable every context in one MetaCircuit agrees to measure.

        All bodies of a MetaCircuit carry the same observable, so their
        overrides must match; a mismatch would emit one shared measurement
        fan-out that only some bodies' contexts can interpret.
        """
        overrides = [
            ctx[OBSERVABLE_OVERRIDE] for ctx in ctxs if OBSERVABLE_OVERRIDE in ctx
        ]
        if not overrides:
            return None
        if len(overrides) != len(ctxs):
            raise ContractViolation(
                f"{self.protocol.name}: {len(overrides)} of {len(ctxs)} circuit "
                f"bodies declared an observable override. Either every body "
                f"overrides or none do."
            )
        first = overrides[0]
        if any(other != first for other in overrides[1:]):
            raise ContractViolation(
                "QEM protocol declared conflicting observable overrides for "
                "bodies of the same circuit; they share one measurement stage, "
                "so the override must be identical."
            )
        return first

    def _expand_with(
        self, batch: MetaCircuitBatch, protocol_fn
    ) -> StageOutput[MetaCircuitBatch]:
        """Shared outer pass: applies ``protocol_fn`` per parent key.

        The token maps each input body's item label to its context.
        """
        out: MetaCircuitBatch = {}
        contexts: dict[tuple, QEMContext] = {}

        for parent_key, meta in batch.items():
            bodies, ctxs = self._expand_bodies(meta, protocol_fn)
            for label, ctx in zip(
                _list_item_labels(parent_key, meta), ctxs, strict=True
            ):
                ctx[_PARAMETER_ORDER] = meta.parameters
                contexts[label] = ctx
            new_meta = meta.set_circuit_bodies(bodies)
            override = self._resolve_observable_override(ctxs)
            if override is not None:
                new_meta = new_meta.set_observable(override)
            out[parent_key] = new_meta

        return StageOutput(batch=out, token=contexts)

    def expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        return self._expand_with(batch, partial(self.protocol.expand, rng=env.rng))

    def dry_expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Analytic path: delegates each body to ``protocol.dry_expand``.

        The default :meth:`~divi.circuits.qem.QEMProtocol.dry_expand` falls
        back to ``expand`` so simple / cheap protocols (e.g.
        :class:`~divi.circuits.zne.ZNE`) stay correct unchanged. Expensive protocols such as
        :class:`~divi.circuits.quepp.QuEPP` override ``dry_expand`` to skip
        Clifford simulation + per-path DAG cloning while preserving the
        emitted DAG count.
        """
        return self._expand_with(batch, partial(self.protocol.dry_expand, rng=env.rng))

    def _detect_per_obs(self, sample: Any) -> bool:
        """Check whether results are per-observable dicts or scalars."""
        if not isinstance(sample, dict):
            return False
        if isinstance(next(iter(sample)), str):
            raise TypeError(
                f"QEMStage expects scalar expectation values, "
                f"but received probability dicts. "
                f"{type(self.protocol).__name__} is not supported "
                f"for probability-based measurements."
            )
        return True

    def introspect(
        self, batch: MetaCircuitBatch, env: PipelineEnv, token: StageToken
    ) -> dict[str, Any]:
        info: dict[str, Any] = {"protocol": self.protocol.name}
        if not token:
            return info
        ctx = next(iter(token.values()))

        for key in ("n_rotations", "n_paths"):
            if key in ctx:
                info[key] = ctx[key]
        if "n_paths" in ctx:
            info["n_clifford_sims"] = ctx["n_paths"]
        if ctx.get("sampled_paths"):
            info["path_count"] = "sampled (an estimate, not an exact count)"

        # Skip float-dependent stats for symbolic weights (not yet bound).
        if ctx.get("symbolic"):
            info["weights"] = "unbound (run after parameter binding)"
            return info

        per_obs = ctx.get("per_obs")
        if not per_obs:
            # Dry path skips per_obs but persists the count separately.
            if "n_observables" in ctx:
                info["n_observables"] = ctx["n_observables"]
            return info

        info["n_observables"] = len(per_obs)
        weights = per_obs[0].weights
        classical = per_obs[0].classical_values
        if len(weights) > 0:
            info["weight_sum"] = round(float(np.sum(weights)), 4)
            # L1 norm = ∑|w_i|. Coincides with weight_sum for non-negative
            # weight schemes but diverges when any path carries a negative
            # weight (e.g. QuEPP sin-branches with sign flips), so it shows
            # how much cancellation the reconstruction relies on. It is one
            # of two factors in the error bar — QuEPP's rescaling contributes
            # a further ~1/η, which QuEPP warns on itself — and QuEPP's
            # weights are coefficient-free, so it is not in the observable's
            # units.
            info["weight_l1_norm"] = round(float(np.sum(np.abs(weights))), 4)
            info["weight_range"] = [
                round(float(np.min(weights)), 4),
                round(float(np.max(weights)), 4),
            ]
            info["classical_estimate"] = round(float(weights @ classical), 6)
        return info

    def _bind_context(
        self, ctx: QEMContext, env: PipelineEnv, param_set: int | None
    ) -> QEMContext:
        """``ctx`` bound by the protocol to row ``param_set`` of
        ``env.param_sets``; unbound when the group belongs to no parameter set."""
        if param_set is None:
            return ctx
        return self.protocol.bind_parameters(
            ctx, _read_parameter_values(ctx, env, param_set)
        )

    def reduce(
        self,
        results: GroupResults,
        env: PipelineEnv,
        token: QEMContext,
        *,
        key: Mapping[str, Any],
    ) -> Any:
        """The protocol's mitigated values from the group's results in axis order,
        per observable when they come per observable.

        ``token`` is the ``QEMContext`` of the group's input item.
        """
        ordered = [results[idx] for idx in sorted(results)]
        ctx = self._bind_context(token, env, key.get(PARAM_SET_AXIS))
        if self._detect_per_obs(ordered[0]):
            reduced = {
                obs_idx: self.protocol.reduce([d[obs_idx] for d in ordered], ctx)
                for obs_idx in sorted(ordered[0].keys())
            }
        else:
            reduced = self.protocol.reduce(ordered, ctx)
        return reduced

    def _build_operations(
        self, groups: _Groups, token: StageToken, env: PipelineEnv
    ) -> list[_Operation] | None:
        protocol = self.protocol
        if type(protocol).compute_jacobian is not QEMProtocol.compute_jacobian:
            layout = groups.layout
            if not all(
                is_vector(layout.templates[template_id])
                for template_id in set(layout.template_ids[groups.rows].tolist())
            ):
                raise _DenseOnly(
                    f"{type(protocol).__name__}'s results are not numbers or "
                    "lists of numbers"
                )
            return [_ExactReduction(self, token, groups)]
        if not isinstance(protocol, ZNE) or type(protocol).reduce is not ZNE.reduce:
            raise _DenseOnly(f"{type(protocol).__name__} has no linear map of its own")
        contexts = groups.select_entries(self, token)
        weights_by_context: dict[int, np.ndarray] = {}
        for ctx in contexts:
            if id(ctx) in weights_by_context:
                continue
            try:
                found = protocol._build_extrapolation_weights(
                    ctx.get("effective_scales", protocol.scale_factors)
                )
            except ValueError as exc:
                raise _DenseOnly(str(exc)) from exc
            if found is None:
                raise _DenseOnly("the extrapolator is not a built-in linear one")
            weights_by_context[id(ctx)] = found
        affine = _build_extrapolation_affine(
            groups,
            groups.read_labels(),
            [weights_by_context[id(ctx)] for ctx in contexts],
        )
        return [
            _FallbackAffine(
                affine.weights,
                affine.offset,
                affine.layout,
                _Dense(self, token, groups),
            )
        ]

    def reject_derivative(self, env: PipelineEnv) -> None:
        """Refuse a protocol that refuses to be differentiated."""
        try:
            self.protocol.reject_derivative()
        except ValueError as exc:
            raise ContractViolation(str(exc)) from exc

    def reject_curvature(self, env: PipelineEnv) -> None:
        """Refuse a protocol that refuses second derivatives."""
        try:
            self.protocol.reject_curvature()
        except ValueError as exc:
            raise ContractViolation(str(exc)) from exc
