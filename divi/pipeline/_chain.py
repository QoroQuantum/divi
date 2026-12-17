# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""The numeric path's reduction as a compiled chain of operations over one flat array.

Expectation-value rows are flattened to one ``float64`` array with a value layout per
row. Each stage's groups, found by the :class:`~divi.pipeline._result_table.ResultTable`,
become the operations of the stage: an :class:`_Affine` map ``y = W x + b``, a
:class:`_Centre` and :class:`_Pointwise` pair for a supervised loss, or a
:class:`_Dense` call of the stage's own ``reduce`` per group. A built-in stage
supplies its own operations; any other stage stays dense.

Each operation also gives its pullback of a cotangent, its push-forward of
tangents and the curvature it adds along them, so :class:`CompiledChain` carries
derivatives of the whole reduction: exact for the affine, centring and pointwise
operations and numerical, group by group, for a dense one whose stage gives no
Jacobian of its own.
"""

import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from ._layout import (
    RowLayout,
    Shape,
    Template,
    build_layout,
    build_value,
    count_numbers,
    cumulate,
    enumerate_runs,
    flatten_rows,
    gather_slots,
    is_plain,
    is_vector,
    rebuild_rows,
)
from ._numerical_derivatives import (
    DerivativeConvergenceWarning,
    compute_curvature_numerically,
    pull_back_numerically,
    push_forward_numerically,
)
from ._result_table import ResultTable, is_reducing
from .abc import (
    BundleStage,
    ContractViolation,
    CostVariance,
    NodeKey,
    PipelineEnv,
    Stage,
    StageToken,
    _list_token_axes,
)

#: Compiled chains a pipeline keeps, least recently used dropped first.
CHAIN_CACHE_SIZE = 8


class _DenseOnly(Exception):
    """A group reduction that has no linear map of its own."""


class _NeedsValues(Exception):
    """A stage whose output layout is known only from running its own ``reduce``."""


class _Recompile(Exception):
    """A cached chain that no longer fits the run's values, with how it does not."""


@contextmanager
def _ignore_reduction_warnings() -> Iterator[None]:
    """Within the block, ignore every warning a stage's ``reduce`` raises, as the
    value pass has given them already; numerical derivatives that do not converge
    still warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", DerivativeConvergenceWarning)
        yield


class _LinearOperation:
    """An operation affine in its input, which adds no curvature."""

    def compute_curvature(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        return {}


@dataclass(frozen=True, eq=False)
class _Affine(_LinearOperation):
    """``y = W x + b`` over the flat array, with the layout of ``y``."""

    weights: csr_matrix
    offset: npt.NDArray[np.float64]
    layout: RowLayout

    def apply(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> npt.NDArray[np.float64]:
        """``y`` for the flat input ``x``."""
        return self.weights @ x + self.offset

    def pull_back(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The cotangent of the input ``x`` for the output's ``cotangent``."""
        return self.weights.T @ cotangent

    def push_forward(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The output's ``(n_directions, n_out)`` tangents for the input's."""
        return (self.weights @ tangents.T).T


@dataclass(frozen=True, eq=False)
class _FallbackAffine(_Affine):
    """A map that runs the stage's own reduction on an input that is not finite."""

    fallback: "_Dense"

    def apply(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> npt.NDArray[np.float64]:
        if np.isfinite(x).all():
            return super().apply(x, env)
        return self.fallback.apply(x, env)


@dataclass(frozen=True, eq=False)
class _Dense:
    """A stage's own ``reduce``, called per group on the rows' Python values.

    Its derivatives are numerical, group by group; the calls made for them do not
    repeat the warnings the value pass gave.
    """

    stage: Stage
    token: StageToken
    groups: "_Groups"
    out_layout: RowLayout | None = None
    """The layout of the output once compiled."""

    def reduce_table(self, table: ResultTable, env: PipelineEnv) -> None:
        """Reduce the rows of ``table`` in place through the stage."""
        groups = self.groups
        table.reduce_stage(env, self.stage, self.token, groups.foreign_axes)

    def reduce_rows(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> tuple[npt.NDArray[np.float64], RowLayout]:
        """The flat output for the flat input ``x``, and its layout."""
        table = self.groups.table.replace_values(rebuild_rows(x, self.groups.layout))
        self.reduce_table(table, env)
        return flatten_rows(table.values)

    def apply(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> npt.NDArray[np.float64]:
        """The flat output for the flat input ``x``.

        Raises:
            _Recompile: If the output no longer has the layout it had.
        """
        y, layout = self.reduce_rows(x, env)
        if self.out_layout is not None and not layout.matches(self.out_layout):
            raise _Recompile(
                f"{type(self.stage).__name__}.reduce returns another shape than before."
            )
        return y

    def pull_back(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The cotangent of the input ``x`` for the output's ``cotangent``."""
        layout = self.groups.layout
        pulled = np.zeros(len(x))
        with _ignore_reduction_warnings():
            for _, seed, rows, children, reduction in self._probe_seeded_groups(
                x, cotangent, env
            ):
                by_child = pull_back_numerically(reduction, children, seed)
                for row, label in zip(rows, children):
                    pulled[layout.offsets[row] : layout.offsets[row + 1]] = by_child[
                        label
                    ]
        return pulled

    def push_forward(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The output's ``(n_directions, n_out)`` tangents for the input's."""
        out = self.layout.offsets
        pushed = np.zeros((len(tangents), int(out[-1])))
        with _ignore_reduction_warnings():
            for group, rows, children, reduction in self._probe_groups(x, env):
                pushed[:, out[group] : out[group + 1]] = push_forward_numerically(
                    reduction, children, self._slice_tangents(tangents, rows, children)
                )
        return pushed

    def compute_curvature(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """The output's ``cotangent``-weighted curvature along the input's
        ``tangents``, by parameter-set label."""
        labels = self.groups.table.read_param_labels()
        curvature: dict[int, npt.NDArray[np.float64]] = {}
        with _ignore_reduction_warnings():
            for _, seed, rows, children, reduction in self._probe_seeded_groups(
                x, cotangent, env
            ):
                matrix = compute_curvature_numerically(
                    reduction,
                    children,
                    self._slice_tangents(tangents, rows, children),
                    seed,
                )
                label = int(labels[rows[0]])
                curvature[label] = curvature.get(label, 0.0) + matrix
        return curvature

    def compute_parameter_gradient(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """No contribution: the stage's own ``reduce`` depends on the parameters
        only through its results."""
        return {}

    @property
    def layout(self) -> RowLayout:
        """The layout of the output once compiled."""
        if self.out_layout is None:
            raise ContractViolation(
                f"{type(self.stage).__name__} has not reduced yet, so it has no "
                "output to differentiate."
            )
        return self.out_layout

    def _slice_tangents(
        self,
        tangents: npt.NDArray[np.float64],
        rows: npt.NDArray[np.intp],
        children: Mapping[Any, Any],
    ) -> dict[Any, npt.NDArray[np.float64]]:
        """Each child's columns of ``tangents``."""
        offsets = self.groups.layout.offsets
        return {
            label: tangents[:, offsets[row] : offsets[row + 1]]
            for row, label in zip(rows, children)
        }

    def _probe_groups(
        self,
        x: npt.NDArray[np.float64],
        env: PipelineEnv,
        selected: Iterable[int] | None = None,
    ) -> Iterator[
        tuple[
            int,
            npt.NDArray[np.intp],
            dict[Any, Any],
            Callable[[Mapping[Any, Any]], Any],
        ]
    ]:
        """Each group of the stage (or each ``selected`` one) with its member rows,
        its children's values read from ``x``, and its reduction."""
        groups = self.groups
        layout, table = groups.layout, groups.table
        for group in range(len(groups.first)) if selected is None else selected:
            rows = groups.rows[groups.starts[group] : groups.starts[group + 1]]
            children = {
                table.read_label(self.stage.axis_name, row): build_value(
                    layout.templates[layout.template_ids[row]],
                    iter(x[layout.offsets[row] : layout.offsets[row + 1]].tolist()),
                )
                for row in rows
            }
            reduction = partial(
                table.reduce_group,
                env,
                self.stage,
                self.token,
                rows,
                groups.input_axes,
            )
            yield group, rows, children, reduction

    def _probe_seeded_groups(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> Iterator[
        tuple[
            int,
            npt.NDArray[np.float64],
            npt.NDArray[np.intp],
            dict[Any, Any],
            Callable[[Mapping[Any, Any]], Any],
        ]
    ]:
        """Each group the output's ``cotangent`` seeds, as :meth:`_probe_groups`
        gives it, with its seed."""
        out = self.layout.offsets
        seeds = [cotangent[out[g] : out[g + 1]] for g in range(len(self.groups.first))]
        selected = [group for group, seed in enumerate(seeds) if seed.any()]
        for group, rows, children, reduction in self._probe_groups(x, env, selected):
            yield group, seeds[group], rows, children, reduction


@dataclass(frozen=True, eq=False)
class _Centre(_LinearOperation):
    """``y = x - mean(x) + k`` within each group of the flat array: a rank-one
    correction, never a dense matrix."""

    membership: csr_matrix
    """``(n_groups, n)`` ones where a number belongs to a group."""
    sizes: npt.NDArray[np.float64]
    shift: npt.NDArray[np.float64]
    """The ``k`` added to each number."""
    layout: RowLayout

    def apply(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> npt.NDArray[np.float64]:
        return self.push_forward(x, x[None], env)[0] + self.shift

    def pull_back(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """The centring is symmetric, so it pulls back as it pushes forward."""
        pushed = self.push_forward(x, np.atleast_2d(cotangent.T), env)
        return pushed.T.reshape(cotangent.shape)

    def push_forward(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """``tangents`` less each group's mean, ``(n_directions, n)``."""
        means = (self.membership @ tangents.T) / self.sizes[:, None]
        return tangents - (self.membership.T @ means).T


@dataclass(frozen=True, eq=False)
class _Pointwise:
    """``y_i = f(x_i, args_i)`` for every number of the flat array."""

    value: Callable[..., npt.ArrayLike]
    slope: Callable[..., npt.NDArray[np.float64]]
    curvature: Callable[..., npt.NDArray[np.float64]]
    args: tuple[npt.NDArray[np.float64], ...]
    """What ``f`` takes beside ``x``, one number per number of ``x``."""
    labels: npt.NDArray[np.intp]
    """The parameter-set label of each number."""
    layout: RowLayout

    def apply(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> npt.NDArray[np.float64]:
        return np.asarray(self.value(x, *self.args), dtype=np.float64)

    def pull_back(
        self,
        x: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        return (cotangent.T * self.slope(x, *self.args)).T

    def push_forward(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        return tangents * self.slope(x, *self.args)

    def compute_curvature(
        self,
        x: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """The ``cotangent``-weighted curvature along ``tangents``, by
        parameter-set label."""
        weights = cotangent * self.curvature(x, *self.args)
        curvature = {}
        for label in np.unique(self.labels):
            along = tangents[:, self.labels == label]
            curvature[int(label)] = (along * weights[self.labels == label]) @ along.T
        return curvature


#: What a chain applies at one level.
_Operation = _Affine | _Dense | _Centre | _Pointwise


@dataclass(frozen=True, eq=False)
class _Groups:
    """The groups one stage reduces: member rows group after group, in reduce order."""

    table: ResultTable
    axis: str
    layout: RowLayout
    rows: npt.NDArray[np.intp]
    starts: npt.NDArray[np.intp]
    foreign_axes: AbstractSet[str]
    input_axes: AbstractSet[str]

    @cached_property
    def sizes(self) -> npt.NDArray[np.intp]:
        return np.diff(self.starts)

    @cached_property
    def first(self) -> npt.NDArray[np.intp]:
        """Each group's first member row, the one its output row keeps."""
        return self.rows[self.starts[:-1]]

    @cached_property
    def group_ids(self) -> npt.NDArray[np.intp]:
        """The group of each member."""
        return np.repeat(np.arange(len(self.first)), self.sizes)

    def select_entries(self, stage: Stage, token: StageToken) -> list[Any]:
        """The token entry of each group's input item."""
        return [
            self.table.select_entry(stage, token, row, self.input_axes)
            for row in self.first
        ]

    def read_param_set(self, group: int) -> int | None:
        """The parameter set ``group``'s reduction sees, ``None`` for none."""
        return self.table.read_param_set(self.first[group], self.axis)

    def read_param_labels(self) -> npt.NDArray[np.intp]:
        """The parameter-set label of each number the stage reads."""
        return np.repeat(self.table.read_param_labels(), self.layout.sizes)

    def read_labels(self) -> npt.NDArray[np.intp]:
        """Each member's integer label on the stage's axis."""
        values = self.table.labels[self.axis]
        return np.asarray([0, *values], dtype=np.intp)[
            self.table.coordinates[self.axis][self.rows]
        ]

    def sort_members(self, labels: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
        """The member positions of each group in label order, group after group."""
        return np.lexsort((labels, self.group_ids))


def _build_gather_affine(
    layout: RowLayout, rows: npt.NDArray[np.intp], out_layout: RowLayout
) -> _Affine:
    """The map that copies the numbers of ``rows`` of ``layout``, row after row."""
    slots = gather_slots(layout, rows)
    n_out = len(slots)
    weights = csr_matrix(
        (np.ones(n_out), slots, np.arange(n_out + 1)),
        shape=(n_out, int(layout.offsets[-1])),
    )
    return _Affine(weights, np.zeros(n_out), out_layout)


def build_stack_affine(groups: _Groups) -> _Affine:
    """Each group's members stacked in arrival order: the one member's value, or the
    list of every member's."""
    layout = groups.layout
    ids = layout.template_ids[groups.rows]
    templates = [
        layout.templates[ids[start]]
        if end - start == 1
        else Template("list", (), tuple(layout.templates[i] for i in ids[start:end]))
        for start, end in zip(groups.starts, groups.starts[1:])
    ]
    return _build_gather_affine(layout, groups.rows, build_layout(templates))


def build_member_sum_affine(
    groups: _Groups,
    member_weights: npt.NDArray[np.float64],
    channels: Mapping[int, tuple[npt.NDArray[np.intp], Shape]],
) -> _Affine:
    """Each group's output numbers as weighted sums of its members' numbers.

    A member of template ``t`` adds ``member_weights`` times its numbers at the
    positions ``channels[t][0]``, in that order, to its group's output, of shape
    ``channels[t][1]``.

    Raises:
        _DenseOnly: If a group's members differ in shape.
    """
    layout = groups.layout
    ids = layout.template_ids[groups.rows]
    first_ids = ids[groups.starts[:-1]]
    if (ids != np.repeat(first_ids, groups.sizes)).any():
        raise _DenseOnly("the members of a group differ in shape")
    template_ids = sorted(channels)
    index_of = np.zeros(max(template_ids) + 1, dtype=np.intp)
    index_of[template_ids] = np.arange(len(template_ids))
    widths = np.array([len(channels[t][0]) for t in template_ids], dtype=np.intp)
    positions = np.concatenate([channels[t][0] for t in template_ids])
    member = index_of[ids]
    member_widths = widths[member]
    runs = enumerate_runs(member_widths)
    out_offsets = cumulate(widths[index_of[first_ids]])
    out_slots = np.repeat(out_offsets[groups.group_ids], member_widths) + runs
    in_slots = (
        np.repeat(layout.offsets[groups.rows], member_widths)
        + positions[np.repeat(cumulate(widths)[member], member_widths) + runs]
    )
    weights = csr_matrix(
        (np.repeat(member_weights, member_widths), (out_slots, in_slots)),
        shape=(int(out_offsets[-1]), int(layout.offsets[-1])),
    )
    return _Affine(
        weights,
        np.zeros(int(out_offsets[-1])),
        build_layout([channels[t][1] for t in first_ids.tolist()]),
    )


def build_mean_affine(
    groups: _Groups, *, divide: bool = True, vector_only: bool = False
) -> _Affine:
    """Each group's members averaged number by number, or summed unless ``divide``.

    Raises:
        _DenseOnly: If a group's members differ in shape, or hold a shape the
            mean of which is not elementwise.
    """
    templates = groups.layout.templates
    first_ids = set(
        groups.layout.template_ids[groups.rows[groups.starts[:-1]]].tolist()
    )
    keeps_shape = is_vector if vector_only else is_plain
    if not all(keeps_shape(templates[i]) for i in first_ids):
        raise _DenseOnly("a group's values are not numbers or lists of numbers")
    member_weights = (
        1.0 / groups.sizes[groups.group_ids] if divide else np.ones(len(groups.rows))
    )
    return build_member_sum_affine(
        groups,
        member_weights,
        {i: (np.arange(count_numbers(templates[i])), templates[i]) for i in first_ids},
    )


def list_reduction_levels(
    stages: Sequence[Stage],
) -> list[tuple[int, frozenset[str]]]:
    """Each stage's position and foreign axes, in reduce order: the bundle stages
    bottom-up, then the spec stage."""
    axes = {stage.axis_name for stage in stages[1:]}
    return [
        (idx, frozenset(axes - {stages[idx].axis_name}))
        for idx in range(len(stages) - 1, 0, -1)
    ] + [(0, frozenset())]


def _build_private_operations(
    stage: Stage, groups: _Groups, token: StageToken, env: PipelineEnv
) -> list[_Operation] | None:
    """The operations of ``stage``'s reduction of ``groups``; ``None`` when it has
    none of its own, or overrides the ``reduce`` they were written for, and is
    called as written instead."""
    owner = next(cls for cls in type(stage).__mro__ if "_build_operations" in vars(cls))
    if type(stage).reduce is not owner.reduce:
        return None
    try:
        return stage._build_operations(groups, token, env)
    except _DenseOnly:
        return None


def _apply_in_turn(
    operations: Sequence[_Operation],
    x: npt.NDArray[np.float64] | None,
    env: PipelineEnv,
) -> list[npt.NDArray[np.float64]]:
    """What each of ``operations`` leaves applied in turn to ``x``; none when ``x``
    is ``None``."""
    outputs: list[npt.NDArray[np.float64]] = []
    if x is None:
        return outputs
    for operation in operations:
        x = operation.apply(x, env)
        outputs.append(x)
    return outputs


def _compile_level(
    stage: Stage,
    token: StageToken,
    foreign_axes: AbstractSet[str],
    table: ResultTable,
    env: PipelineEnv,
    x: npt.NDArray[np.float64] | None,
    layout: RowLayout,
) -> tuple[list[_Operation], list[npt.NDArray[np.float64]], RowLayout]:
    """The operations of ``stage`` on the rows of ``table`` holding ``x``, what
    each leaves when applied in turn, and the layout of the last; ``table`` then
    holds the rows the stage leaves. No operation when the stage leaves the rows as
    they are. Nothing is applied when ``x`` is ``None``, as when only the
    operations are wanted.

    Raises:
        _NeedsValues: If ``x`` is ``None`` and the stage stays dense.
    """
    reduces = is_reducing(stage, env)
    own_axis = stage.axis_name if reduces else None
    members = table.group(own_axis, foreign_axes)
    keep = np.array([rows[0] for rows in members], dtype=np.intp)
    before = table.replace_values([])
    table.keep_rows(keep, own_axis, foreign_axes)

    if not reduces:
        if np.array_equal(keep, np.arange(before.n_rows)):
            return [], [], layout
        selection = _build_gather_affine(layout, keep, layout.select(keep))
        return [selection], _apply_in_turn([selection], x, env), selection.layout

    groups = _Groups(
        before,
        stage.axis_name,
        layout,
        np.concatenate(members),
        cumulate(list(map(len, members))),
        foreign_axes,
        _list_token_axes(stage, token),
    )
    operations: list[_Operation] = _build_private_operations(
        stage, groups, token, env
    ) or [_Dense(stage, token, groups)]
    last = operations[-1]
    if isinstance(last, _Dense) and last.out_layout is None:
        if x is None:
            raise _NeedsValues
        y, out_layout = last.reduce_rows(x, env)
        return [replace(last, out_layout=out_layout)], [y], out_layout
    if x is None:
        return operations, [], last.layout
    return operations, _apply_in_turn(operations, x, env), last.layout


@dataclass(frozen=True, eq=False)
class CompiledChain:
    """The operations of every stage of one pipeline run, reusable while the run's
    structure is the same."""

    levels: list[_Operation]
    table: ResultTable
    """The structure of the rows the chain leaves."""
    layout: RowLayout
    tokens: tuple[StageToken, ...]
    """The tokens the chain was compiled for: keeping them alive keeps their ids
    from naming another run's tokens."""
    source: ResultTable
    """The structure of the rows the chain reads."""
    source_layout: RowLayout
    measured_level: int
    """The index into a run's values of what the measurement stage leaves."""
    measured_table: ResultTable
    """The structure of the rows the measurement stage leaves."""

    @property
    def measured_layout(self) -> RowLayout:
        """The layout of what the measurement stage leaves."""
        level = self.measured_level
        return self.levels[level - 1].layout if level else self.source_layout

    @property
    def is_affine(self) -> bool:
        """Whether every operation is affine, so the cotangent of each result is
        known before any is."""
        return all(isinstance(level, _LinearOperation) for level in self.levels)

    def forward(
        self, x: npt.NDArray[np.float64], env: PipelineEnv
    ) -> list[npt.NDArray[np.float64]]:
        """``x`` and what each level leaves from it, the last the chain's output.

        Raises:
            _Recompile: If a stage's output no longer has the shape it had.
        """
        values = [x]
        for level in self.levels:
            values.append(level.apply(values[-1], env))
        return values

    def pull_back(
        self,
        values: Sequence[npt.NDArray[np.float64]] | None,
        cotangent: npt.NDArray[np.float64],
        env: PipelineEnv,
        *,
        start: int | None = None,
        stop: int = 0,
    ) -> list[npt.NDArray[np.float64]]:
        """The cotangents of ``values[stop]`` to ``values[start]`` (the input to
        the output by default), from ``cotangent`` on ``values[start]``.

        ``values`` may be ``None`` for an affine chain, whose maps need none. A
        ``cotangent`` with one column per direction pulls them all back at once
        through every level but a numerical dense one.
        """
        if values is None:
            values = [np.empty(0)] * (len(self.levels) + 1)
        start = len(self.levels) if start is None else start
        cotangents = [cotangent]
        for index in range(start - 1, stop - 1, -1):
            cotangents.append(
                self.levels[index].pull_back(values[index], cotangents[-1], env)
            )
        return cotangents[::-1]

    def push_forward(
        self,
        values: Sequence[npt.NDArray[np.float64]],
        tangents: npt.NDArray[np.float64],
        env: PipelineEnv,
    ) -> list[npt.NDArray[np.float64]]:
        """The ``(n_directions, n)`` tangents of each of ``values``, from the
        input's."""
        pushed = [tangents]
        for level, value in zip(self.levels, values):
            pushed.append(level.push_forward(value, pushed[-1], env))
        return pushed

    def compute_curvature(
        self,
        values: Sequence[npt.NDArray[np.float64]],
        tangents: Sequence[npt.NDArray[np.float64]],
        cotangents: Sequence[npt.NDArray[np.float64]],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """The curvature the levels add along the input's tangents, weighted by the
        output's cotangent, by parameter-set label.

        Args:
            values: What :meth:`forward` gave.
            tangents: What :meth:`push_forward` gave.
            cotangents: What :meth:`pull_back` gave.
        """
        curvature: dict[int, npt.NDArray[np.float64]] = {}
        for index, level in enumerate(self.levels):
            for label, matrix in level.compute_curvature(
                values[index], tangents[index], cotangents[index + 1], env
            ).items():
                curvature[label] = curvature.get(label, 0.0) + matrix
        return curvature

    def compute_parameter_gradient(
        self,
        values: Sequence[npt.NDArray[np.float64]],
        cotangents: Sequence[npt.NDArray[np.float64]],
        env: PipelineEnv,
    ) -> dict[int, npt.NDArray[np.float64]]:
        """The output's cotangent-weighted derivative in the parameters at fixed
        raw results, by parameter-set label, summed over the dense levels.

        Args:
            values: What :meth:`forward` gave.
            cotangents: What :meth:`pull_back` gave.
        """
        gradients: dict[int, npt.NDArray[np.float64]] = {}
        for index, level in enumerate(self.levels):
            if not isinstance(level, _Dense):
                continue
            for label, gradient in level.compute_parameter_gradient(
                values[index], cotangents[index + 1], env
            ).items():
                gradients[label] = gradients.get(label, 0.0) + gradient
        return gradients

    def read_number_sets(self, stride: int) -> npt.NDArray[np.intp]:
        """The parameter set of each number the chain reads, its label over
        ``stride``."""
        return (
            np.repeat(self.source.read_param_labels(), self.source_layout.sizes)
            // stride
        )

    def build_cotangent(
        self, seeds: npt.NDArray[np.float64], n_sets: int, stride: int = 1
    ) -> npt.NDArray[np.float64]:
        """The output's cotangent that gives each parameter set's output the row of
        ``seeds`` for its set, a row's set being its label over ``stride``.

        Raises:
            ValueError: If ``seeds`` does not hold a row for each of the ``n_sets``
                parameter sets, or a row is not one number for each number of its
                set's output.
        """
        if len(seeds) != n_sets:
            raise ValueError(f"Got {len(seeds)} seed rows for {n_sets} parameter sets.")
        sizes = self.layout.sizes
        width = seeds.shape[1]
        if (sizes != width).any():
            raise ValueError(
                f"Got {width} seeds per parameter set for "
                f"{int(sizes[sizes != width][0])} outputs."
            )
        sets = self.table.read_param_labels() // stride
        return seeds[sets].reshape(-1)

    def build_output_jacobian(
        self, tangents: npt.NDArray[np.float64], n_sets: int, stride: int = 1
    ) -> npt.NDArray[np.float64]:
        """Each parameter set's ``(n_outputs, n_directions)`` Jacobian from the
        output's ``(n_directions, n)`` tangents, the rows of a set summed as
        :meth:`build_cotangent` seeds them."""
        sets = self.table.read_param_labels() // stride
        width = int(self.layout.sizes[0]) if len(sets) else 0
        per_row = tangents.reshape(len(tangents), len(sets), width)
        jacobians = np.zeros((n_sets, width, len(tangents)))
        np.add.at(jacobians, sets, per_row.transpose(1, 2, 0))
        return jacobians

    def read(self, y: npt.NDArray[np.float64]) -> dict[Any, Any]:
        """The results keyed as the stages leave them, from the final flat array."""
        return self.table.replace_values(rebuild_rows(y, self.layout)).to_results()

    def propagate_covariance(
        self,
        values: Sequence[npt.NDArray[np.float64]],
        blocks: Mapping[tuple[NodeKey, ...], CostVariance],
        env: PipelineEnv,
    ) -> dict[Any, CostVariance]:
        """Each output's covariance from the independent ``blocks`` of what the
        measurement stage leaves, each keyed by the rows it covers (their labels
        in any order): to first order, plus the second-order term of every
        pointwise level. Needs no :meth:`find_numerical_stage`.

        A block reaches only the numbers that read it, so a ``nan`` block leaves
        the others finite.

        Raises:
            ContractViolation: If a row has no block, or a block does not match
                its rows.
        """
        stop = self.measured_level
        table, layout = self.measured_table, self.measured_layout
        row_of = {frozenset(table.build_key(row)): row for row in range(table.n_rows)}
        entry_rows, entry_columns, entries = [], [], []
        for keys, block in blocks.items():
            rows = [row_of.pop(frozenset(key), None) for key in keys]
            if None in rows:
                raise ContractViolation(
                    f"The shot-noise variance of results {keys!r} covers results "
                    "the reduction does not hold."
                )
            numbers = gather_slots(layout, np.array(rows, dtype=np.intp))
            block = np.atleast_2d(np.asarray(block, dtype=np.float64))
            if block.shape != (numbers.size, numbers.size):
                raise ContractViolation(
                    f"The shot-noise variance of results {keys!r} has shape "
                    f"{block.shape}, but they hold {numbers.size} numbers."
                )
            entry_rows.append(np.repeat(numbers, numbers.size))
            entry_columns.append(np.tile(numbers, numbers.size))
            entries.append(block.ravel())
        if row_of:
            key = table.build_key(next(iter(row_of.values())))
            raise ContractViolation(f"No shot-noise variance for result {key!r}.")
        size = len(values[stop])
        covariance = csr_matrix(
            (
                np.concatenate(entries),
                (np.concatenate(entry_rows), np.concatenate(entry_columns)),
            ),
            shape=(size, size),
        )
        cotangents = self.pull_back(
            values, np.eye(int(self.layout.offsets[-1])), env, stop=stop
        )
        total = _transform_covariance(cotangents[0].T, covariance)
        diagonal = np.diag_indices_from(total)
        total[diagonal] = np.maximum(
            total[diagonal]
            + self._compute_second_order_terms(values, cotangents, covariance, env),
            0.0,
        )
        out: dict[Any, CostVariance] = {}
        offsets = self.layout.offsets
        for row in range(self.table.n_rows):
            numbers = slice(int(offsets[row]), int(offsets[row + 1]))
            covariance = total[numbers, numbers]
            key = self.table.build_key(row)
            out[key] = float(covariance[0, 0]) if covariance.size == 1 else covariance
        return out

    def find_numerical_stage(self) -> Stage | None:
        """The stage of the first level after the measurement stage whose
        derivative is only numerical."""
        return next(
            (
                level.stage
                for level in self.levels[self.measured_level :]
                if type(level) is _Dense
            ),
            None,
        )

    def _compute_second_order_terms(
        self,
        values: Sequence[npt.NDArray[np.float64]],
        cotangents: Sequence[npt.NDArray[np.float64]],
        covariance: csr_matrix,
        env: PipelineEnv,
    ) -> npt.NDArray[np.float64]:
        """``-½ tr((D Σ_z)²)`` of each output number, summed over the pointwise
        levels, ``D`` the number's cotangent there times the level's curvature and
        ``Σ_z`` the covariance of the level's inputs it reads, from the
        measurement level's ``covariance``; ``cotangents`` are the outputs'
        columns from the measurement level up."""
        stop = self.measured_level
        corrections = np.zeros(cotangents[-1].shape[1])
        for index in range(stop, len(self.levels)):
            level = self.levels[index]
            if not isinstance(level, _Pointwise):
                continue
            curvature = level.curvature(values[index], *level.args)
            weights = cotangents[index - stop + 1] * curvature[:, None]
            for number, weight in enumerate(weights.T):
                read = np.flatnonzero(weight)
                if not read.size:
                    continue
                unit = np.zeros((len(values[index]), read.size))
                unit[read, np.arange(read.size)] = 1.0
                inputs = self.pull_back(values, unit, env, start=index, stop=stop)[0]
                scaled = weight[read, None] * _transform_covariance(
                    inputs.T, covariance
                )
                corrections[number] -= 0.5 * float(np.sum(scaled * scaled.T))
        return corrections


def _transform_covariance(
    jacobian: npt.NDArray[np.float64], covariance: csr_matrix
) -> npt.NDArray[np.float64]:
    """``J Σ Jᵀ``, with ``J``'s zero entries skipped, so an undefined entry of
    ``Σ`` reaches only the rows of ``J`` that read it."""
    sparse = csr_matrix(jacobian)
    return (sparse @ covariance @ sparse.T).toarray()


def compile_chain(
    stages: Sequence[Stage],
    tokens: Sequence[StageToken],
    table: ResultTable,
    env: PipelineEnv,
    x: npt.NDArray[np.float64] | None,
    layout: RowLayout,
) -> tuple[CompiledChain, list[npt.NDArray[np.float64]]]:
    """Compile every stage over the rows of ``table`` holding ``x``, bundle stages
    bottom-up then the spec stage, applying each as it goes.

    ``table`` is left holding the structure of the rows the last stage keeps. With
    ``x`` as ``None`` only the operations are built, and nothing is applied.

    Returns:
        The chain and what each of its levels leaves, from ``x`` on; no values
        when ``x`` is ``None``.

    Raises:
        _NeedsValues: If ``x`` is ``None`` and a stage stays dense.
    """
    source, source_layout = table.replace_values([]), layout
    measured_level, measured_table = 0, source
    levels: list[_Operation] = []
    values: list[npt.NDArray[np.float64]] = [] if x is None else [x]
    for idx, foreign_axes in list_reduction_levels(stages):
        stage = stages[idx]
        operations, outputs, layout_after = _compile_level(
            stage,
            tokens[idx],
            foreign_axes,
            table,
            env,
            None if x is None else values[-1],
            layout,
        )
        levels.extend(operations)
        values.extend(outputs)
        layout = layout_after
        if isinstance(stage, BundleStage) and stage.handles_measurement:
            measured_level, measured_table = len(levels), table.replace_values([])
    chain = CompiledChain(
        levels,
        table,
        layout,
        tuple(tokens),
        source,
        source_layout,
        measured_level=measured_level,
        measured_table=measured_table,
    )
    return chain, values


def build_chain_key(
    table: ResultTable,
    layout: RowLayout,
    tokens: Sequence[StageToken],
    env: PipelineEnv,
) -> tuple:
    """What a compiled chain depends on: the tokens, what the env declares, the
    run's shape and the rows present, laid out as they are."""
    labels_key = None
    if env.labels is not None:
        labels = np.asarray(env.labels)
        labels_key = (
            labels.shape,
            str(labels.dtype),
            tuple(map(repr, labels.ravel()))
            if labels.dtype == object
            else labels.tobytes(),
        )
    return (
        tuple(map(id, tokens)),
        len(env.param_sets),
        env.axes_to_preserve,
        labels_key,
        table.build_signature(),
        layout.template_ids.tobytes(),
        layout.templates,
    )


def prepare_chain(
    cache: OrderedDict[tuple, CompiledChain],
    stages: Sequence[Stage],
    tokens: Sequence[StageToken],
    raw: ResultTable,
    env: PipelineEnv,
    *,
    apply: bool = True,
) -> tuple[CompiledChain, list[npt.NDArray[np.float64]]]:
    """The chain for the structure of the raw rows ``raw``, compiled on the first run
    of that structure and kept in ``cache`` up to :data:`CHAIN_CACHE_SIZE` chains,
    and what each of its levels leaves applied to ``raw``'s values; without
    ``apply``, nothing is applied.

    Raises:
        UnflattenableError: If a value is not numbers nested in lists, tuples and
            dicts with integer keys.
        _NeedsValues: If ``apply`` is off and a stage stays dense, as its layout is
            known only from its own ``reduce`` run on values.
    """
    x, layout = flatten_rows(raw.values)
    key = build_chain_key(raw, layout, tokens, env)
    chain = cache.get(key)
    if chain is not None:
        cache.move_to_end(key)
        if not apply:
            return chain, []
        try:
            return chain, chain.forward(x, env)
        except _Recompile:
            pass
    chain, values = compile_chain(
        stages,
        tokens,
        raw.replace_values([]),
        env,
        x if apply else None,
        layout,
    )
    cache[key] = chain
    cache.move_to_end(key)
    while len(cache) > CHAIN_CACHE_SIZE:
        cache.popitem(last=False)
    return chain, values
