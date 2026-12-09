# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Pipeline results as rows with integer coordinates: how each stage groups them, and
how parameter sets are moved to the points a derivative is read from."""

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from ._layout import flatten_rows, gather_slots
from .abc import (
    PARAM_SET_AXIS,
    ChildResults,
    ContractViolation,
    GroupResults,
    NodeKey,
    PipelineEnv,
    Stage,
    StageToken,
    _list_token_axes,
    _select_item_entry,
)


def is_reducing(stage: Stage, env: PipelineEnv) -> bool:
    """Whether the pipeline calls ``stage``'s ``reduce``: it has one and its axis is
    not one ``env`` preserves."""
    return (
        type(stage).reduce is not Stage.reduce
        and stage.axis_name not in env.axes_to_preserve
    )


def move_to_points(env: PipelineEnv, offsets: npt.NDArray[np.float64]) -> PipelineEnv:
    """``env`` at each of its parameter sets moved by every row of ``offsets``,
    set by set. It shares ``env``'s artifacts, so what its runs submit counts
    toward ``env``'s run."""
    sets = np.atleast_2d(np.asarray(env.param_sets, dtype=np.float64))
    moved = copy(env)
    moved.param_sets = (sets[:, None, :] + offsets).reshape(-1, sets.shape[1])
    return moved


def _build_coordinates(
    keys: Sequence[tuple],
) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """Each axis' integer coordinate of every key, ``0`` where a key lacks it, and
    each axis' label values by coordinate (``values[axis][c - 1]`` for ``c > 0``)."""
    interned: dict[str, dict[Any, int]] = {}
    columns: dict[str, np.ndarray] = {}
    for row, key in enumerate(keys):
        for axis, value in key:
            if axis not in columns:
                columns[axis] = np.zeros(len(keys), dtype=np.int64)
                interned[axis] = {}
            codes = interned[axis]
            columns[axis][row] = codes.setdefault(value, len(codes) + 1)
    return columns, {axis: list(codes) for axis, codes in interned.items()}


def _group_rows(
    columns: Sequence[np.ndarray], n_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's group id, rows sharing every column forming a group, and each
    group's first row. Ids follow the groups' first appearance."""
    if not columns:
        return np.zeros(n_rows, dtype=np.intp), np.zeros(1, dtype=np.intp)
    dims = [int(column.max()) + 1 for column in columns]
    if math.prod(dims) < np.iinfo(np.int64).max:
        _, first, inverse = np.unique(
            np.ravel_multi_index(tuple(columns), dims),
            return_index=True,
            return_inverse=True,
        )
    else:
        order = np.lexsort(columns[::-1])
        stacked = np.stack(columns)[:, order]
        starts = np.concatenate(([True], (stacked[:, 1:] != stacked[:, :-1]).any(0)))
        first = order[starts]
        inverse = np.empty(n_rows, dtype=np.intp)
        inverse[order] = np.cumsum(starts) - 1
    by_appearance = np.argsort(first)
    relabel = np.empty_like(by_appearance)
    relabel[by_appearance] = np.arange(len(first))
    return relabel[inverse.reshape(-1)], first[by_appearance]


class ResultTable:
    """Pipeline results as rows: each row's value, its integer coordinate on every
    axis (``0`` where it has none) and the order its axes take in its key.

    Interned once from the raw keys; each stage's reduction regroups the rows by
    dropping its own axis column and keeps one row per group, so keys are built
    only when :meth:`to_results` reads the table out. The rows' structure, which
    holds no values, can be kept apart from them and given values again by
    :meth:`replace_values`.
    """

    def __init__(self, results: Mapping[NodeKey, Any]) -> None:
        keys = list(results)
        self.values: list[Any] = list(results.values())
        self.coordinates, self.labels = _build_coordinates(keys)
        self.layouts: list[tuple[str, ...]] = [
            tuple(axis for axis, _ in key) for key in keys
        ]

    @property
    def n_rows(self) -> int:
        return len(self.layouts)

    def to_results(self) -> ChildResults:
        """The rows keyed by their ``(axis, value)`` labels, in each row's order."""
        return {self.build_key(row): value for row, value in enumerate(self.values)}

    def replace_values(self, values: list[Any]) -> "ResultTable":
        """A copy of the table holding ``values`` in place of its own."""
        table = copy(self)
        table.values = values
        return table

    def build_signature(self) -> tuple:
        """What distinguishes the rows' structure: their coordinates, the label
        values those stand for, and each row's axis order."""
        return (
            tuple(
                (axis, column.tobytes()) for axis, column in self.coordinates.items()
            ),
            tuple((axis, tuple(values)) for axis, values in self.labels.items()),
            tuple(self.layouts),
        )

    def build_key(self, row: int) -> NodeKey:
        """The row's ``(axis, value)`` labels, in its order."""
        return tuple((axis, self.read_label(axis, row)) for axis in self.layouts[row])

    def read_label(self, axis: str, row: int) -> Any:
        """The row's value on ``axis``, ``None`` where it has none."""
        column = self.coordinates.get(axis)
        code = 0 if column is None else column[row]
        return self.labels[axis][code - 1] if code else None

    def read_param_set(self, row: int, own_axis: str | None) -> int | None:
        """The parameter set the row belongs to, ``None`` when it names none or the
        reduction of ``own_axis`` is over parameter sets."""
        if own_axis == PARAM_SET_AXIS:
            return None
        return self.read_label(PARAM_SET_AXIS, row)

    def read_param_labels(self) -> npt.NDArray[np.intp]:
        """Each row's parameter-set label, ``0`` where it has none."""
        column = self.coordinates.get(PARAM_SET_AXIS)
        if column is None:
            return np.zeros(self.n_rows, dtype=np.intp)
        values = np.asarray([0, *self.labels[PARAM_SET_AXIS]], dtype=np.intp)
        return values[column]

    def select_entry(
        self,
        stage: Stage,
        token: StageToken,
        row: int,
        input_axes: AbstractSet[str],
    ) -> Any:
        """``token``, or for a stage with ``tokens_by_item`` its entry for the input
        item the row descends from.

        Raises:
            ContractViolation: If the stage has no entry for the item.
        """
        if not stage.tokens_by_item:
            return token
        return _select_item_entry(stage, token, self.build_key(row), input_axes)

    def reduce_stage(
        self,
        env: PipelineEnv,
        stage: Stage,
        token: StageToken,
        foreign_axes: AbstractSet[str],
    ) -> None:
        """Reduce the rows through ``stage``.

        Rows sharing every coordinate but the stage's own form a group; its
        ``reduce`` gets the group's values by own-axis value, and one row, keyed by
        the group's own labels then its foreign ones, replaces it. A stage with no
        ``reduce``, or whose axis is preserved, passes each row through with its
        foreign labels moved to the end of its key. Groups follow their foreign
        labels' first appearance, then their own.

        Args:
            foreign_axes: Axes of the pipeline's other bundle stages.

        Raises:
            ContractViolation: If a stage with ``tokens_by_item`` has no entry for a
                group's input item.
        """
        if not self.n_rows:
            return
        reduces = is_reducing(stage, env)
        own_axis = stage.axis_name if reduces else None
        groups = self.group(own_axis, foreign_axes)
        input_axes = _list_token_axes(stage, token)
        self.values = [
            self.reduce_group(
                env,
                stage,
                token,
                rows,
                input_axes,
                {
                    self.read_label(stage.axis_name, row): self.values[row]
                    for row in rows
                },
            )
            if reduces
            else self.values[rows[0]]
            for rows in groups
        ]
        self.keep_rows(
            np.array([rows[0] for rows in groups], dtype=np.intp),
            own_axis,
            foreign_axes,
        )

    def group(
        self, own_axis: str | None, foreign_axes: AbstractSet[str]
    ) -> list[npt.NDArray[np.intp]]:
        """The rows of each group, in reduce order, each group's in ascending order."""
        foreign_ids, _ = _group_rows(
            [c for axis, c in self.coordinates.items() if axis in foreign_axes],
            self.n_rows,
        )
        group_ids, first = _group_rows(
            [c for axis, c in self.coordinates.items() if axis != own_axis],
            self.n_rows,
        )
        members = np.split(
            np.argsort(group_ids, kind="stable"),
            np.cumsum(np.bincount(group_ids))[:-1],
        )
        return [members[group] for group in np.lexsort((first, foreign_ids[first]))]

    def keep_rows(
        self,
        rows: npt.NDArray[np.intp],
        own_axis: str | None,
        foreign_axes: AbstractSet[str],
    ) -> None:
        """Keep ``rows``, in order, without ``own_axis`` and with their foreign
        labels last. The values are left as they are."""
        self.layouts = [
            tuple(
                axis
                for axis in self.layouts[row]
                if axis not in foreign_axes and axis != own_axis
            )
            + tuple(axis for axis in self.layouts[row] if axis in foreign_axes)
            for row in rows
        ]
        self.coordinates = {
            axis: column[rows]
            for axis, column in self.coordinates.items()
            if axis != own_axis
        }

    def reduce_group(
        self,
        env: PipelineEnv,
        stage: Stage,
        token: StageToken,
        rows: npt.NDArray[np.intp],
        input_axes: AbstractSet[str],
        results: GroupResults,
    ) -> Any:
        """``stage``'s reduction of ``results``, those of the group of ``rows``."""
        row = rows[0]
        return stage.reduce(
            results,
            env,
            self.select_entry(stage, token, row, input_axes),
            key={
                axis: value
                for axis, value in self.build_key(row)
                if axis != stage.axis_name
            },
        )


def gather_points(
    raw: ChildResults, n_points: int
) -> tuple[ChildResults, npt.NDArray[np.float64]]:
    """The results of the parameter sets as they stood before each was moved to
    ``n_points`` points, and every point's numbers.

    Set ``i`` moved to point ``p`` is labelled ``i * n_points + p``, and the point
    ``0`` is the set itself. The results keep their rows' labels, in arrival order;
    the numbers are ``(n_points, n)``, one row per point, each of the ``n`` numbers
    the results hold flattened.

    Raises:
        ContractViolation: If a point lacks a result, or holds one of another
            size, than the set itself.
    """
    if not raw:
        return {}, np.zeros((n_points, 0))
    table = ResultTable(raw)
    x, layout = flatten_rows(table.values)
    labels = table.read_param_labels()
    columns = [c for axis, c in table.coordinates.items() if axis != PARAM_SET_AXIS]
    group_ids, _ = _group_rows([*columns, labels // n_points], table.n_rows)
    rows = np.full((n_points, group_ids.max() + 1), -1, dtype=np.intp)
    rows[labels % n_points, group_ids] = np.arange(table.n_rows)
    if (rows < 0).any() or (layout.sizes[rows] != layout.sizes[rows[0]]).any():
        raise ContractViolation(
            "A shifted point does not hold the results of its parameter set: the "
            "backend dropped a result, or returned one of another size."
        )
    rows = rows[:, np.argsort(rows[0])]
    keys = list(raw)
    centre = {keys[row]: raw[keys[row]] for row in rows[0]}
    return centre, np.stack([x[gather_slots(layout, point)] for point in rows])
