# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Values made of numbers nested in lists, tuples and integer-keyed dicts, and how
rows of them sit in one flat ``float64`` array."""

import numbers
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt


class UnflattenableError(Exception):
    """A value that is not numbers nested in lists, tuples and integer-keyed dicts."""


def is_number_type(kind: type) -> bool:
    """Whether ``kind`` is a real number type, ``bool`` excluded."""
    return issubclass(kind, numbers.Real) and not issubclass(kind, bool)


def is_integer(value: Any) -> bool:
    """Whether ``value`` is an integer, ``bool`` excluded."""
    return type(value) is int or (
        isinstance(value, numbers.Integral) and not isinstance(value, bool)
    )


class Template(NamedTuple):
    """The shape of a value that is numbers nested in lists, tuples and dicts."""

    kind: Literal["list", "tuple", "dict"]
    keys: tuple
    """A dict's keys, in order; empty for a list or tuple."""
    children: tuple["Shape", ...]


#: A number, or the shape of a container of them.
Shape = Template | None


def count_numbers(template: Shape) -> int:
    """The number of numbers a value of shape ``template`` holds."""
    return 1 if template is None else sum(map(count_numbers, template.children))


def is_plain(template: Shape) -> bool:
    """Whether a value of shape ``template`` holds no tuple, which a mean would
    turn into a list."""
    return template is None or (
        template.kind != "tuple" and all(map(is_plain, template.children))
    )


def is_vector(template: Shape) -> bool:
    """Whether a value of shape ``template`` is a number or a list of numbers."""
    return template is None or (
        template.kind == "list" and all(child is None for child in template.children)
    )


def is_term_vector(template: Shape) -> bool:
    """Whether a value of shape ``template`` is a ``{position: number}`` dict over
    ``0..n-1``."""
    return (
        template is not None
        and template.kind == "dict"
        and all(child is None for child in template.children)
        and template.keys == tuple(range(len(template.children)))
    )


def build_vector_template(size: int) -> Template:
    """The shape of a list of ``size`` numbers."""
    return Template("list", (), (None,) * size)


def scan_value(value: Any, leaves: list, leaf_types: tuple[type, ...] = ()) -> Shape:
    """The shape of ``value``, its numbers appended to ``leaves``; an instance of
    one of ``leaf_types`` counts as a number.

    Raises:
        UnflattenableError: If ``value`` is not numbers nested in lists, tuples
            and dicts with integer keys.
    """
    if is_number_type(type(value)) or isinstance(value, leaf_types):
        leaves.append(value)
        return None
    if isinstance(value, Mapping):
        if not all(map(is_integer, value)):
            raise UnflattenableError("a dict with keys other than integers")
        return Template(
            "dict",
            tuple(value),
            tuple(scan_value(child, leaves, leaf_types) for child in value.values()),
        )
    if isinstance(value, (list, tuple)):
        kind = "tuple" if isinstance(value, tuple) else "list"
        return Template(
            kind,
            (),
            tuple(scan_value(child, leaves, leaf_types) for child in value),
        )
    raise UnflattenableError(f"a {type(value).__name__} is not a number or a container")


#: How each kind of container is built from its keys and its children's values.
_CONTAINERS: dict[str, Callable[[tuple, list], Any]] = {
    "list": lambda keys, children: children,
    "tuple": lambda keys, children: tuple(children),
    "dict": lambda keys, children: dict(zip(keys, children)),
}


def build_value(template: Shape, leaves: Iterator[Any]) -> Any:
    """The value of shape ``template`` read from the next numbers of ``leaves``."""
    if template is None:
        return next(leaves)
    children = [build_value(child, leaves) for child in template.children]
    return _CONTAINERS[template.kind](template.keys, children)


def flatten_value(value: Any) -> npt.NDArray[np.float64]:
    """The numbers of one ``value`` as a flat array, in the order it holds them.

    Raises:
        UnflattenableError: As :func:`scan_value`.
    """
    leaves: list = []
    scan_value(value, leaves)
    return np.asarray(leaves, dtype=np.float64)


def cumulate(sizes: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """``[0, sizes[0], sizes[0] + sizes[1], ...]``."""
    return np.concatenate(([0], np.cumsum(sizes))).astype(np.intp)


def enumerate_runs(sizes: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
    """``0, 1, ..., sizes[0] - 1, 0, 1, ...``: each run counted from zero."""
    return np.arange(int(sizes.sum())) - np.repeat(cumulate(sizes)[:-1], sizes)


class RowLayout(NamedTuple):
    """Where each row's numbers sit in the flat array and what shape they take."""

    offsets: npt.NDArray[np.intp]
    template_ids: npt.NDArray[np.intp]
    templates: tuple[Shape, ...]

    @property
    def sizes(self) -> npt.NDArray[np.intp]:
        return np.diff(self.offsets)

    def select(self, rows: npt.NDArray[np.intp]) -> "RowLayout":
        """The layout of ``rows``, in that order."""
        return RowLayout(
            cumulate(self.sizes[rows]), self.template_ids[rows], self.templates
        )

    def matches(self, other: "RowLayout") -> bool:
        """Whether both lay out every row alike."""
        if not np.array_equal(self.offsets, other.offsets):
            return False
        if self.templates == other.templates and np.array_equal(
            self.template_ids, other.template_ids
        ):
            return True
        return [self.templates[i] for i in self.template_ids] == [
            other.templates[i] for i in other.template_ids
        ]


def build_layout(row_templates: Sequence[Shape]) -> RowLayout:
    """The layout of rows of the given shapes, laid end to end."""
    interned: dict[Shape, int] = {}
    ids = np.fromiter(
        (interned.setdefault(t, len(interned)) for t in row_templates),
        dtype=np.intp,
        count=len(row_templates),
    )
    templates = tuple(interned)
    sizes = np.array(list(map(count_numbers, templates)), dtype=np.intp)
    return RowLayout(cumulate(sizes[ids]), ids, templates)


def gather_slots(layout: RowLayout, rows: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
    """The flat positions of the numbers of ``rows``, row after row."""
    sizes = layout.sizes[rows]
    return np.repeat(layout.offsets[rows], sizes) + enumerate_runs(sizes)


def _flatten_term_rows(
    values: Sequence[dict],
) -> tuple[npt.NDArray[np.float64], RowLayout] | None:
    """:func:`flatten_rows` for rows that are all dicts, or ``None`` when some hold
    something but numbers.

    Raises:
        UnflattenableError: If a dict has keys other than integers.
    """
    leaves: list = []
    interned: dict[tuple, int] = {}
    ids = np.empty(len(values), dtype=np.intp)
    for row, value in enumerate(values):
        leaves.extend(value.values())
        ids[row] = interned.setdefault(tuple(value), len(interned))
    if not all(all(map(is_integer, keys)) for keys in interned):
        raise UnflattenableError("a dict with keys other than integers")
    if not all(map(is_number_type, set(map(type, leaves)))):
        return None
    templates = tuple(Template("dict", keys, (None,) * len(keys)) for keys in interned)
    sizes = np.array([len(keys) for keys in interned], dtype=np.intp)
    return np.asarray(leaves, dtype=np.float64), RowLayout(
        cumulate(sizes[ids]), ids, templates
    )


def flatten_rows(
    values: Sequence[Any],
) -> tuple[npt.NDArray[np.float64], RowLayout]:
    """The numbers of ``values`` as one flat array, and each row's layout.

    Raises:
        UnflattenableError: If a value is not numbers nested in lists, tuples and
            dicts with integer keys, as a histogram is not.
    """
    if all(type(value) is dict for value in values):
        flat = _flatten_term_rows(values)
        if flat is not None:
            return flat
    leaves: list = []
    layout = build_layout([scan_value(value, leaves) for value in values])
    return np.asarray(leaves, dtype=np.float64), layout


def rebuild_rows(x: npt.NDArray[np.float64], layout: RowLayout) -> list[Any]:
    """Each row's Python value, read back from the flat array."""
    flat = x.tolist()
    offsets = layout.offsets.tolist()
    return [
        build_value(layout.templates[template_id], iter(flat[start:end]))
        for template_id, start, end in zip(
            layout.template_ids.tolist(), offsets, offsets[1:]
        )
    ]
