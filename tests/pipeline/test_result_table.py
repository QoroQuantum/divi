# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for ResultTable: how a stage's groups are formed and reduced, and how
moved parameter sets are gathered back."""

import numpy as np
import pytest

from divi.pipeline import ContractViolation, PipelineEnv
from divi.pipeline._result_table import _build_coordinates, _group_rows, gather_points
from tests._helpers import exact_match

from ._helpers import (
    DROPPED_RESULT_MESSAGE,
    AxisStage,
    ItemTokenStage,
    SummingStage,
    reduce_table,
)

_SPEC = ("spec", 0)


@pytest.fixture
def two_param_set_env(dummy_expval_backend):
    return PipelineEnv(backend=dummy_expval_backend, param_sets=[[0.1], [0.2]])


class TestReduceStage:
    """Spec: a stage's groups are the results differing only on its own axis; each
    gets its token entry and its labels on every other axis as its key."""

    def test_item_token_stage_gets_the_entry_of_its_input_item(self, two_param_set_env):
        """The item is the group's labels on the input batch's axes, whichever
        order the key lists them in; the stage's own and later axes do not name it."""
        keys = [
            (_SPEC, ("param_set", ps), ("early", 4), ("x", child), ("y", 0))
            for ps in (0, 1)
            for child in (0, 1)
        ]
        stage = ItemTokenStage()

        reduced = reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            {(_SPEC, ("early", 4)): "entry"},
            {"early", "param_set", "y"},
        )

        assert [token for _, token, _ in stage.calls] == ["entry", "entry"]
        assert reduced == {
            (_SPEC, ("param_set", 0), ("early", 4), ("y", 0)): 2.0,
            (_SPEC, ("param_set", 1), ("early", 4), ("y", 0)): 2.0,
        }

    def test_a_missing_item_entry_raises(self, two_param_set_env):
        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "ItemTokenStage has no token entry for the input item of result "
                "(('spec', 0), ('early', 4), ('x', 0)); known items: "
                "[(('spec', 0), ('early', 3))]."
            ),
        ):
            reduce_table(
                ItemTokenStage(),
                {(_SPEC, ("early", 4), ("x", 0)): 1.0},
                two_param_set_env,
                {(_SPEC, ("early", 3)): "entry"},
                {"early"},
            )

    def test_stage_without_item_tokens_gets_its_whole_token(self, two_param_set_env):
        token = {(_SPEC,): "entry"}
        stage = SummingStage()

        reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0, (_SPEC, ("x", 1)): 2.0},
            two_param_set_env,
            token,
            frozenset(),
        )

        assert [seen for _, seen, _ in stage.calls] == [token]

    def test_each_group_gets_its_labels_on_every_other_axis_and_the_run_env(
        self, two_param_set_env
    ):
        stage = SummingStage()
        keys = [(_SPEC, ("x", 0), ("param_set", ps)) for ps in (1, 0)]

        reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            None,
            {"param_set"},
        )

        assert [key for _, _, key in stage.calls] == [
            {"spec": 0, "param_set": 1},
            {"spec": 0, "param_set": 0},
        ]
        assert all(env is two_param_set_env for env in stage.envs)

    def test_a_group_without_a_param_set_has_none_in_its_key(self, two_param_set_env):
        stage = SummingStage()

        reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0},
            two_param_set_env,
            None,
            {"param_set"},
        )

        assert [key for _, _, key in stage.calls] == [{"spec": 0}]

    def test_the_param_set_stage_key_leaves_out_its_own_axis(self, two_param_set_env):
        stage = SummingStage("param_set")
        keys = [(_SPEC, ("param_set", ps)) for ps in (0, 1)]

        reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            None,
            frozenset(),
        )

        assert [key for _, _, key in stage.calls] == [{"spec": 0}]

    def test_groups_follow_their_foreign_labels_then_their_own(self, two_param_set_env):
        keys = [
            (_SPEC, ("x", 0), ("param_set", 0)),
            (_SPEC, ("x", 0), ("param_set", 1)),
            (("spec", 1), ("x", 0), ("param_set", 0)),
            (_SPEC, ("x", 1), ("param_set", 1)),
        ]

        reduced = reduce_table(
            SummingStage(),
            dict(zip(keys, [1.0, 2.0, 3.0, 4.0])),
            two_param_set_env,
            None,
            {"param_set"},
        )

        assert list(reduced.items()) == [
            ((_SPEC, ("param_set", 0)), 1.0),
            ((("spec", 1), ("param_set", 0)), 3.0),
            ((_SPEC, ("param_set", 1)), 6.0),
        ]

    def test_a_group_without_the_axis_is_its_own_group(self, two_param_set_env):
        stage = SummingStage()

        reduced = reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0, (("spec", 1),): 5.0},
            two_param_set_env,
            None,
            frozenset(),
        )

        assert reduced == {(_SPEC,): 1.0, (("spec", 1),): 5.0}
        assert [results for results, _, _ in stage.calls] == [{0: 1.0}, {None: 5.0}]

    @pytest.mark.parametrize("preserved", [False, True], ids=["no-reduce", "preserved"])
    def test_passed_through_values_move_foreign_labels_last(
        self, two_param_set_env, preserved
    ):
        stage = SummingStage() if preserved else AxisStage()
        if preserved:
            two_param_set_env.axes_to_preserve = ("x",)

        reduced = reduce_table(
            stage,
            {(_SPEC, ("param_set", 1), ("x", 0)): "kept"},
            two_param_set_env,
            None,
            {"param_set"},
        )

        assert reduced == {(_SPEC, ("x", 0), ("param_set", 1)): "kept"}
        if preserved:
            assert stage.calls == []

    def test_no_values_reduce_to_nothing(self, two_param_set_env):
        assert (
            reduce_table(SummingStage(), {}, two_param_set_env, None, frozenset()) == {}
        )


@pytest.mark.parametrize("n_axes", [2, 8], ids=["dense", "overflowing-range"])
def test_group_rows_groups_rows_sharing_every_column(n_axes):
    """Rows with 300 values on each of ``n_axes`` axes: eight of them overflow the
    int64 an encoded row fits in."""
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 300, size=(1500, n_axes))
    keys = [tuple((f"a{j}", int(v)) for j, v in enumerate(row)) for row in rows]
    keys += keys[:400]
    first_seen: dict[tuple, int] = {}
    expected = [first_seen.setdefault(key, len(first_seen)) for key in keys]

    group_ids, first_rows = _group_rows(
        list(_build_coordinates(keys)[0].values()), len(keys)
    )

    assert group_ids.tolist() == expected
    assert [keys[row] for row in first_rows] == list(first_seen)


_POINT_ROWS = {(("param_set", point),): [float(point)] for point in range(4)}


def test_points_are_gathered_under_the_set_they_moved_from():
    centre, numbers = gather_points(_POINT_ROWS, 2)

    assert list(centre) == [(("param_set", 0),), (("param_set", 2),)]
    np.testing.assert_array_equal(numbers, [[0.0, 2.0], [1.0, 3.0]])


def test_a_set_missing_a_point_is_refused():
    rows = {key: v for key, v in _POINT_ROWS.items() if key != (("param_set", 3),)}

    with pytest.raises(ContractViolation, match=exact_match(DROPPED_RESULT_MESSAGE)):
        gather_points(rows, 2)
