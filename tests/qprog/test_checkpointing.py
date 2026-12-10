# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for checkpointing utilities."""

import os
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import BaseModel

from divi.qprog.checkpointing import (
    CheckpointConfig,
    CheckpointCorruptedError,
    CheckpointNotFoundError,
    cleanup_old_checkpoints,
    get_latest_checkpoint,
    list_checkpoints,
)
from divi.qprog.checkpointing.names import (
    OPTIMIZER_STATE_FILE,
    PROGRAM_STATE_FILE,
    _extract_iteration_from_subdir,
    get_checkpoint_subdir_path,
)
from divi.qprog.checkpointing.read import _locate_checkpoint, load_checkpoint_model
from divi.qprog.checkpointing.write import atomic_write, fsync_directory
from tests._helpers import exact_match


class _SimpleModel(BaseModel):
    x: int


def make_checkpoint(main_dir: Path, iteration: int, complete: bool = True) -> Path:
    """Create a checkpoint subdirectory, with or without both state files."""
    path = main_dir / f"checkpoint_{iteration:03d}"
    path.mkdir(parents=True, exist_ok=True)
    (path / OPTIMIZER_STATE_FILE).write_text("{}")
    if complete:
        (path / PROGRAM_STATE_FILE).write_text("{}")
    return path


class TestNamingUtilities:
    """Tests for checkpoint naming utility functions."""

    @pytest.mark.parametrize(
        "iteration, name",
        [
            (0, "checkpoint_000"),
            (1, "checkpoint_001"),
            (42, "checkpoint_042"),
            (999, "checkpoint_999"),
            (1000, "checkpoint_1000"),
        ],
    )
    def test_get_checkpoint_subdir_path(self, tmp_path, iteration, name):
        assert get_checkpoint_subdir_path(tmp_path, iteration) == tmp_path / name

    def test_extract_iteration_from_subdir(self):
        """Test iteration extraction from subdirectory names."""
        assert _extract_iteration_from_subdir("checkpoint_001") == 1
        assert _extract_iteration_from_subdir("checkpoint_042") == 42
        assert _extract_iteration_from_subdir("checkpoint_000") == 0
        assert _extract_iteration_from_subdir("checkpoint_999") == 999

    def test_extract_iteration_from_subdir_invalid(self):
        """Test iteration extraction with invalid names."""
        assert _extract_iteration_from_subdir("invalid") is None
        assert _extract_iteration_from_subdir("checkpoint_abc") is None
        assert _extract_iteration_from_subdir("checkpoint_") is None
        assert _extract_iteration_from_subdir("") is None
        assert _extract_iteration_from_subdir("checkpoint_001_extra") is None

    @pytest.mark.parametrize(
        "name, expected",
        [("checkpoint_1000000", 1_000_000), ("checkpoint_1000001", None)],
    )
    def test_extract_iteration_caps_the_iteration_number(self, name, expected):
        assert _extract_iteration_from_subdir(name) == expected


class TestLatestCheckpoint:
    """Tests for ``get_latest_checkpoint``."""

    def test_returns_the_highest_iteration(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)
        make_checkpoint(main_dir, 3)
        make_checkpoint(main_dir, 2)
        (main_dir / "other_dir").mkdir()

        assert get_latest_checkpoint(main_dir) == main_dir / "checkpoint_003"

    def test_orders_by_iteration_number(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 999)
        make_checkpoint(main_dir, 1000)

        assert get_latest_checkpoint(main_dir).name == "checkpoint_1000"

    def test_ignores_invalid_names(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)
        (main_dir / "checkpoint_invalid").mkdir()
        make_checkpoint(main_dir, 2)

        assert get_latest_checkpoint(main_dir).name == "checkpoint_002"

    def test_skips_incomplete(self, tmp_path):
        """A checkpoint missing a state file never hides the last complete one."""
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)
        make_checkpoint(main_dir, 2)
        make_checkpoint(main_dir, 3, complete=False)

        assert get_latest_checkpoint(main_dir).name == "checkpoint_002"

    @pytest.mark.parametrize(
        "layout",
        ["empty", "missing", "only_incomplete", "only_other_dirs"],
    )
    def test_finds_nothing(self, tmp_path, layout):
        main_dir = tmp_path / "checkpoints"
        if layout == "empty":
            main_dir.mkdir()
        elif layout == "only_incomplete":
            make_checkpoint(main_dir, 1, complete=False)
        elif layout == "only_other_dirs":
            (main_dir / "other_dir").mkdir(parents=True)
            (main_dir / "checkpoint_005").write_text("a file, not a checkpoint")

        assert get_latest_checkpoint(main_dir) is None


class TestCheckpointConfig:
    """Tests for CheckpointConfig."""

    def test_checkpoint_config_with_timestamped_dir(self):
        """Test auto-generation of checkpoint directory."""
        config = CheckpointConfig.with_timestamped_dir()
        assert config.checkpoint_dir is not None
        assert isinstance(config.checkpoint_dir, Path)
        assert config.checkpoint_dir.name.startswith("checkpoint_")
        assert len(config.checkpoint_dir.name) > len("checkpoint_")
        assert config.checkpoint_interval == 1

        # Test with checkpoint interval
        config_with_interval = CheckpointConfig.with_timestamped_dir(
            checkpoint_interval=5
        )
        assert config_with_interval.checkpoint_dir is not None
        assert config_with_interval.checkpoint_interval == 5

    def test_timestamped_dir_resolves_below_a_second(self, mocker):
        mocker.patch(
            "divi.qprog.checkpointing.config.datetime"
        ).now.return_value = datetime(2026, 9, 30, 12, 0, 0, 123456)

        config = CheckpointConfig.with_timestamped_dir()

        assert config.checkpoint_dir == Path("checkpoint_20260930_120000_123456")

    def test_checkpoint_dir_string_becomes_a_path(self, tmp_path):
        config = CheckpointConfig(checkpoint_dir=str(tmp_path))
        assert config.checkpoint_dir == tmp_path

    @pytest.mark.parametrize("interval", [0, -1])
    def test_non_positive_interval_is_rejected(self, tmp_path, interval):
        with pytest.raises(ValueError, match="checkpoint_interval must be positive"):
            CheckpointConfig(checkpoint_dir=tmp_path, checkpoint_interval=interval)

    def test_non_positive_keep_last_n_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="keep_last_n must be positive"):
            CheckpointConfig(checkpoint_dir=tmp_path, keep_last_n=0)

    def test_timestamped_dir_takes_keep_last_n(self):
        assert CheckpointConfig.with_timestamped_dir(keep_last_n=3).keep_last_n == 3

    @pytest.mark.parametrize(
        "checkpoint_dir, checkpoint_interval, cases",
        [
            (
                None,
                1,
                [(0, False), (1, False), (100, False)],
            ),
            (
                "tmp",
                1,
                [(0, True), (1, True), (2, True), (100, True)],
            ),
            (
                "tmp",
                3,
                [
                    (0, True),
                    (1, False),
                    (2, False),
                    (3, True),
                    (4, False),
                    (5, False),
                    (6, True),
                ],
            ),
        ],
        ids=["disabled", "every_iteration", "with_interval"],
    )
    def test_should_checkpoint(
        self, tmp_path, checkpoint_dir, checkpoint_interval, cases
    ):
        """Table-driven checks for ``CheckpointConfig._should_checkpoint``."""
        if checkpoint_dir == "tmp":
            config = CheckpointConfig(
                checkpoint_dir=tmp_path / "checkpoint",
                checkpoint_interval=checkpoint_interval,
            )
        else:
            config = CheckpointConfig(checkpoint_interval=checkpoint_interval)
        for iteration, expected in cases:
            assert config._should_checkpoint(iteration) is expected


class TestListCheckpoints:
    """Tests for ``list_checkpoints`` and ``cleanup_old_checkpoints``."""

    def test_describes_each_checkpoint_by_iteration(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        for i in [1, 3, 2]:
            make_checkpoint(main_dir, i)
        make_checkpoint(main_dir, 4, complete=False)

        checkpoints = list_checkpoints(main_dir)

        assert [c.iteration for c in checkpoints] == [1, 2, 3, 4]
        assert [c.is_valid for c in checkpoints] == [True, True, True, False]
        assert checkpoints[0].path == main_dir / "checkpoint_001"
        assert isinstance(checkpoints[0].timestamp, datetime)

    def test_size_counts_every_file(self, tmp_path):
        checkpoint_dir = tmp_path / "checkpoints" / "checkpoint_001"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / PROGRAM_STATE_FILE).write_text("x" * 1000)
        (checkpoint_dir / OPTIMIZER_STATE_FILE).write_text("x" * 1000)

        (info,) = list_checkpoints(tmp_path / "checkpoints")

        assert info.size_bytes == 2000

    def test_ignores_entries_without_a_checkpoint_name(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)
        (main_dir / "other_dir").mkdir()
        (main_dir / "checkpoint_invalid").mkdir()
        (main_dir / "checkpoint_002").write_text("a file, not a checkpoint")

        assert [c.iteration for c in list_checkpoints(main_dir)] == [1]

    @pytest.mark.parametrize("layout", ["empty", "missing", "file"])
    def test_lists_nothing(self, tmp_path, layout):
        main_dir = tmp_path / "checkpoints"
        if layout == "empty":
            main_dir.mkdir()
        elif layout == "file":
            main_dir.write_text("not a directory")

        assert list_checkpoints(main_dir) == []

    @pytest.mark.parametrize(
        "keep_last_n, expected",
        [(2, [4, 5]), (1, [5]), (5, [1, 2, 3, 4, 5])],
        ids=["two", "one", "all"],
    )
    def test_cleanup_old_checkpoints(self, tmp_path, keep_last_n, expected):
        """Only the newest ``keep_last_n`` checkpoints survive cleanup."""
        main_dir = tmp_path / "checkpoints"
        for i in range(1, 6):
            make_checkpoint(main_dir, i)

        cleanup_old_checkpoints(main_dir, keep_last_n=keep_last_n)

        assert [c.iteration for c in list_checkpoints(main_dir)] == expected

    @pytest.mark.parametrize(
        "complete_by_iteration, keep_last_n, expected",
        [
            ({1: True, 2: False, 3: True, 4: True}, 2, [3, 4]),
            ({1: True, 2: True, 3: False, 4: False}, 1, [2, 3, 4]),
            ({1: True, 2: False, 3: False}, 1, [1, 2, 3]),
            ({1: False, 2: True, 3: True, 4: False}, 2, [2, 3, 4]),
            ({1: True, 2: True}, 3, [1, 2]),
        ],
        ids=[
            "older_incomplete_removed",
            "newer_incomplete_kept",
            "only_valid_kept",
            "oldest_incomplete_removed_newer_kept",
            "fewer_valid_than_limit",
        ],
    )
    def test_cleanup_counts_only_complete_checkpoints(
        self, tmp_path, complete_by_iteration, keep_last_n, expected
    ):
        main_dir = tmp_path / "checkpoints"
        for iteration, complete in complete_by_iteration.items():
            make_checkpoint(main_dir, iteration, complete=complete)

        cleanup_old_checkpoints(main_dir, keep_last_n=keep_last_n)

        assert [c.iteration for c in list_checkpoints(main_dir)] == expected

    def test_cleanup_of_a_missing_directory_does_nothing(self, tmp_path):
        cleanup_old_checkpoints(tmp_path / "missing", keep_last_n=1)

    def test_cleanup_old_checkpoints_invalid_keep_n(self, tmp_path):
        with pytest.raises(ValueError, match="keep_last_n must be at least 1"):
            cleanup_old_checkpoints(tmp_path, keep_last_n=0)


class TestLocateCheckpoint:
    """Tests for ``_locate_checkpoint``."""

    def test_resolves_latest_when_no_subdirectory(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)
        make_checkpoint(main_dir, 3)
        make_checkpoint(main_dir, 2)

        assert _locate_checkpoint(main_dir).name == "checkpoint_003"

    def test_resolves_specific_subdirectory(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        (main_dir / "checkpoint_001").mkdir(parents=True)
        (main_dir / "checkpoint_002").mkdir()

        assert _locate_checkpoint(main_dir, "checkpoint_001").name == "checkpoint_001"

    def test_accepts_str_main_dir(self, tmp_path):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1)

        assert _locate_checkpoint(str(main_dir)).name == "checkpoint_001"

    @pytest.mark.parametrize(
        "subdirectory, match",
        [
            (None, "No complete checkpoint found in"),
            ("checkpoint_999", "Checkpoint subdirectory not found"),
        ],
        ids=["latest", "explicit"],
    )
    def test_missing_checkpoint_lists_the_checkpoint_directories(
        self, tmp_path, subdirectory, match
    ):
        main_dir = tmp_path / "checkpoints"
        make_checkpoint(main_dir, 1, complete=False)
        (main_dir / "other_dir").mkdir()
        (main_dir / "checkpoint_002").write_text("a file, not a checkpoint")

        with pytest.raises(CheckpointNotFoundError, match=match) as exc_info:
            _locate_checkpoint(main_dir, subdirectory)

        assert exc_info.value.main_dir == main_dir
        assert exc_info.value.available_directories == ["checkpoint_001"]

    def test_missing_main_dir_raises(self, tmp_path):
        with pytest.raises(
            CheckpointNotFoundError, match="No complete checkpoint found"
        ) as exc_info:
            _locate_checkpoint(tmp_path / "does_not_exist")

        assert exc_info.value.available_directories == []


class TestValidationAndAtomicWrite:
    """Tests for atomic_write and load_checkpoint_model."""

    def test_atomic_write_success(self, tmp_path):
        """Atomic write creates the file with correct content."""
        target = tmp_path / "output.json"
        atomic_write(target, '{"key": "value"}')
        assert target.read_text() == '{"key": "value"}'

    def test_atomic_write_syncs_file_and_directory(self, tmp_path, mocker):
        file_sync = mocker.spy(os, "fsync")
        directory_sync = mocker.patch(
            "divi.qprog.checkpointing.write.fsync_directory", wraps=fsync_directory
        )

        atomic_write(tmp_path / "output.json", "{}")

        assert file_sync.call_count == (2 if os.name == "posix" else 1)
        directory_sync.assert_called_once_with(tmp_path)

    def test_atomic_write_cleans_up_temp_on_failure(self, tmp_path, mocker):
        """If rename fails, the temp file must be cleaned up."""
        target = tmp_path / "output.json"
        temp_file = target.with_suffix(".json.tmp")

        mocker.patch.object(Path, "replace", side_effect=PermissionError("denied"))
        with pytest.raises(OSError, match="Failed to write checkpoint file"):
            atomic_write(target, '{"key": "value"}')

        # Temp file should be cleaned up
        assert not temp_file.exists()

    def test_load_checkpoint_model_not_found(self, tmp_path):
        missing = tmp_path / "missing.json"

        with pytest.raises(
            CheckpointNotFoundError,
            match=exact_match(f"Checkpoint file not found: {missing}"),
        ):
            load_checkpoint_model(missing, _SimpleModel)

    def test_load_checkpoint_model_unreadable(self, tmp_path):
        unreadable = tmp_path / "state.json"
        unreadable.mkdir()

        with pytest.raises(
            CheckpointCorruptedError,
            match=exact_match(f"Failed to read checkpoint file: {unreadable}"),
        ):
            load_checkpoint_model(unreadable, _SimpleModel)

    @pytest.mark.parametrize(
        "content",
        ["{invalid json///", '{"y": 1}', '{"x": "not_an_int"}'],
        ids=["invalid-json", "missing-field", "invalid-field"],
    )
    def test_load_checkpoint_model_rejects_corrupted_content(self, tmp_path, content):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(content)

        with pytest.raises(
            CheckpointCorruptedError,
            match=exact_match(f"Failed to validate checkpoint state: {bad_file}"),
        ):
            load_checkpoint_model(bad_file, _SimpleModel)

    def test_load_checkpoint_model_names_the_context(self, tmp_path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{}")

        with pytest.raises(
            CheckpointCorruptedError, match="Failed to validate Program state"
        ):
            load_checkpoint_model(bad_file, _SimpleModel, error_context="Program state")

    def test_load_checkpoint_model_success(self, tmp_path):
        good_file = tmp_path / "good.json"
        good_file.write_text('{"x": 42}')

        assert load_checkpoint_model(good_file, _SimpleModel).x == 42


def test_checkpoint_corrupted_error_attributes():
    """CheckpointCorruptedError stores file_path and details."""
    err = CheckpointCorruptedError(
        "test error", file_path=Path("/tmp/test.json"), details="bad data"
    )
    assert err.file_path == Path("/tmp/test.json")
    assert err.details == "bad data"
    assert str(err) == "test error"
