# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Locating, describing and loading checkpoints."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .errors import CheckpointCorruptedError, CheckpointNotFoundError
from .names import (
    OPTIMIZER_STATE_FILE,
    PROGRAM_STATE_FILE,
    _extract_iteration_from_subdir,
)

_Model = TypeVar("_Model", bound=BaseModel)


def load_checkpoint_model(
    path: Path, model_class: type[_Model], error_context: str | None = None
) -> _Model:
    """Load the checkpoint file at ``path`` as a ``model_class`` instance.

    Raises:
        CheckpointNotFoundError: If the file does not exist.
        CheckpointCorruptedError: If the file cannot be read, is not valid
            JSON, or does not match ``model_class``.
    """
    try:
        text = path.read_text()
    except FileNotFoundError as e:
        raise CheckpointNotFoundError(
            f"Checkpoint file not found: {path}", main_dir=path.parent
        ) from e
    except OSError as e:
        raise CheckpointCorruptedError(
            f"Failed to read checkpoint file: {path}", file_path=path, details=str(e)
        ) from e
    try:
        return model_class.model_validate_json(text)
    except ValidationError as e:
        context = f"{error_context} " if error_context else ""
        raise CheckpointCorruptedError(
            f"Failed to validate {context}checkpoint state: {path}",
            file_path=path,
            details=str(e),
        ) from e


def _is_checkpoint_valid(checkpoint_path: Path) -> bool:
    """Whether ``checkpoint_path`` holds both state files."""
    return (checkpoint_path / PROGRAM_STATE_FILE).exists() and (
        checkpoint_path / OPTIMIZER_STATE_FILE
    ).exists()


@dataclass(frozen=True)
class CheckpointInfo:
    """A checkpoint subdirectory.

    Attributes:
        path: Path to the checkpoint subdirectory.
        iteration: Iteration number of this checkpoint.
        is_valid: Whether the checkpoint holds both state files; an interrupted
            write can leave one missing.
    """

    path: Path
    iteration: int
    is_valid: bool

    @property
    def timestamp(self) -> datetime:
        """Modification time of the checkpoint directory."""
        return datetime.fromtimestamp(self.path.stat().st_mtime)

    @property
    def size_bytes(self) -> int:
        """Total size of the checkpoint's files in bytes."""
        return sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())


def list_checkpoints(main_dir: Path | str) -> list[CheckpointInfo]:
    """The checkpoints in ``main_dir``, by iteration; empty if it holds none.

    Args:
        main_dir (Path | str): Main checkpoint directory.

    Returns:
        list[CheckpointInfo]: One entry per checkpoint subdirectory, valid or
            not, sorted by iteration number.
    """
    main_dir = Path(main_dir)
    if not main_dir.is_dir():
        return []
    checkpoints = [
        CheckpointInfo(path, iteration, _is_checkpoint_valid(path))
        for path in main_dir.iterdir()
        if path.is_dir()
        and (iteration := _extract_iteration_from_subdir(path.name)) is not None
    ]
    return sorted(checkpoints, key=lambda info: info.iteration)


def get_latest_checkpoint(main_dir: Path | str) -> Path | None:
    """The latest valid checkpoint in ``main_dir``, or ``None`` if there is none.

    A checkpoint missing a state file, as an interrupted write leaves it, is
    skipped, so it never hides the last good one.

    Args:
        main_dir (Path | str): Main checkpoint directory.

    Returns:
        Path | None: Path to the latest valid checkpoint subdirectory.
    """
    return next(
        (info.path for info in reversed(list_checkpoints(main_dir)) if info.is_valid),
        None,
    )


def _locate_checkpoint(main_dir: Path | str, subdirectory: str | None = None) -> Path:
    """``subdirectory`` of ``main_dir``, or its latest valid checkpoint.

    Raises:
        CheckpointNotFoundError: If there is no such checkpoint; the error lists
            the checkpoint subdirectories present.
    """
    main_path = Path(main_dir)
    if subdirectory is not None:
        path = main_path / subdirectory
        if path.is_dir():
            return path
        message = f"Checkpoint subdirectory not found: {path}"
    else:
        latest = get_latest_checkpoint(main_path)
        if latest is not None:
            return latest
        message = f"No complete checkpoint found in {main_path}"
    raise CheckpointNotFoundError(
        message,
        main_dir=main_path,
        available_directories=[info.path.name for info in list_checkpoints(main_path)],
    )
