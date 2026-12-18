# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Private state models and path helpers for ensemble checkpoints."""

import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from divi.qprog.checkpointing import CheckpointCorruptedError, CheckpointNotFoundError
from divi.qprog.checkpointing.read import load_checkpoint_model

ROUND_PREFIX = "round_"
ROUND_START_FILE = "round_start.json"
ROUND_COMPLETION_FILE = "round_completion.json"
_ROUND_PATTERN = re.compile(r"^round_(\d+)$")


class ProgramRoundRecord(BaseModel):
    """State needed to recover one child after an interrupted round."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    program_id: dict[str, Any]
    program_type: str = Field(min_length=1)
    circuit_count_at_round_start: int = Field(ge=0)
    device_shots_at_round_start: int = Field(default=0, ge=0)
    run_time_at_round_start: float = Field(ge=0, allow_inf_nan=False)


class _RoundCheckpoint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")

    version: Literal["1.0"] = "1.0"
    ensemble_type: str = Field(min_length=1)
    round_index: int = Field(ge=1)
    checkpoint_interval: int = Field(default=1, ge=1)
    keep_last_n: int | None = Field(default=None, ge=1)
    ensemble_state: dict[str, Any]


class RoundStartCheckpoint(_RoundCheckpoint):
    """State saved when a round starts, to recover its programs if it is interrupted."""

    programs: list[ProgramRoundRecord]


class RoundCompletionCheckpoint(_RoundCheckpoint):
    """State saved once a round's reduction succeeds."""

    round_history: list[dict[str, Any]]
    total_circuit_count: int = Field(ge=0)
    total_device_shots: int = Field(default=0, ge=0)
    total_run_time: float = Field(ge=0, allow_inf_nan=False)


def _round_dir(root: Path, round_index: int) -> Path:
    """Return the zero-padded directory for ``round_index``."""
    return root / f"{ROUND_PREFIX}{round_index:03d}"


def _program_checkpoint_path(round_path: Path, slot: int) -> Path:
    return round_path / f"program_{slot:03d}"


def _encode_program_id(value: Any) -> dict[str, Any]:
    """Encode supported hashable program IDs without losing their Python type."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "int", "value": value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("checkpoint program ID floats must be finite")
        return {"kind": "float", "value": value}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [_encode_program_id(item) for item in value],
        }
    raise TypeError(
        "checkpoint program ID must contain only stable scalar or tuple values; "
        f"got {type(value).__name__}"
    )


def _round_index(path: Path) -> int | None:
    match = _ROUND_PATTERN.fullmatch(path.name)
    return int(match.group(1)) if match is not None else None


def _state_artifacts_exist(payload: Any, round_dir: Path) -> bool:
    """Validate artifact references embedded in a workflow-state payload."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "artifact":
                if not isinstance(value, str):
                    return False
                artifact = Path(value)
                if artifact.is_absolute() or ".." in artifact.parts:
                    return False
                if not (round_dir / artifact).is_file():
                    return False
            elif not _state_artifacts_exist(value, round_dir):
                return False
    elif isinstance(payload, list):
        return all(_state_artifacts_exist(value, round_dir) for value in payload)
    return True


def _load_round(path: Path) -> RoundStartCheckpoint | RoundCompletionCheckpoint | None:
    round_index = _round_index(path)
    if round_index is None or not path.is_dir():
        return None

    for filename, model_class, error_context in (
        (ROUND_COMPLETION_FILE, RoundCompletionCheckpoint, "Ensemble state"),
        (ROUND_START_FILE, RoundStartCheckpoint, "Interrupted ensemble round"),
    ):
        checkpoint_path = path / filename
        if not checkpoint_path.is_file():
            continue
        try:
            state = load_checkpoint_model(
                checkpoint_path, model_class, error_context=error_context
            )
        except (CheckpointNotFoundError, CheckpointCorruptedError):
            continue
        if state.round_index == round_index and _state_artifacts_exist(
            state.ensemble_state, path
        ):
            return state

    return None


def _list_round_candidates(
    root: Path | str, subdirectory: str | None = None
) -> list[Path]:
    """Round directories under ``root``, latest first, or just ``subdirectory``."""
    main_dir = Path(root)
    if subdirectory is not None:
        return [main_dir / subdirectory]
    if not main_dir.is_dir():
        return []
    index_by_child = {
        child: index
        for child in main_dir.iterdir()
        if child.is_dir() and (index := _round_index(child)) is not None
    }
    return sorted(index_by_child, key=index_by_child.__getitem__, reverse=True)


def _find_ensemble_checkpoint(
    root: Path | str, subdirectory: str | None = None
) -> RoundStartCheckpoint | RoundCompletionCheckpoint | None:
    """Latest valid round, or the one in ``subdirectory``; ``None`` if absent."""
    return next(
        (
            checkpoint
            for candidate in _list_round_candidates(root, subdirectory)
            if (checkpoint := _load_round(candidate)) is not None
        ),
        None,
    )
