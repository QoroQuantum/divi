# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised while locating and reading checkpoints."""

from pathlib import Path


class CheckpointError(Exception):
    """Base exception for checkpoint-related errors."""


class CheckpointNotFoundError(CheckpointError):
    """Raised when a checkpoint directory or file is not found.

    Attributes:
        main_dir: The directory that was searched, when known.
        available_directories: Names of the checkpoint subdirectories found
            there.
    """

    def __init__(
        self,
        message: str,
        main_dir: Path | None = None,
        available_directories: list[str] | None = None,
    ):
        super().__init__(message)
        self.main_dir = main_dir
        self.available_directories = available_directories or []


class CheckpointCorruptedError(CheckpointError):
    """Raised when a checkpoint file is corrupted or invalid.

    Attributes:
        file_path: The offending file, when known.
        details: What is wrong with it, when known.
    """

    def __init__(
        self, message: str, file_path: Path | None = None, details: str | None = None
    ):
        super().__init__(message)
        self.file_path = file_path
        self.details = details
