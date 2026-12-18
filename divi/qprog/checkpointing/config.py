# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""User-facing checkpointing configuration."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Self


@dataclass(frozen=True)
class CheckpointConfig:
    """Configuration for checkpointing during optimisation.

    Attributes:
        checkpoint_dir: Directory path for saving checkpoints.
            - If None: No checkpointing.
            - If a path (``Path`` or ``str``): Uses that directory.
        checkpoint_interval: Save a checkpoint every N iterations (N ≥ 1).
            Defaults to 1, every iteration.
        keep_last_n: Keep the newest N complete checkpoints per checkpoint
            folder (N ≥ 1). Defaults to None, which keeps every checkpoint.
            Pruning failures are only logged.

    Raises:
        ValueError: If ``checkpoint_interval`` or ``keep_last_n`` is below 1.
    """

    checkpoint_dir: Path | None = None
    checkpoint_interval: int = 1
    keep_last_n: int | None = None

    def __post_init__(self) -> None:
        if self.checkpoint_dir is not None:
            object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))
        if self.checkpoint_interval < 1:
            raise ValueError(
                f"checkpoint_interval must be positive; got {self.checkpoint_interval}."
            )
        if self.keep_last_n is not None and self.keep_last_n < 1:
            raise ValueError(f"keep_last_n must be positive; got {self.keep_last_n}.")

    @classmethod
    def with_timestamped_dir(
        cls, checkpoint_interval: int = 1, keep_last_n: int | None = None
    ) -> Self:
        """Create CheckpointConfig with auto-generated directory name.

        The directory is relative to the current working directory.

        Args:
            checkpoint_interval (int): Save a checkpoint every N iterations.
                Defaults to 1, every iteration.
            keep_last_n (int | None): Keep the newest N complete checkpoints
                per checkpoint folder. Defaults to None, keeping all.

        Returns:
            CheckpointConfig: A new CheckpointConfig with auto-generated directory.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        generated_dir = Path(f"checkpoint_{timestamp}")
        return cls(
            checkpoint_dir=generated_dir,
            checkpoint_interval=checkpoint_interval,
            keep_last_n=keep_last_n,
        )

    def _should_checkpoint(self, iteration: int) -> bool:
        """Whether checkpointing is enabled and due at ``iteration``."""
        return (
            self.checkpoint_dir is not None
            and iteration % self.checkpoint_interval == 0
        )
