# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for program checkpointing.

The models here own the serialisation schema: ``from_program`` builds a
checkpoint and :meth:`VQACheckpoint.restore` applies one back. Writing and
loading the files lives on the program classes, which hold the program
instance and can coordinate the optimizer.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import (
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from divi.qprog._early_stopping import BUDGET_REASONS, StopReason
from divi.qprog.checkpointing.errors import CheckpointCorruptedError

if TYPE_CHECKING:
    from divi.qprog.quantum_program import QuantumProgram
    from divi.qprog.variational_quantum_algorithm import VariationalQuantumAlgorithm


class ProgramCheckpoint(BaseModel):
    """Metadata shared by program checkpoints."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        from_attributes=True,
        populate_by_name=True,
        ser_json_inf_nan="constants",
    )

    version: Literal["1.0"] = "1.0"
    program_type: str = Field(
        min_length=1, validation_alias=AliasPath("__class__", "__name__")
    )
    total_circuit_count: int = Field(ge=0, validation_alias="_total_circuit_count")
    total_device_shots: int = Field(
        default=0, ge=0, validation_alias="_total_device_shots"
    )
    total_run_time: float = Field(
        ge=0, allow_inf_nan=False, validation_alias="_total_run_time"
    )

    @classmethod
    def from_program(cls, program: "QuantumProgram") -> Self:
        """Build the checkpoint from ``program``'s attributes."""
        return cls.model_validate(program)


def _to_jsonable(value: Any) -> Any:
    """Coerce numpy scalars and arrays, including mapping keys, to plain Python.

    :attr:`SubclassState.data` is untyped, so a subclass storing numpy — a
    problem's ``decode_fn`` may return an array of bits, or a
    ``{variable: numpy scalar}`` mapping — otherwise reaches the JSON
    serialiser as a type it cannot write. Restores as plain Python.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            (key.item() if isinstance(key, np.generic) else key): _to_jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


class SubclassState(BaseModel):
    """Container for subclass-specific state."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    data: dict[str, Any] = Field(default_factory=dict)


def require_state_keys(state: Mapping[str, Any], *keys: str) -> None:
    """Raise :class:`CheckpointCorruptedError` naming the ``keys`` absent from ``state``."""
    missing = [key for key in keys if key not in state]
    if missing:
        raise CheckpointCorruptedError(
            f"Corrupted checkpoint: missing required state keys: {missing}"
        )


class VQACheckpoint(ProgramCheckpoint):
    """State of a variational quantum algorithm as written on completion;
    :class:`VQAIterationCheckpoint` adds the optimizer type."""

    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    # Core Algorithm State (mapped to private attributes)
    current_iteration: int
    max_iterations: int
    losses_history: list[dict[str, float]] = Field(validation_alias="_losses_history")
    param_history: list[list[list[float]]] = Field(validation_alias="_param_history")
    best_loss: float = Field(validation_alias="_best_loss")
    seed: int | None = Field(validation_alias="_seed")
    stop_reason: str | None = Field(
        default=None, validation_alias="_serialized_stop_reason"
    )
    grouping_strategy: str | None = Field(validation_alias="_grouping_strategy")
    shot_distribution: Literal["uniform", "weighted", "weighted_random"] | None = Field(
        default=None, validation_alias="_shot_distribution"
    )

    # Arrays
    best_params: list[float] | None = Field(
        default=None, validation_alias="_best_params"
    )
    final_params: list[float] | None = Field(
        default=None, validation_alias="_final_params"
    )

    # Complex State (mapped to adapter properties on the program)
    rng_state: dict[str, Any] = Field(validation_alias="_serialized_rng_state")
    cost_hamiltonian_fingerprint: str = Field(
        validation_alias="_serialized_cost_hamiltonian_fingerprint"
    )
    ansatz_type: str | None = Field(
        default=None, validation_alias="_serialized_ansatz_type"
    )
    subclass_state: SubclassState = Field(validation_alias="_serialized_subclass_state")

    @model_validator(mode="after")
    def _validate_histories(self) -> Self:
        if len(self.param_history) != len(self.losses_history):
            raise ValueError(
                "param_history and losses_history must hold one entry per iteration."
            )
        return self

    @field_validator("param_history", mode="before")
    @classmethod
    def normalize_param_history(cls, v):
        """Accept nested lists or per-iteration ndarray snapshots from disk or program."""
        if not isinstance(v, list):
            return v
        return [np.asarray(item, dtype=np.float64).tolist() for item in v]

    @field_serializer("best_params", "final_params")
    def serialize_arrays(self, v: npt.NDArray | list | None, _info):
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v

    def restore(self, program: "VariationalQuantumAlgorithm") -> None:
        """Apply this state object back to a program instance.

        Raises:
            ValueError: If the program's cost Hamiltonian, ansatz or parameter
                count differs from the checkpoint's, i.e. it was constructed
                with other arguments than the checkpointed run.
        """
        if (
            self.cost_hamiltonian_fingerprint
            != program._serialized_cost_hamiltonian_fingerprint
        ):
            raise ValueError(
                "The checkpoint was written for a different cost Hamiltonian; "
                "construct the program with the same problem and observable "
                "as the checkpointed run."
            )
        if self.ansatz_type != program._serialized_ansatz_type:
            raise ValueError(
                f"The checkpoint was written with ansatz {self.ansatz_type}, but "
                f"this program uses {program._serialized_ansatz_type}; construct "
                "it with the same ansatz as the checkpointed run."
            )
        # 1. Bulk restore standard attributes
        for name, field in self.__class__.model_fields.items():
            alias = field.validation_alias
            target_attr = alias if isinstance(alias, str) else name

            # Skip adapter properties (they are read-only / calculated)
            if target_attr.startswith("_serialized_"):
                continue

            val = getattr(self, name)

            if target_attr == "_param_history":
                val = [np.asarray(block, dtype=np.float64) for block in val]
            # Handle numpy conversion
            elif "params" in target_attr and val is not None:
                val = np.array(val)

            if hasattr(program, target_attr):
                setattr(program, target_attr, val)

        # 2. Restore complex state
        program._stop_reason = (
            StopReason(self.stop_reason) if self.stop_reason is not None else None
        )

        program._rng.bit_generator.state = self.rng_state

        # Owners refill their results from the subclass state.
        program._results = {}
        program._load_subclass_state(self.subclass_state.data)

        if len(program._best_params) not in (0, program.n_params):
            raise ValueError(
                f"The checkpoint holds {len(program._best_params)} parameters but "
                f"this program has {program.n_params}; construct it with the "
                "same ansatz and n_layers as the checkpointed run."
            )


class VQAIterationCheckpoint(VQACheckpoint):
    """Iteration state for a variational quantum algorithm, with the type of
    the optimizer whose own state file continues training. It never records a
    :class:`~divi.qprog.RunBudget` stop, so a loaded program continues."""

    optimizer_type: str = Field(validation_alias="_serialized_optimizer_type")
    checkpoint_interval: int = Field(default=1, ge=1)
    keep_last_n: int | None = Field(default=None, ge=1)

    @field_validator("stop_reason")
    @classmethod
    def drop_budget_stop_reason(cls, v: str | None) -> str | None:
        return None if v in BUDGET_REASONS else v
