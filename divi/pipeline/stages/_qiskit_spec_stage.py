# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Spec stage that converts Qiskit QuantumCircuit(s) into a pipeline batch."""

from collections.abc import Mapping, Sequence

from qiskit import QuantumCircuit

from divi.circuits import MetaCircuit, qiskit_to_meta
from divi.pipeline.abc import MetaCircuitBatch, PipelineEnv, StageOutput
from divi.pipeline.stages._circuit_spec_stage import CircuitSpecStage


class QiskitSpecStage(CircuitSpecStage):
    """SpecStage that converts Qiskit QuantumCircuit(s) into MetaCircuit(s).

    Accepts three input shapes:

    - A single ``QuantumCircuit`` → one-element batch
    - A ``Sequence[QuantumCircuit]`` → indexed by position
    - A ``Mapping[str, QuantumCircuit]`` → indexed by key name

    Each circuit is converted by :func:`~divi.circuits.qiskit_to_meta`.
    """

    # pyrefly: ignore[bad-override]
    def expand(
        self,
        batch: QuantumCircuit | Sequence[QuantumCircuit] | Mapping[str, QuantumCircuit],
        env: PipelineEnv,
    ) -> StageOutput[MetaCircuitBatch]:
        """Convert QuantumCircuit(s) to MetaCircuit(s) and build a keyed batch."""
        return super().expand(self._convert(batch), env)

    @staticmethod
    def _convert(
        items: QuantumCircuit | Sequence[QuantumCircuit] | Mapping[str, QuantumCircuit],
    ) -> MetaCircuit | list[MetaCircuit] | dict[str, MetaCircuit]:
        """Dispatch input shape and convert each QuantumCircuit to MetaCircuit."""
        return CircuitSpecStage._convert_by_shape(
            items,
            qiskit_to_meta,
            single_type=QuantumCircuit,
            expected="QiskitSpecStage expects a QuantumCircuit, sequence, or mapping",
        )
