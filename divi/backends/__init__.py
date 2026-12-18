# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from ._backend_properties_conversion import create_backend_from_properties
from ._base import (
    AsyncJobBackend,
    CircuitBatch,
    CircuitRunner,
    ExecutionResult,
    normalise_circuit_batch,
)
from ._config import DeviceConfig, JobConfig
from ._job_status import (
    InsufficientCreditsError,
    JobCancelledError,
    JobErrorCode,
    JobFailedError,
    JobStatus,
    JobTimedOutError,
    QoroJobError,
    UnknownJobStatusError,
)
from ._results_processing import convert_counts_to_probs
from ._systems import QPU, QPUSystem, SimulatorCluster
from .runners import (
    JobType,
    MaestroConfig,
    MaestroSimulator,
    MaxRetriesReachedError,
    QoroService,
    QRMIBackend,
    QRMITaskFailedError,
)

__all__ = [
    "AsyncJobBackend",
    "CircuitBatch",
    "CircuitRunner",
    "DeviceConfig",
    "ExecutionResult",
    "InsufficientCreditsError",
    "JobConfig",
    "JobCancelledError",
    "JobErrorCode",
    "JobFailedError",
    "JobStatus",
    "JobTimedOutError",
    "JobType",
    "MaestroConfig",
    "MaestroSimulator",
    "MaxRetriesReachedError",
    "QPU",
    "QPUSystem",
    "QRMIBackend",
    "QRMITaskFailedError",
    "QiskitSimulator",
    "QoroService",
    "QoroJobError",
    "SimulatorCluster",
    "UnknownJobStatusError",
    "convert_counts_to_probs",
    "create_backend_from_properties",
    "normalise_circuit_batch",
]


def __getattr__(name: str):
    """Resolve :class:`QiskitSimulator` on first access."""
    if name == "QiskitSimulator":
        from .runners import QiskitSimulator

        return QiskitSimulator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
