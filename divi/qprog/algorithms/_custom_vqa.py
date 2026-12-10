# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit
from qiskit.converters import dag_to_circuit
from qiskit.quantum_info import SparsePauliOp

from divi._optional import module_if_imported
from divi.circuits import MetaCircuit, qiskit_to_meta
from divi.hamiltonians._mixers import build_single_pauli_label
from divi.hamiltonians._term_ops import ObservableLike
from divi.pipeline.stages import LossReductionFn, SampleLossFn
from divi.qprog import VariationalQuantumAlgorithm
from divi.qprog.mixins import DataBindingMixin

if TYPE_CHECKING:
    from pennylane.tape import QuantumScript
    from pennylane.workflow.qnode import QNode
else:
    QNode = QuantumScript = Any


def _build_z_sum_observable(
    n_qubits: int, measured_wires: Sequence[int]
) -> SparsePauliOp:
    """Sum of ``Z_i`` over the given wires, lifted to an ``n_qubits``-wire SPO."""
    return SparsePauliOp.from_list(
        [
            (build_single_pauli_label(n_qubits, wire, "Z"), 1.0)
            for wire in measured_wires
        ]
    )


class CustomVQA(DataBindingMixin, VariationalQuantumAlgorithm):
    """Custom variational algorithm for a parameterised circuit.

    Wraps a PennyLane ``QuantumScript``, a PennyLane ``QNode``, or a Qiskit
    ``QuantumCircuit`` and optimises its trainable parameters to minimise a
    single expectation-value measurement. A ``QNode`` is converted to a
    ``QuantumScript`` upfront, with its required (no-default) arguments taken
    as the trainable parameters. Qiskit measurements on selected qubits
    convert to a sum-of-Z observable on those wires, unless ``observable`` is
    given. Qiskit ``ParameterExpression`` objects (e.g. ``2 * theta``) are
    preserved natively through the Qiskit DAG.

    Optionally accepts a classical ``feature_batch`` plus ``data`` (a QNode
    argument name, or indices into the circuit's parameter ordering) to
    train in QNN style: the selected parameters are bound from each row
    of the batch via :class:`~divi.pipeline.stages.DataBindingStage`,
    per-sample expectation values are aggregated by ``loss_reduction``,
    and only the remaining parameters are exposed to the optimizer.

    Attributes:
        qscript: The input ``QuantumScript`` or ``QuantumCircuit``.
        param_shape: Shape of a single set of trainable weights.
        n_qubits (int): Number of qubits in the circuit.
        n_layers (int): Layer count (fixed to 1 for this wrapper).
        cost_hamiltonian: Observable being minimised, as a Qiskit
            ``SparsePauliOp``.
        measured_wires: For Qiskit input, the distinct measured qubits, sorted;
            empty when ``observable`` is given or for PennyLane input.
        feature_batch (numpy.ndarray or None): Classical feature batch when
            data binding is active; otherwise ``None``.
        labels (numpy.ndarray or None): Supervised targets of shape
            ``(n_samples,)`` when training a supervised loss; otherwise
            ``None``.
        loss_reduction: User-facing aggregation across samples when data
            binding is active; ignored otherwise.
        optimizer: Classical optimizer for parameter updates.
        max_iterations (int): Maximum number of optimisation iterations.
        current_iteration (int): Current optimisation iteration.
    """

    def __init__(
        self,
        qscript: QuantumScript | QNode | QuantumCircuit,
        *,
        observable: ObservableLike | None = None,
        param_shape: tuple[int, ...] | int | npt.NDArray[np.integer] | None = None,
        data: str | Sequence[int] | npt.NDArray[np.integer] | None = None,
        feature_batch: npt.ArrayLike | None = None,
        arg_shapes: Mapping[str, tuple[int, ...]] | None = None,
        labels: npt.ArrayLike | None = None,
        loss_fn: SampleLossFn = "squared_error",
        loss_reduction: LossReductionFn = "mean",
        max_iterations: int = 10,
        **kwargs,
    ) -> None:
        """Initialise a CustomVQA instance.

        Args:
            qscript: A parameterised ``QuantumScript`` or ``QNode`` with a
                single expectation-value measurement, or a Qiskit
                ``QuantumCircuit`` with computational-basis measurements
                (mapped to a sum-of-Z observable on the measured wires, unless
                ``observable`` is given).
                ``QNode`` inputs are converted to ``QuantumScript`` upfront;
                the stored ``qscript`` attribute then holds the converted
                ``QuantumScript``, not the original ``QNode``. A ``QNode``
                argument with a Python default is treated as a fixed constant
                (not trained), matching PennyLane's trainability semantics.
                Structural values (qubit/layer counts used only for control
                flow, never as gate angles) are neither data nor weights:
                close over them in the enclosing scope or give them a default —
                a no-default structural argument is symbolised like a weight and
                then breaks (e.g. ``range(<symbol>)``). The QNode is traced one
                sample at a time, so index by the structural size
                (``range(n_qubits)``), not the batch dimension
                (``len(inputs[0])``).
            observable: For a ``QuantumCircuit``, the observable to minimise
                over all its qubits, in place of the circuit's measurements.
            param_shape: Shape of a single set of trainable weights; one entry
                may be ``-1`` to infer it. If None, the weights are flat.
            data: The parameters bound from ``feature_batch`` rather than
                optimised: the name of a QNode argument, or indices into the
                circuit's flat parameter ordering (``list(qc.parameters)`` for
                Qiskit input, the trainable-parameter ordering for PennyLane
                input; negative indices count from the end). Inferred from a
                ``@qml.batch_input`` decorator when ``feature_batch`` is given
                and ``data`` is omitted. Without ``feature_batch`` the program
                is built for :meth:`~divi.qprog.mixins.DataBindingMixin.predict` only.
            feature_batch: Classical feature batch of shape
                ``(n_samples, n_data_params)``. Requires ``data``; optional
                for a program used only for :meth:`~divi.qprog.mixins.DataBindingMixin.predict`.
            arg_shapes: For multi-argument or structured-shape **QNode**
                inputs (e.g. ``circuit(inputs, weights)`` with
                ``StronglyEntanglingLayers``), maps each array argument's name
                to its shape so the QNode can be traced symbolically. The data
                argument's shape is filled in automatically from
                ``feature_batch``; without one it must be given here. Only
                valid for QNode inputs.
            labels: Optional supervised targets of shape ``(n_samples,)``,
                aligned with ``feature_batch``'s rows. When given (data binding
                must be active), each sample's prediction (the observable's
                expectation value) is compared to its label via ``loss_fn``
                before ``loss_reduction`` aggregates — turning the unsupervised
                objective into a supervised training loss. ``None`` (default)
                keeps the unsupervised behaviour.
            loss_fn: Per-sample supervised loss ``(prediction, label) ->
                float``, used only when ``labels`` is given. ``"squared_error"``
                (default) with the default ``"mean"`` reduction yields
                mean-squared error; pass a callable for a custom loss. A custom
                callable must return a finite value — a NaN/Inf loss propagates
                to the optimizer with no diagnostic.
            loss_reduction: How to aggregate the per-sample values (expectation
                values when unsupervised, or per-sample losses when ``labels``
                is set) into the scalar loss the optimizer sees. ``"mean"``
                (default), ``"sum"``, or a callable ``(n_samples,) -> float``.
                Ignored without data binding.
            max_iterations: Maximum number of optimisation iterations.
            **kwargs: Additional keyword arguments passed to the parent
                class, including backend and optimizer.

        Raises:
            TypeError: If ``qscript`` is not a supported type, or a ``data``
                index or ``param_shape`` entry is not an integer.
            IndexError: If a ``data`` index is out of range.
            ValueError: If the input has an invalid measurement or no trainable
                weights, the data-binding arguments are inconsistent,
                ``param_shape`` does not fit the weights, or ``observable`` is
                given with a non-Qiskit input or a different qubit count.
        """
        super().__init__(**kwargs)

        is_circuit = isinstance(qscript, QuantumCircuit)
        if is_circuit:
            is_qnode = False
            is_quantum_script = False
        else:
            qp = module_if_imported("pennylane")
            is_qnode = qp is not None and isinstance(qscript, qp.QNode)
            is_quantum_script = qp is not None and isinstance(
                qscript, qp.tape.QuantumScript
            )
        if (arg_shapes is not None or isinstance(data, str)) and not is_qnode:
            raise ValueError(
                "arg_shapes and a data argument name are only valid for QNode inputs."
            )
        if observable is not None and not is_circuit:
            raise ValueError("observable is only valid for QuantumCircuit inputs.")

        if is_qnode:
            from divi.circuits._pennylane import _qnode_to_symbolic_qscript

            qnode = cast(QNode, qscript)
            n_features = (
                np.atleast_2d(np.asarray(feature_batch)).shape[1]
                if feature_batch is not None and (data is None or isinstance(data, str))
                else None
            )
            if data is None:
                data = self._infer_data_from_batch_input(qnode, arg_shapes, n_features)

            sig_args = list(inspect.signature(qnode.func).parameters)
            unknown = set(arg_shapes or {}) - set(sig_args)
            if unknown:
                raise ValueError(
                    f"arg_shapes names {sorted(unknown)} that are not QNode "
                    f"arguments; expected a subset of {sig_args}."
                )
            shapes = dict(arg_shapes or {})
            if isinstance(data, str):
                if data not in sig_args:
                    raise ValueError(
                        f"data {data!r} is not a QNode argument; expected one "
                        f"of {sig_args}."
                    )
                if data not in shapes:
                    if n_features is None:
                        raise ValueError(
                            f"A data argument without feature_batch requires "
                            f"arg_shapes[{data!r}]."
                        )
                    shapes[data] = (n_features,)
            qscript = _qnode_to_symbolic_qscript(qnode, arg_shapes=shapes or None)
            is_quantum_script = True

        self.qscript = qscript
        self.n_layers = 1
        self.max_iterations = max_iterations
        self.current_iteration = 0
        self.measured_wires: tuple[int, ...] = ()

        if is_circuit:
            base_params = self._prepare_qiskit_input(
                cast(QuantumCircuit, qscript), observable
            )
        elif is_quantum_script:
            base_params = self._prepare_pennylane_input(cast(QuantumScript, qscript))
        else:
            raise TypeError(
                "qscript must be a PennyLane QuantumScript, PennyLane "
                "QNode, or a Qiskit QuantumCircuit."
            )
        self._base_params = base_params

        if isinstance(data, str):
            from divi.circuits._pennylane import _symbol_arg_name

            name = data
            data = [
                i for i, p in enumerate(base_params) if _symbol_arg_name(str(p)) == name
            ]
            if not data:
                raise ValueError(
                    f"data argument {name!r} contributed no trainable parameters; "
                    f"check the argument name and arg_shapes."
                )

        self._configure_data_binding(
            data=data,
            feature_batch=feature_batch,
            loss_reduction=loss_reduction,
            param_shape=param_shape,
            labels=labels,
            loss_fn=loss_fn,
        )
        self._warn_if_loss_fn_ignored(labels, loss_fn)

    @staticmethod
    def _infer_data_from_batch_input(
        qnode: QNode,
        arg_shapes: Mapping[str, tuple[int, ...]] | None,
        n_features: int | None,
    ) -> str | None:
        """Read the data axis from a ``@qml.batch_input`` decorator, if present.

        ``argnum`` indexes gate parameters, so the argument feeding them is found
        by tracing the QNode with each candidate argument shaped like one
        ``feature_batch`` row of ``n_features`` values. Returns ``None`` when
        the QNode has no batch_input transform. Raises if the batched
        parameters come from more than one argument, since a single data axis
        is supported.
        """
        from divi.circuits._pennylane import (
            _batch_input_argnums,
            _gate_parameter_arg_names,
        )

        argnums = _batch_input_argnums(qnode)
        if not argnums:
            return None
        if n_features is None:
            raise ValueError(
                "@qml.batch_input marks a data argument, which requires feature_batch."
            )
        candidates = [
            name
            for name, p in inspect.signature(qnode.func).parameters.items()
            if p.default is inspect.Parameter.empty
        ]
        mixed: set[str] = set()
        for candidate in candidates:
            shapes = {candidate: (n_features,), **(arg_shapes or {})}
            names = _gate_parameter_arg_names(qnode, argnums, shapes)
            if names == {candidate}:
                return candidate
            if names is not None and len(names) > 1:
                mixed = names
        if mixed:
            raise ValueError(
                f"@qml.batch_input marks gate parameters from multiple "
                f"arguments {sorted(mixed)}; pass data explicitly (one "
                f"data axis is supported)."
            )
        raise ValueError(
            f"Could not trace which argument @qml.batch_input(argnum={argnums}) "
            "batches; pass data explicitly."
        )

    @property
    def n_params_per_layer(self) -> int:
        return math.prod(self._param_shape)

    @property
    def param_shape(self) -> tuple[int, ...]:
        """Shape of a single set of trainable weights."""
        return self._param_shape

    def _prepare_qiskit_input(
        self, qc: QuantumCircuit, observable: ObservableLike | None
    ) -> np.ndarray:
        """Set state for a Qiskit ``QuantumCircuit`` input; return base parameters."""
        self.n_qubits = qc.num_qubits
        if observable is not None:
            self.cost_hamiltonian = observable
        meta = qiskit_to_meta(
            qc,
            precision=self._precision,
            observable=None if observable is None else self.cost_hamiltonian,
        )
        self._composed_dag = meta.circuit_bodies[0][1]
        if observable is None:
            self.measured_wires = tuple(sorted(set(meta.measured_wires)))
            self.cost_hamiltonian = _build_z_sum_observable(
                self.n_qubits, self.measured_wires
            )
        return np.array(meta.parameters, dtype=object)

    def _prepare_pennylane_input(self, qs: QuantumScript) -> np.ndarray:
        """Set state for a PennyLane ``QuantumScript`` input; return base parameters."""
        from divi.circuits._pennylane import (
            _symbolize_trainable_ops,
            _validate_expectation_measurement,
            qscript_to_meta,
        )

        _validate_expectation_measurement(qs, caller="CustomVQA")
        self.n_qubits = qs.num_wires

        meta = qscript_to_meta(_symbolize_trainable_ops(qs), precision=self._precision)
        observable = meta.observable
        if observable is None:
            raise ValueError("Converted QuantumScript has no observable to optimise.")
        self.cost_hamiltonian = observable[0]
        self._composed_circuit = dag_to_circuit(meta.circuit_bodies[0][1])
        return np.array(meta.parameters, dtype=object)

    def _configure_data_binding(
        self,
        *,
        data: Sequence[int] | npt.NDArray[np.integer] | None,
        feature_batch: npt.ArrayLike | None,
        loss_reduction: LossReductionFn,
        param_shape: tuple[int, ...] | int | npt.NDArray[np.integer] | None,
        labels: npt.ArrayLike | None,
        loss_fn: SampleLossFn,
    ) -> None:
        """Split the parameters into data and weights and set the derived state."""
        if data is None and feature_batch is not None:
            raise ValueError("feature_batch requires data.")
        if labels is not None and feature_batch is None:
            raise ValueError(
                "labels require data binding; provide data and feature_batch."
            )

        n_params = len(self._base_params)
        data_positions = [range(n_params)[i] for i in ([] if data is None else data)]
        if len(set(data_positions)) != len(data_positions):
            raise ValueError(
                f"data names a parameter more than once: {data_positions}."
            )
        data_set = set(data_positions)
        weight_positions = [i for i in range(n_params) if i not in data_set]
        if not weight_positions:
            raise ValueError("qscript has no trainable weights for the optimizer.")
        self._param_shape = (
            np.empty(len(weight_positions))
            .reshape(-1 if param_shape is None else param_shape)
            .shape
        )

        if data is None:
            self.loss_reduction = loss_reduction
            return

        self._data_symbols = tuple(self._base_params[i] for i in data_positions)
        self._weight_symbols = tuple(self._base_params[i] for i in weight_positions)
        self._set_loss_reduction(loss_reduction)
        if feature_batch is None:
            return
        self.feature_batch = self._validate_feature_batch(
            feature_batch, len(self._data_symbols)
        )
        self.labels, self._sample_loss_fn = self._resolve_supervision(
            labels, loss_fn, self.feature_batch.shape[0]
        )

    def _create_cost_circuit(self) -> MetaCircuit:
        """Cost MetaCircuit over the circuit's own parameter order."""
        return self._cost_meta_circuit(self._base_params)
