# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from functools import cached_property
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import QoroService
from divi.backends.characterization import (
    CharacterizationOptions,
    CharacterizationResult,
    characterize_and_validate,
)
from divi.circuits import MetaCircuit
from divi.hamiltonians import x_mixer
from divi.hamiltonians._term_ops import (
    ObservableLike,
    _spo_to_qiskit_basis_gates,
    _spo_wires,
    compute_cost_scale,
    to_spo,
)
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    TrotterizationResult,
    TrotterizationStrategy,
    TrotterSpec,
)
from divi.pipeline import Stage
from divi.pipeline.stages import TrotterSpecStage
from divi.qprog import ParameterSpace, VariationalQuantumAlgorithm
from divi.qprog._program_checkpoint import _to_jsonable, require_state_keys
from divi.qprog.initial_states import InitialState
from divi.qprog.mixins import SolutionEntry, SolutionSamplingMixin
from divi.qprog.problems import QAOAProblem
from divi.reporting._events import ShowEvent
from divi.reporting._session import run_in_scope

logger = logging.getLogger(__name__)

#: Typical optimal cost angle in the units of ``compute_cost_scale``.
_TYPICAL_SCALED_COST_ANGLE = 0.5
#: Width of the random cost-angle draw in a scaled program without a known period.
_SCALED_COST_ANGLE_DRAW_WIDTH = 2.0
#: Draw width over expected optimum at which QAOA warns.
_MAX_DRAW_TO_OPTIMUM_RATIO = 100.0


def _pick_characterized_layers(result: CharacterizationResult) -> int:
    """The layer count recommended for sampling, else for the lowest energy."""
    layers = result.recommended_layers_for_sampling or result.recommended_layers
    if layers is None or result.qaoa_initial_params(layers, cost_scale=1.0) is None:
        raise ValueError("The characterisation report recommends no depth with angles.")
    return layers


class QAOA(SolutionSamplingMixin, VariationalQuantumAlgorithm):
    """Quantum Approximate Optimisation Algorithm (QAOA) implementation.

    QAOA is a hybrid quantum-classical algorithm designed to solve combinatorial
    optimisation problems. It alternates between applying a cost Hamiltonian
    (encoding the problem) and a mixer Hamiltonian (enabling exploration).

    The problem is provided as a :class:`~divi.qprog.problems.QAOAProblem` instance that supplies the
    cost Hamiltonian, mixer Hamiltonian, initial state and decode function.

    **Warm-starting via** ``run(initial_params=...)``: each parameter set is a
    flat row of length ``2 * n_layers``, ordered **per layer, cost angle then
    mixer angle**: ``[γ_0, β_0, γ_1, β_1, ..., γ_{p-1}, β_{p-1}]`` (``γ`` drives
    the cost layer, ``β`` the mixer). Shape is ``(n_param_sets, 2 * n_layers)``;
    a single set may be passed as a 1-D array of length ``2 * n_layers``. Only
    the shape is validated, so match this layout exactly.

    **Cost angle units:** the cost layer applies ``exp(-i · γ / cost_scale · H)``,
    so an angle on ``H`` itself, such as a characterisation report's, is
    multiplied by :attr:`cost_scale` before use. Losses stay in the problem's
    units.
    """

    def __init__(
        self,
        problem: QAOAProblem,
        *,
        initial_state: InitialState | None = None,
        trotterization_strategy: TrotterizationStrategy | None = None,
        max_iterations: int = 10,
        n_layers: int = 1,
        cost_scale_fn: Callable[[SparsePauliOp], float] | None = None,
        **kwargs,
    ):
        """Initialise the QAOA algorithm.

        Args:
            problem: A :class:`~divi.qprog.problems.QAOAProblem` instance that provides cost/mixer
                Hamiltonians, decode function, and recommended initial state.
            initial_state: Override the problem's recommended initial state.
                If ``None``, uses ``problem.recommended_initial_state``.
            trotterization_strategy: Strategy for Hamiltonian evolution.
                Defaults to :class:`~divi.hamiltonians.trotterization.ExactTrotterization`.
            max_iterations: Maximum number of optimisation iterations.
                Defaults to 10.
            n_layers: Number of QAOA layers (circuit depth). Defaults to 1.
            cost_scale_fn: Deterministic map from the cost Hamiltonian to
                :attr:`~divi.qprog.algorithms.QAOA.cost_scale`.
                :func:`~divi.hamiltonians.compute_cost_scale` makes ``γ``
                independent of the units of the coefficients. With a scale
                function, random starting ``γ`` are drawn near the expected
                optimum unless ``γ`` has a known period. ``None`` keeps the
                scale at ``1``.
            **kwargs: Passed to :class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`,
                including ``optimizer`` and ``backend``.

        Raises:
            TypeError: If ``cost_scale_fn`` is not callable.
            ValueError: If it returns a scale that is not positive and finite.
        """
        if cost_scale_fn is not None and not callable(cost_scale_fn):
            raise TypeError(
                f"cost_scale_fn must be callable, got {type(cost_scale_fn).__name__}."
            )
        self._cost_scale_fn = cost_scale_fn
        super().__init__(**kwargs)

        self.characterization: CharacterizationResult | None = None
        """The result of :meth:`characterize`, or ``None``."""
        self.problem = problem
        cost_hamiltonian = to_spo(problem.cost_hamiltonian)
        self._decode_solution_fn = problem.decode_fn
        self.initial_state = initial_state
        self.problem_metadata = getattr(problem, "metadata", {})

        # Canonical wire mapping aligned with the cost SPO; problems may
        # surface domain-level labels (e.g. graph node names) via
        # ``wire_labels``, otherwise we fall back to dense qubit indices.
        self._circuit_wires = tuple(problem.wire_labels or _spo_wires(cost_hamiltonian))
        self.n_qubits = len(self._circuit_wires)

        self.cost_hamiltonian = cost_hamiltonian
        self._mixer_override: SparsePauliOp | None = None
        if not problem._applies_mixer_as_gates:
            self._check_width("mixer_hamiltonian", to_spo(problem.mixer_hamiltonian))

        # Algorithm parameters
        self.n_layers = n_layers
        self.max_iterations = max_iterations
        self.current_iteration = 0
        self.trotterization_strategy = trotterization_strategy
        self.cost_scale  # Validates the scale at construction.

    @cached_property
    def _trotter_spec(self) -> TrotterSpec:
        """The spec the cost pipeline trotterizes, built once per cost Hamiltonian."""
        return TrotterSpec(self.cost_hamiltonian)

    @cached_property
    def cost_scale(self) -> float:
        """Divisor of the cost angle in the circuit.

        ``cost_scale_fn`` of the cost Hamiltonian after any
        :class:`~divi.hamiltonians.trotterization.ExactTrotterization` truncation,
        else ``1``; recomputed when the Hamiltonian or strategy changes.

        Raises:
            ValueError: If the scale is not positive and finite.
        """
        if self._cost_scale_fn is None:
            return 1.0
        scale = float(self._cost_scale_fn(self._cost_layer_hamiltonian))
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError(f"cost_scale must be positive and finite, got {scale}.")
        return scale

    @cached_property
    def _cost_layer_hamiltonian(self) -> SparsePauliOp:
        """The Hamiltonian the cost layer applies."""
        if isinstance(self.trotterization_strategy, ExactTrotterization):
            return self.trotterization_strategy.process_hamiltonian(
                self._trotter_spec
            ).effective_hamiltonian
        return self.cost_hamiltonian

    def _drop_built_circuits(self) -> None:
        super()._drop_built_circuits()
        self.__dict__.pop("_trotter_spec", None)
        self.__dict__.pop("_cost_layer_hamiltonian", None)
        self.__dict__.pop("cost_scale", None)

    @property
    def mixer_hamiltonian(self) -> SparsePauliOp:
        """The mixer Hamiltonian, the problem's unless one was assigned.

        An assigned Hamiltonian is validated, coerced to ``SparsePauliOp`` and
        replaces the problem's mixer layer, gate-level mixers included.
        """
        if self._mixer_override is not None:
            return self._mixer_override
        return to_spo(self.problem.mixer_hamiltonian)

    @mixer_hamiltonian.setter
    def mixer_hamiltonian(self, hamiltonian: ObservableLike) -> None:
        self._mixer_override = self._check_width(
            "mixer_hamiltonian", to_spo(hamiltonian)
        )
        self._drop_built_circuits()

    @property
    def n_layers(self) -> int:
        """Number of QAOA layers; assigning it rebuilds the layer parameters."""
        return self._n_layers

    @n_layers.setter
    def n_layers(self, n_layers: int) -> None:
        self._n_layers = n_layers
        gammas = ParameterVector("γ", n_layers)
        betas = ParameterVector("β", n_layers)
        self._params = np.array([[g, b] for g, b in zip(gammas, betas)], dtype=object)
        self._drop_built_circuits()

    @property
    def initial_state(self) -> InitialState:
        """Initial state; ``None`` selects the problem's recommended one."""
        return self._initial_state

    @initial_state.setter
    def initial_state(self, state: InitialState | None) -> None:
        if state is None:
            state = self.problem.recommended_initial_state
        elif not isinstance(state, InitialState):
            raise TypeError(
                f"initial_state must be an InitialState instance or None, "
                f"got {type(state).__name__}"
            )
        self._initial_state = state
        self._drop_built_circuits()

    @property
    def trotterization_strategy(self) -> TrotterizationStrategy:
        """Trotterization strategy; ``None`` selects exact trotterization."""
        return self._trotterization_strategy

    @trotterization_strategy.setter
    def trotterization_strategy(self, strategy: TrotterizationStrategy | None) -> None:
        self._trotterization_strategy = (
            ExactTrotterization() if strategy is None else strategy
        )
        self._drop_built_circuits()

    @property
    def n_params_per_layer(self) -> int:
        """Two parameters per QAOA layer, one cost angle and one mixer angle."""
        return 2

    def _build_parameter_space(self) -> ParameterSpace:
        """The circuit's derived frequencies, with the problem's mixer
        declaration if any; cost angles are unknown under non-exact
        trotterization."""
        frequencies = list(super()._build_parameter_space().frequencies)
        if not isinstance(self.trotterization_strategy, ExactTrotterization):
            frequencies[0::2] = [None] * self.n_layers
        mixer = (
            self.problem.mixer_parameter_frequency()
            if self._mixer_override is None
            else None
        )
        if mixer is not None:
            frequencies[1::2] = [mixer] * self.n_layers
        return ParameterSpace(tuple(frequencies))

    def _spec_stage(self) -> Stage:
        # QAOA trotterizes the cost Hamiltonian into the ansatz: seeded with
        # the Hamiltonian, not a pre-built MetaCircuit.
        return TrotterSpecStage(
            trotterization_strategy=self.trotterization_strategy,
            meta_circuit_factory=self._build_meta_circuit,
        )

    def _build_meta_circuit(
        self, result: TrotterizationResult, ham_id: int
    ) -> MetaCircuit:
        """The QAOA circuit measuring one trotterization result's effective
        Hamiltonian."""
        spo = result.effective_hamiltonian
        dag = circuit_to_dag(self._build_qaoa_qiskit_circuit(spo))
        return MetaCircuit(
            circuit_bodies=(((), dag),),
            parameters=tuple(self._params.flatten()),
            observable=spo,
            precision=self._precision,
        )

    def _initial_spec(self) -> TrotterSpec:
        return self._trotter_spec

    def characterize(
        self,
        service: QoroService,
        reference_states: Sequence[str],
        *,
        options: CharacterizationOptions | None = None,
    ) -> CharacterizationResult:
        """Characterise the problem and start from the recommended depth and angles.

        Args and the result are those of
        :func:`~divi.backends.characterization.characterize_and_validate`; the
        result is also stored as ``characterization``.

        Raises:
            RuntimeError: If the program has already been trained.
            ValueError: If the mixer is not the X mixer, or the report has no
                depth or angles.
        """
        if len(self._best_params) or self.optimizer.has_resume_state:
            raise RuntimeError("characterize() must run before the program is trained.")
        self._require_x_mixer()
        result = characterize_and_validate(
            self.problem, reference_states, service=service, options=options
        )
        self.n_layers = _pick_characterized_layers(result)
        self.characterization = result
        return result

    def _require_x_mixer(self) -> None:
        """Raise unless the mixer is the X mixer the service characterises."""
        gate_mixer = (
            self._mixer_override is None and self.problem._applies_mixer_as_gates
        )
        if gate_mixer or not self.mixer_hamiltonian.equiv(x_mixer(self.n_qubits)):
            raise ValueError(
                "Characterisation models the X mixer; this program uses another."
            )

    def _compute_cost_angle_draw_width(self) -> float | None:
        """Width of the random cost-angle draw, ``None`` when it spans γ's period."""
        space = self.parameter_space
        if space.periods[0] <= space.search_widths[0]:
            return None
        if self._cost_scale_fn is not None:
            return _SCALED_COST_ANGLE_DRAW_WIDTH
        return float(space.search_widths[0])

    def _build_cost_angle_reach_message(self, reach: float) -> str | None:
        """Why random cost angles in ``[0, reach]`` miss the expected optimum."""
        optimum = (
            _TYPICAL_SCALED_COST_ANGLE
            * self.cost_scale
            / compute_cost_scale(self._cost_layer_hamiltonian)
        )
        if optimum > reach:
            where = "beyond"
        elif reach >= _MAX_DRAW_TO_OPTIMUM_RATIO * optimum:
            where = "far below"
        else:
            return None
        hint = (
            "pass cost_scale_fn=compute_cost_scale (from divi.hamiltonians) to "
            "scale it to order one"
            if self._cost_scale_fn is None
            else "change cost_scale_fn to scale it to order one"
        )
        return (
            f"QAOA's optimal cost angle is expected near {optimum:.3g}, {where} "
            f"the random starting angles, which span 0 to {reach:.3g}; {hint}."
        )

    def _initialize_param_sets(self) -> npt.NDArray[np.float64]:
        if (
            self.characterization is not None
            and (
                angles := self.characterization.qaoa_initial_params(
                    self.n_layers, cost_scale=self.cost_scale
                )
            )
            is not None
        ):
            return self.parameter_space.build_population(
                angles, self.optimizer.n_param_sets, self._rng
            )
        param_sets = super()._initialize_param_sets()
        reach = self._compute_cost_angle_draw_width()
        if reach is None:
            return param_sets
        if message := self._build_cost_angle_reach_message(reach):
            warnings.warn(
                message, UserWarning, stacklevel=find_outside_divi_stacklevel()
            )
        param_sets[:, 0::2] *= reach / self.parameter_space.search_widths[0::2]
        return param_sets

    def _save_subclass_state(self) -> dict[str, Any]:
        """Save QAOA-specific runtime state."""
        state = {
            **super()._save_subclass_state(),
            "problem_metadata": _to_jsonable(self.problem_metadata),
            "cost_scale": self.cost_scale,
        }
        if self.characterization is not None:
            state["characterization"] = asdict(self.characterization)
        return state

    def _load_subclass_state(self, state: Mapping[str, Any]) -> None:
        """Load QAOA-specific state.

        Raises:
            CheckpointCorruptedError: If a required state key is missing.
            ValueError: If the checkpoint was written under another cost scale.
        """
        super()._load_subclass_state(state)
        require_state_keys(state, "problem_metadata", "cost_scale")

        if not math.isclose(state["cost_scale"], self.cost_scale, rel_tol=1e-9):
            raise ValueError(
                f"The checkpoint was written with cost_scale {state['cost_scale']:.6g}, "
                f"but this program's is {self.cost_scale:.6g}; pass the checkpointed "
                "run's cost_scale_fn."
            )
        self.problem_metadata = state["problem_metadata"]
        if "characterization" in state:
            self.characterization = CharacterizationResult(**state["characterization"])
            self.n_layers = _pick_characterized_layers(self.characterization)

    def _build_qaoa_qiskit_circuit(self, cost_spo: SparsePauliOp) -> QuantumCircuit:
        """Build the QAOA ansatz directly as a qiskit ``QuantumCircuit``.

        Wire labels (which may be graph node strings) are flattened to
        ``range(n_qubits)`` indices via ``_circuit_wires``' positional
        mapping — qubit ``i`` ↔ ``self._circuit_wires[i]``.
        """
        n_qubits = self.n_qubits
        cost_qubits = list(range(n_qubits))
        mixer_qubits = list(range(n_qubits))

        qc = QuantumCircuit(n_qubits)
        qc.compose(self.initial_state.build(self._circuit_wires), inplace=True)

        cost_spo = cost_spo / self.cost_scale
        for layer_params in self._params:
            gamma, beta = layer_params
            _spo_to_qiskit_basis_gates(qc, cost_spo, gamma, cost_qubits)
            if self._mixer_override is None:
                self.problem.apply_mixer(qc, beta, mixer_qubits)
            else:
                _spo_to_qiskit_basis_gates(qc, self._mixer_override, beta, mixer_qubits)

        return qc

    def _create_cost_circuit(self) -> MetaCircuit:
        """Generate the cost MetaCircuit for the QAOA problem.

        Executed circuits come from the cost pipeline's cached spec-stage cohort.
        This template supports callers that inspect ``cost_circuit`` without
        driving a pipeline.
        """
        result = (
            TrotterizationResult(self._cost_layer_hamiltonian)
            if isinstance(self.trotterization_strategy, ExactTrotterization)
            else self.trotterization_strategy.process_hamiltonian(self._trotter_spec)
        )
        return self._build_meta_circuit(result, ham_id=0)

    @run_in_scope("QAOA solution sampling")
    def sample_solution(
        self,
        params: npt.NDArray[np.float64] | None = None,
        **kwargs,
    ) -> Self:
        """Run measurement circuits with the given parameters."""
        self._progress_emitter(
            ShowEvent(self._progress_key, "🏁 Computing Final Solution 🏁")
        )

        super().sample_solution(params, **kwargs)

        self._progress_emitter(
            ShowEvent(self._progress_key, "🏁 Computed Final Solution! 🏁")
        )
        return self

    def _extract_assignments(self, states: list[str]) -> list[str] | None:
        if type(self.problem).extract_assignments is QAOAProblem.extract_assignments:
            return None
        return self.problem.extract_assignments(states)

    def get_top_solutions(
        self,
        n: int | None = 10,
        *,
        min_prob: float = 0.0,
        include_decoded: bool = False,
        feasibility: Literal["ignore", "filter", "repair"] = "ignore",
    ) -> list[SolutionEntry]:
        """Get top-N solutions with optional feasibility filtering and repair.

        Measured bitstrings are reduced to the problem's decision-variable
        assignments (dropping constraint slack and ancilla qubits), and
        bitstrings with the same assignment are merged, summing their
        probabilities, before ``min_prob`` applies. Each entry's ``bitstring``
        is that assignment.

        Args:
            n: Maximum number of solutions to return. ``None`` returns every
                solution that passes ``min_prob``; ``0`` returns an empty list.
                Must be non-negative. Defaults to 10.
            min_prob: Minimum probability threshold. Defaults to 0.0.
            include_decoded: Include decoded representations. Defaults to False.
            feasibility: How to handle infeasible solutions:

                - ``"ignore"`` (default): return every assignment, ranked by
                  probability, with ``energy`` left as ``None``.
                - ``"filter"``: drop infeasible solutions, rank by objective
                  energy.  This implements the **PHQC** (Polynomial-time
                  Hybrid Quantum-Classical) post-processing from
                  `arXiv:2511.14296 <https://arxiv.org/abs/2511.14296>`_
                  (Algorithm 4): every sampled solution is checked for
                  feasibility and scored by ``compute_energy`` (the true
                  objective, not the penalty Hamiltonian), and the feasible
                  ones are returned from lowest energy up.
                - ``"repair"``: repair infeasible solutions via the Problem's
                  ``repair_infeasible_bitstring`` method, improve every
                  solution with the Problem's local search, if it has one,
                  and rank by energy. Repairs that stay infeasible are
                  dropped.

        Returns:
            List of :class:`~divi.qprog.mixins.SolutionEntry`.

        Raises:
            RuntimeError: If nothing has been sampled yet.
            ValueError: If ``n`` is negative, ``min_prob`` is outside
                [0.0, 1.0], or ``feasibility`` is invalid.
        """
        self._check_top_solution_args(n, min_prob, feasibility)
        samples = self._select_solutions(self._single_distribution(), min_prob)
        decode = self._decode_solution_fn if include_decoded else None
        if feasibility == "ignore":
            return self._rank_solutions(samples, n, decode)
        return self.problem._rank_feasible(samples.items(), feasibility, decode, n)
