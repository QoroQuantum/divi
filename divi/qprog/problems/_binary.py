# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Binary optimisation (QUBO / HUBO) problem class for QAOA."""

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from functools import cached_property
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal
from warnings import warn

import dimod
import numpy as np
import numpy.typing as npt
import scipy.sparse as sps
from dimod import BinaryQuadraticModel
from qiskit.quantum_info import SparsePauliOp

from divi._optional import import_optional
from divi._warnings import find_outside_divi_stacklevel
from divi.hamiltonians import (
    BinaryPolynomialProblem,
    CompiledBinaryPolynomial,
    HUBOProblemTypes,
    IsingResult,
    QUBOProblemTypes,
    compile_problem,
    normalize_binary_polynomial_problem,
    qubo_to_ising,
    x_mixer,
)
from divi.hamiltonians._ising import (
    _convert_array_to_bitstrings,
    _convert_bitstrings_to_array,
)
from divi.hamiltonians._polynomial import (
    _binary_polynomial_gradient,
    _evaluate_binary_polynomial,
    _format_term_label,
    _sum_poly_rows_exactly_jit,
    _sum_poly_rows_jit,
)
from divi.hamiltonians._term_ops import _require_qiskit_num_qubits
from divi.qprog.mixins import SolutionEntry

from ._base import QAOAProblem, place_by_coupling
from ._constraints import (
    _TOL,
    LinearConstraint,
    _encode_constraints,
    _LinearForm,
    _Slack,
)
from ._qubo_partitioning_utils import bqm_to_sparse

if TYPE_CHECKING:
    # pyrefly: ignore[missing-import]
    import hybrid


def _hybrid() -> ModuleType:
    return import_optional(
        "hybrid",
        extra="qubo-decompose",
        capability="Partitioning a BinaryOptimizationProblem",
        hint="Plain QUBO/HUBO problems work without it.",
    )


def _merge_substates(_, substates):
    """Merge two hybrid framework substates by stacking their sample sets."""
    a, b = substates
    return a.updated(subsamples=_hybrid().hstack_samplesets(a.subsamples, b.subsamples))


def _sanitize_problem_input(qubo):
    """Normalize a QUBO input to (original, BinaryQuadraticModel) pair."""
    if isinstance(qubo, BinaryQuadraticModel):
        return qubo, qubo

    if isinstance(qubo, np.ndarray) or sps.issparse(qubo):
        x, y = qubo.shape
        if x != y:
            raise ValueError("Only square matrices are supported.")

    if isinstance(qubo, np.ndarray):
        return qubo, dimod.BinaryQuadraticModel(qubo, vartype=dimod.Vartype.BINARY)

    if sps.issparse(qubo):
        coo = sps.coo_matrix(qubo)
        return qubo, dimod.BinaryQuadraticModel(
            {
                (row, col): data
                for row, col, data in zip(
                    coo.row.tolist(), coo.col.tolist(), coo.data.tolist()
                )
            },
            vartype=dimod.Vartype.BINARY,
        )

    if isinstance(qubo, dict):
        linear = {}
        quadratic = {}
        for key, coeff in qubo.items():
            if not isinstance(key, tuple):
                raise ValueError(f"Got an unsupported QUBO input format: {type(qubo)}")
            if len(key) == 1:
                linear[key[0]] = linear.get(key[0], 0.0) + float(coeff)
            elif len(key) == 2:
                u, v = key
                if u == v:
                    linear[u] = linear.get(u, 0.0) + float(coeff)
                else:
                    quadratic[(u, v)] = quadratic.get((u, v), 0.0) + float(coeff)
            else:
                raise ValueError(
                    "Partitioned solving only supports quadratic problems."
                )
        return qubo, dimod.BinaryQuadraticModel(
            linear, quadratic, 0.0, vartype=dimod.Vartype.BINARY
        )

    raise ValueError(f"Got an unsupported QUBO input format: {type(qubo)}")


def _ordered_bqm(bqm, variables):
    """``bqm`` with ``variables`` registered first, in order; absent ones get zero bias."""
    ordered = dimod.BinaryQuadraticModel(dimod.Vartype.BINARY)
    ordered.add_linear_from((v, bqm.linear.get(v, 0.0)) for v in variables)
    ordered.add_quadratic_from(bqm.quadratic)
    ordered.offset = bqm.offset
    return ordered


def _combine_polynomial_terms(cost_canonical, penalty_canonical, penalty_weight: float):
    """Return objective + penalty_weight * penalty in canonical term form.

    Raises:
        ValueError: If a combined coefficient overflows.
    """
    terms = dict(cost_canonical.terms)
    for term_key, coeff in penalty_canonical.terms.items():
        combined = float(terms.get(term_key, 0.0)) + penalty_weight * float(coeff)
        if not math.isfinite(combined):
            raise ValueError(
                "Objective plus penalty_weight * penalty overflows at "
                f"{_format_term_label(term_key)}; reduce penalty_weight or rescale "
                "the coefficients."
            )
        if combined == 0.0:
            terms.pop(term_key, None)
        else:
            terms[term_key] = combined
    return terms


def _induced_sub_qubo(bqm, variables):
    """Sub-QUBO induced on ``variables``, relabeled to local indices ``0..m-1``.

    Keeps the linear biases of ``variables`` and the quadratic biases between them;
    couplings crossing the ``variables`` boundary are dropped.
    """
    local = {v: i for i, v in enumerate(variables)}
    cset = set(variables)
    linear = {local[v]: bqm.linear[v] for v in variables}
    quadratic = {
        (local[u], local[v]): q
        for (u, v), q in bqm.quadratic.items()
        if u in cset and v in cset
    }
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.Vartype.BINARY)


class BinaryOptimizationProblem(QAOAProblem):
    """Generic QUBO or HUBO problem for QAOA.

    Wraps a binary optimisation problem expressed as either a quadratic
    form (QUBO) or higher-order polynomial (HUBO), normalises it to a
    canonical :class:`~divi.hamiltonians.BinaryPolynomialProblem`, and
    exposes the QAOA building blocks: cost Hamiltonian (via Ising
    conversion), standard X-mixer, and ground-state initial
    superposition.

    Accepted inputs (anything :class:`~dimod.binary.BinaryQuadraticModel` or
    :class:`~dimod.higherorder.polynomial.BinaryPolynomial` accepts, plus
    matrices):

    - ``np.ndarray`` / any ``scipy.sparse`` matrix or array — square QUBO matrix.
    - :class:`~dimod.binary.BinaryQuadraticModel` — quadratic form with named
      variables.
    - ``dict`` with tuple keys — HUBO terms, e.g.
      ``{(0,): -1.0, (0, 1, 2): 2.0}``.
    - :class:`~dimod.higherorder.polynomial.BinaryPolynomial` — polynomial of
      arbitrary degree.

    Ising-conversion strategies selected via ``hamiltonian_builder``:

    - ``"native"`` (default): translates each polynomial term into a
      Pauli-Z product. Exact, but high-degree terms produce many-body
      interactions that some simulators handle slowly.
    - ``"quadratized"``: introduces auxiliary qubits and penalty terms
      so every interaction becomes two-body. Penalty magnitude is
      ``quadratization_strength``; ``None`` picks
      ``2 * max(|hubo coeff|)``.

    Optionally accepts a ``dimod.hybrid`` decomposer/composer pair to enable
    partitioned solving via :meth:`decompose`. For structure-aware decomposition of
    QUBOs with community structure, pass
    :class:`~divi.qprog.problems.CommunityDecomposer` as the ``decomposer``.
    Without a decomposer, :meth:`decompose` raises ``ValueError``.

    ``constraints`` (:class:`~divi.qprog.problems.LinearConstraint`) join the
    penalty component. Slack qubits follow the decision variables when those
    have integer labels.
    :meth:`extract_assignments` drops the slack from measured bitstrings;
    :meth:`is_feasible` checks the constraints and the ``penalty`` and
    :meth:`compute_energy` returns the objective alone, both on assignments.
    Constraints cannot be combined with a ``decomposer``.

    Args:
        problem: Objective/cost QUBO matrix, BQM, HUBO dict, or BinaryPolynomial.
        constraints: Optional linear constraints over the problem's variables.
        penalty: Optional penalty-only QUBO/HUBO component. When provided, the
            QAOA problem is the penalised objective
            ``problem + penalty_weight * penalty`` while the objective/penalty
            split remains available for characterisation. Zero where allowed,
            positive elsewhere; :meth:`is_feasible` treats nonzero as a violation.
        penalty_weight: Multiplier applied to ``penalty`` and to the encoded
            ``constraints`` when building the penalised QUBO/HUBO. Defaults to
            ``1.0``.
        hamiltonian_builder: ``"native"`` (default) or ``"quadratized"``.
        quadratization_strength: Penalty strength for the quadratized
            builder. ``None`` (default) auto-picks
            ``2 * max(|hubo coeff|)``. Ignored when
            ``hamiltonian_builder="native"``. The auto default is sized
            against a single worst-case term and may under-penalise dense
            HUBOs where many constraints can be violated simultaneously;
            pass an explicit value (or raise the multiplier on
            :class:`~divi.hamiltonians.QuadratizedIsingConverter`) for
            such instances.
        decomposer: Optional ``hybrid.traits.ProblemDecomposer`` that
            enables :meth:`decompose`.
        composer: Optional ``hybrid.traits.SubsamplesComposer`` for
            recombining sub-solutions; defaults to
            ``hybrid.SplatComposer``.
        local_search: If ``True``, refine each composed candidate to a local
            minimum by greedy single-bit-flip descent against the full QUBO.
            Works with any ``decomposer`` and ``composer``.

    Raises:
        ImportError: If ``decomposer`` is given but the ``qubo-decompose``
            extra is not installed.
        ValueError: If a :class:`~dimod.binary.BinaryQuadraticModel` is not
            ``BINARY``, a constraint is infeasible, its slack range cannot be
            encoded, ``constraints`` is combined with a ``decomposer``, or a
            ``decomposer`` is given for a problem that is not quadratic.

    Examples:
        >>> import numpy as np
        >>> from divi.qprog.problems import BinaryOptimizationProblem
        >>> Q = np.array([[-1.0, 2.0], [0.0, -1.0]])
        >>> problem = BinaryOptimizationProblem(Q)
        >>> problem.cost_hamiltonian  # ready for QAOA
    """

    def __init__(
        self,
        problem: QUBOProblemTypes | HUBOProblemTypes,
        *,
        constraints: Sequence[LinearConstraint] | None = None,
        penalty: QUBOProblemTypes | HUBOProblemTypes | None = None,
        penalty_weight: float = 1.0,
        hamiltonian_builder: Literal["native", "quadratized"] = "native",
        quadratization_strength: float | None = None,
        decomposer: "hybrid.traits.ProblemDecomposer | None" = None,
        composer: "hybrid.traits.SubsamplesComposer | None" = None,
        local_search: bool = False,
    ):
        if constraints and decomposer is not None:
            raise ValueError(
                "constraints cannot be combined with a decomposer: partitioning "
                "would split each constraint's penalty across sub-problems."
            )
        hybrid = _hybrid() if decomposer is not None else None
        if hamiltonian_builder not in ("native", "quadratized"):
            raise ValueError(
                "hamiltonian_builder must be either 'native' or 'quadratized'."
            )
        penalty_weight = float(penalty_weight)
        if not math.isfinite(penalty_weight) or penalty_weight <= 0:
            raise ValueError("penalty_weight must be finite and positive.")
        constraints = tuple(constraints or ())
        for constraint in constraints:
            if not isinstance(constraint, LinearConstraint):
                raise TypeError(
                    "constraints must be LinearConstraint objects, got "
                    f"{type(constraint).__name__}."
                )

        self._objective_problem = problem
        self._objective_canonical_problem = normalize_binary_polynomial_problem(problem)
        self._constraints = constraints
        self._slacks: tuple[_Slack, ...] = ()
        self._constraint_forms: tuple[_LinearForm, ...] = ()
        self._extra_penalty: BinaryPolynomialProblem | None = (
            None if penalty is None else normalize_binary_polynomial_problem(penalty)
        )
        self._extra_penalty_terms: Mapping[tuple, float] = (
            {} if self._extra_penalty is None else self._extra_penalty.terms
        )
        if constraints:
            variables = set(self._objective_canonical_problem.variable_order)
            variables |= {v for term in self._extra_penalty_terms for v in term}
            self._slacks, penalty, self._constraint_forms = _encode_constraints(
                constraints, variables, self._extra_penalty_terms, self._activity_bounds
            )
        self._slack_variables = tuple(
            label for slack in self._slacks for label, _ in slack.terms
        )
        self._penalty_problem = penalty
        self._penalty_canonical_problem = (
            normalize_binary_polynomial_problem(penalty)
            if penalty is not None
            else None
        )
        self._penalty_weight = penalty_weight
        if self._penalty_canonical_problem is None:
            self._raw_problem = problem
            self._canonical_problem = self._objective_canonical_problem
        else:
            self._raw_problem = _combine_polynomial_terms(
                self._objective_canonical_problem,
                self._penalty_canonical_problem,
                penalty_weight,
            )
            # A declared variable keeps its qubit even if its terms cancel.
            declared = (
                *self._objective_canonical_problem.variable_order,
                *self._penalty_canonical_problem.variable_order,
                *(var for constraint in constraints for var in constraint.coefficients),
            )
            for var in declared:
                self._raw_problem.setdefault((var,), 0.0)
            self._canonical_problem = normalize_binary_polynomial_problem(
                self._raw_problem
            )
        slack = set(self._slack_variables)
        self._decision_vars = tuple(
            v for v in self._canonical_problem.variable_order if v not in slack
        )
        self._hamiltonian_builder: Literal["native", "quadratized"] = (
            hamiltonian_builder
        )
        self._quadratization_strength = quadratization_strength
        self._mixer_cache: SparsePauliOp | None = None

        # Decomposition support (optional)
        if local_search and decomposer is None:
            raise ValueError(
                "local_search requires a decomposer; it polishes the aggregated "
                "solution produced during partitioned solving."
            )
        self._decomposer = decomposer
        self._local_search = bool(local_search)
        self._composes_rowwise = False
        if hybrid is not None:
            self._composes_rowwise = composer is None or type(composer) is (
                hybrid.SplatComposer
            )
            # Built now so a problem that cannot be decomposed fails at construction.
            self._bqm
            self._partitioning = hybrid.Unwind(decomposer)
            self._aggregating = hybrid.Reduce(hybrid.Lambda(_merge_substates)) | (
                composer or hybrid.SplatComposer()
            )

        self._variable_maps = {}
        self._bqm_subproblem_states = {}
        self._free_variables: list[int] = []

    def _activity_bounds(
        self, coefficients: Mapping[Hashable, float]
    ) -> tuple[float, float]:
        """Minimum and maximum of ``Σ aᵢxᵢ`` over the assignments the problem allows.

        Sizes constraint slack. Defaults to every binary assignment.
        """
        values = list(coefficients.values())
        lo = math.fsum(v for v in values if v < 0)
        hi = math.fsum(v for v in values if v > 0)
        return lo, hi

    @cached_property
    def _bqm(self) -> BinaryQuadraticModel:
        """The problem as a BQM in canonical variable order.

        Raises:
            ValueError: If the problem is not quadratic.
        """
        _, bqm = _sanitize_problem_input(self._raw_problem)
        return _ordered_bqm(bqm, self._canonical_problem.variable_order)

    @property
    def hamiltonian_builder(self) -> Literal["native", "quadratized"]:
        """Ising-conversion strategy passed at construction."""
        return self._hamiltonian_builder

    @property
    def constraints(self) -> tuple[LinearConstraint, ...]:
        """The linear constraints passed at construction, keyed by the problem's variables."""
        return self._constraints

    def _parse_assignments(self, bitstrings: Sequence[str]) -> npt.NDArray[np.uint8]:
        """``(len(bitstrings), n_decision_vars)`` 0/1 array of assignments."""
        n_vars = len(self._decision_vars)
        wrong = next((b for b in bitstrings if len(b) != n_vars), None)
        if wrong is not None:
            raise ValueError(
                f"Expected an assignment of {n_vars} bits, one per decision "
                f"variable, got {len(wrong)}."
            )
        return _convert_bitstrings_to_array(bitstrings, n_vars)

    @cached_property
    def _decision_columns(self) -> npt.NDArray[np.intp]:
        """Canonical-order position of each decision variable."""
        idx = self._canonical_problem.variable_to_idx
        return np.array([idx[v] for v in self._decision_vars], dtype=np.intp)

    def _project_assignments(self, values: npt.ArrayLike) -> list[str]:
        """Assignments of rows of canonical-order 0/1 variable values."""
        return _convert_array_to_bitstrings(
            np.asarray(values)[:, self._decision_columns]
        )

    def extract_assignments(self, bitstrings: Sequence[str]) -> list[str]:
        """Decision-variable bits of each measured bitstring, without constraint
        slack or quadratization ancilla qubits."""
        return self._project_assignments(self._ising.encoding.decode(bitstrings))

    def _complete_bits(self, assignment: str) -> list[int]:
        """Bits, one per canonical variable, for an assignment with its slack."""
        values: dict[Hashable, int] = dict(
            zip(self._decision_vars, map(int, assignment))
        )
        for slack in self._slacks:
            values.update(slack.bits(values))
        idx = self._canonical_problem.variable_to_idx
        bits = [0] * len(idx)
        for var, value in values.items():
            bits[idx[var]] = value
        return bits

    def is_feasible(self, bitstring: str) -> bool:
        """Whether the assignment satisfies every constraint, before rounding,
        and zeroes the ``penalty``.

        Always ``True`` when the problem has neither ``constraints`` nor ``penalty``.
        """
        if not self._constraints and self._extra_penalty is None:
            return True
        values = self._parse_assignments([bitstring])
        assignment = dict(zip(self._decision_vars, values[0].tolist()))
        if not all(c.is_satisfied(assignment) for c in self._constraints):
            return False
        return bool(self._zeroes_penalty(values)[0])

    def compute_energy(self, bitstring: str) -> float:
        """Objective value of ``bitstring``, excluding penalties and constraints."""
        (energy,) = self._compute_objective_energies([bitstring])
        return energy

    @cached_property
    def _objective_terms(self) -> CompiledBinaryPolynomial:
        """The objective compiled over the decision variables, the columns of
        :meth:`_parse_assignments`."""
        return self._compile_on_decision_columns(self._objective_canonical_problem)

    @cached_property
    def _penalty_terms(self) -> CompiledBinaryPolynomial | None:
        """The ``penalty`` compiled like :attr:`_objective_terms`, or ``None``."""
        if self._extra_penalty is None:
            return None
        return self._compile_on_decision_columns(self._extra_penalty)

    def _compile_on_decision_columns(
        self, problem: BinaryPolynomialProblem
    ) -> CompiledBinaryPolynomial:
        """``problem`` compiled with its variables mapped to decision columns."""
        term_indices, term_offsets, coeffs, constant = compile_problem(problem)
        column = {v: i for i, v in enumerate(self._decision_vars)}
        remap = np.array([column[v] for v in problem.variable_order], dtype=np.int32)
        return remap[term_indices], term_offsets, coeffs, constant

    def _zeroes_penalty(self, values: npt.NDArray) -> npt.NDArray[np.bool_]:
        """Whether each row of assignment ``values`` gives the ``penalty`` the value 0,
        to a tolerance relative to its coefficients.

        Warns when the penalty is negative on a row.
        """
        if self._penalty_terms is None:
            return np.ones(len(values), dtype=bool)
        *_, coeffs, constant = self._penalty_terms
        tol = _TOL * max(float(np.abs(coeffs).sum()) + abs(constant), 1.0)
        penalties = _sum_poly_rows_exactly_jit(values, *self._penalty_terms)
        if np.any(penalties < -tol):
            warn(
                "The penalty is negative on some assignments, so it is not zero "
                "on the ones it allows, and is_feasible accepts only zero. Include "
                "its constant term, e.g. as a dict with a () key or a BQM offset.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return np.abs(penalties) <= tol

    def _compute_objective_energies(
        self, bitstrings: Sequence[str], n: int | None = None
    ) -> list[float]:
        """:meth:`compute_energy` of each bitstring, summed exactly as
        ``math.fsum`` sums the terms.

        With ``n``, only rows that can be among the ``n`` lowest are summed
        exactly; the rest keep an in-order sum, which the rounding-error bound
        keeps above every exactly summed one.
        """
        values = self._parse_assignments(bitstrings)
        if n is None or n >= len(values):
            return _sum_poly_rows_exactly_jit(values, *self._objective_terms).tolist()
        energies = _sum_poly_rows_jit(values, *self._objective_terms)
        if n == 0:
            return energies.tolist()
        *_, coeffs, constant = self._objective_terms
        u = np.finfo(np.float64).eps / 2
        gamma = (coeffs.size + 1) * u / (1 - (coeffs.size + 1) * u)
        bound = gamma * (abs(constant) + float(np.abs(coeffs).sum()))
        cutoff = np.partition(energies, n - 1)[n - 1]
        near = energies <= cutoff + 2 * bound + 4 * u * abs(cutoff)
        energies[near] = _sum_poly_rows_exactly_jit(
            values[near], *self._objective_terms
        )
        return energies.tolist()

    def _compute_energies(
        self, bitstrings: Sequence[str], n: int | None = None
    ) -> Sequence[float | None]:
        """Vectorised over ``bitstrings``, unless a subclass redefines the energy."""
        if type(self).compute_energy is not BinaryOptimizationProblem.compute_energy:
            return super()._compute_energies(bitstrings, n)
        return self._compute_objective_energies(bitstrings, n)

    @cached_property
    def _relaxation(
        self,
    ) -> tuple[
        CompiledBinaryPolynomial, npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]:
        """The multilinear part, compiled in canonical variable order, and the
        constraint penalties as ``penalty_weight * Σ (forms @ x - targets)²``."""
        order = self._canonical_problem.variable_order
        if self._extra_penalty is None:
            combined = dict(self._objective_canonical_problem.terms)
        else:
            combined = _combine_polynomial_terms(
                self._objective_canonical_problem,
                self._extra_penalty,
                self._penalty_weight,
            )
        terms = {**{(v,): 0.0 for v in order}, **combined}
        multilinear = normalize_binary_polynomial_problem(terms, variable_order=order)
        forms = self._build_rows(
            coefficients for coefficients, _ in self._constraint_forms
        )
        targets = np.array([target for _, target in self._constraint_forms])
        return compile_problem(multilinear), forms, targets

    @cached_property
    def _constraint_matrix(
        self,
    ) -> tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]:
        """One row per constraint over the decision variables, and the range each
        row's activity must lie in."""
        low, high = (
            np.array(
                [c._compute_feasible_range() for c in self._constraints],
                dtype=np.float64,
            )
            .reshape(-1, 2)
            .T
        )
        rows = self._build_rows(c.coefficients for c in self._constraints)
        return rows[:, self._decision_columns], low, high

    def _build_rows(
        self, coefficient_maps: Iterable[Mapping[Hashable, float]]
    ) -> npt.NDArray[np.float64]:
        """One row per map, its coefficients at the canonical variable positions."""
        idx = self._canonical_problem.variable_to_idx
        maps = list(coefficient_maps)
        rows = np.zeros((len(maps), len(idx)))
        for row, coefficients in zip(rows, maps):
            for var, coeff in coefficients.items():
                row[idx[var]] = coeff
        return rows

    def _feasible_mask(
        self, bitstrings: Sequence[str]
    ) -> Sequence[bool] | npt.NDArray[np.bool_]:
        """Vectorised over ``bitstrings``, unless a subclass redefines feasibility."""
        if type(self).is_feasible is not BinaryOptimizationProblem.is_feasible:
            return super()._feasible_mask(bitstrings)
        rows, low, high = self._constraint_matrix
        values = self._parse_assignments(bitstrings)
        activity = values @ rows.T
        feasible = np.all((activity >= low) & (activity <= high), axis=1)
        return feasible & self._zeroes_penalty(values)

    def relaxed_energy(self, x: npt.ArrayLike) -> float | npt.NDArray[np.float64]:
        """The penalised energy at continuous variable values ``x`` in ``[0, 1]``.

        ``x`` follows ``canonical_problem.variable_order``, slack included,
        with shape ``(n_vars,)`` or ``(n_vars, n_states)``. The objective and
        ``penalty`` are evaluated as their multilinear extensions, and each
        constraint adds ``penalty_weight`` times the exact square of its
        violation, so the value equals the penalised energy on 0/1
        assignments.

        Returns:
            A float for one assignment, or one energy per column.
        """
        compiled, forms, targets = self._relaxation
        x = np.asarray(x, dtype=np.float64)
        energy = _evaluate_binary_polynomial(x, self._canonical_problem, compiled)
        violation = forms @ x - (targets if x.ndim == 1 else targets[:, None])
        return energy + self._penalty_weight * np.sum(violation**2, axis=0)

    def relaxed_energy_gradient(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Derivative of :meth:`relaxed_energy` at one assignment ``x``,
        shape ``(n_vars,)``."""
        compiled, forms, targets = self._relaxation
        x = np.asarray(x, dtype=np.float64)
        gradient = _binary_polynomial_gradient(x, compiled)
        return gradient + 2.0 * self._penalty_weight * (forms @ x - targets) @ forms

    @cached_property
    def _ising(self) -> IsingResult:
        """Cached Ising conversion of the canonical polynomial."""
        return qubo_to_ising(
            self._raw_problem,
            hamiltonian_builder=self._hamiltonian_builder,
            quadratization_strength=self._quadratization_strength,
        )

    @property
    def cost_hamiltonian(self) -> SparsePauliOp:
        """Cost Hamiltonian derived from the Ising conversion of the QUBO/HUBO."""
        return self._ising.cost_hamiltonian

    @property
    def mixer_hamiltonian(self) -> SparsePauliOp:
        """Standard X-mixer over all qubits in the Ising encoding."""
        if self._mixer_cache is None:
            self._mixer_cache = x_mixer(self._ising.n_qubits)
        return self._mixer_cache

    @property
    def decode_fn(self) -> Callable[[str], Any]:
        """Decode an assignment bitstring to the original variable values.

        For problems built from named variables (e.g. a BQM with
        non-integer keys), the result is a ``dict`` mapping the original
        variable names to ``int`` bit values; for integer-indexed problems, an
        ``int32`` array.
        """
        labels = self._decision_vars

        def decode(bitstring: str) -> np.ndarray:
            return self._parse_assignments([bitstring])[0].astype(np.int32)

        if labels == tuple(range(len(labels))):
            return decode
        return lambda bitstring: dict(zip(labels, decode(bitstring).tolist()))

    @property
    def metadata(self) -> dict[str, Any]:
        """Encoding metadata from the Ising conversion (e.g. quadratization aux info)."""
        return self._ising.encoding.metadata or {}

    @property
    def decision_variables(self) -> tuple[Hashable, ...]:
        """The problem's variables in canonical order, without constraint slack or
        quadratization ancilla qubits."""
        return self._decision_vars

    def complete_assignment(self, assignment: str) -> str:
        """Bits of ``canonical_problem.variable_order`` for a decision assignment.

        The decision bits are ``assignment``'s, and constraint slack takes its
        penalty-minimising value. Quadratization ancilla qubits are not included.

        Raises:
            ValueError: If ``assignment`` is not one binary digit per decision
                variable.
        """
        self._parse_assignments([assignment])
        return "".join(map(str, self._complete_bits(assignment)))

    @property
    def canonical_problem(self):
        """The normalised ``BinaryPolynomialProblem``."""
        return self._canonical_problem

    @property
    def objective_problem(self):
        """The objective/cost component passed as ``problem``."""
        return self._objective_problem

    @property
    def objective_canonical_problem(self):
        """The normalised objective/cost component."""
        return self._objective_canonical_problem

    @property
    def penalty_problem(self):
        """The penalty-only component, including encoded ``constraints``, if any."""
        return self._penalty_problem

    @property
    def penalty_canonical_problem(self):
        """The normalised penalty-only component, including encoded ``constraints``, if any."""
        return self._penalty_canonical_problem

    @property
    def penalty_weight(self) -> float:
        """Multiplier applied to ``penalty_problem`` in the full QUBO/HUBO."""
        return self._penalty_weight

    @property
    def raw_problem(self):
        """The QUBO/HUBO input used for QAOA.

        This is the original objective when no penalty was provided, otherwise
        the combined penalised objective.
        """
        return self._raw_problem

    @classmethod
    def from_problem(cls, problem: QAOAProblem) -> "BinaryOptimizationProblem":
        """``problem`` as a binary problem over its qubits, built from its diagonal
        scoring Hamiltonian unless it already is one.

        Raises:
            ValueError: If that Hamiltonian is not diagonal.
        """
        if isinstance(problem, cls):
            return problem
        hamiltonian = problem._scoring_hamiltonian.simplify(atol=0)
        off_diagonal = np.flatnonzero(hamiltonian.paulis.x.any(axis=1))
        if off_diagonal.size:
            raise ValueError(
                "Only a diagonal Hamiltonian converts to a binary problem; got "
                f"the term {hamiltonian.paulis.to_labels()[int(off_diagonal[0])]!r}."
            )
        # Z_q = 1 - 2 x_q, whereas dimod's spin is 2 x_q - 1.
        spin: dict[frozenset[int], float] = {}
        for z, coeff in zip(hamiltonian.paulis.z, hamiltonian.coeffs.real):
            term = frozenset(np.flatnonzero(z).tolist())
            spin[term] = spin.get(term, 0.0) + (-1) ** len(term) * float(coeff)
        binary = dimod.BinaryPolynomial(spin, dimod.SPIN).to_binary()
        terms: dict[tuple[Hashable, ...], float] = {
            (qubit,): 0.0
            for qubit in range(_require_qiskit_num_qubits(hamiltonian.num_qubits))
        }
        terms.update(
            (tuple(sorted(term)), float(bias))
            for term, bias in binary.items()
            if bias != 0.0
        )
        return cls(terms)

    def decompose(self) -> dict[Hashable, QAOAProblem]:
        """Partition the problem using the configured ``hybrid`` decomposer.

        Each non-trivial partition becomes its own
        :class:`BinaryOptimizationProblem` keyed by ``(name, size)``. Partitions
        with no interactions get no sub-problem; their variables take the value
        that minimises the energy given every other variable, both when scoring
        candidates and in the composed solutions.

        Raises:
            ValueError: If no decomposer was provided at construction.
        """
        if self._decomposer is None:
            raise ValueError(
                "Cannot decompose: no decomposer was provided at construction."
            )

        self._bqm_subproblem_states = {}
        self._variable_maps = {}
        self._free_variables = []

        init_state = _hybrid().State.from_problem(self._bqm)
        _bqm_partitions = self._partitioning.run(init_state).result()

        all_variables = list(self._bqm.variables)
        var_to_global_idx = {v: i for i, v in enumerate(all_variables)}

        sub_problems: dict[Hashable, QAOAProblem] = {}

        for i, partition in enumerate(_bqm_partitions):
            if i > 0:
                del partition["problem"]

            prog_id = (f"P{i}", len(partition.subproblem))
            self._bqm_subproblem_states[prog_id] = partition

            self._variable_maps[prog_id] = [
                var_to_global_idx[v] for v in partition.subproblem.variables
            ]

            if partition.subproblem.num_interactions == 0:
                self._free_variables.extend(self._variable_maps[prog_id])
                continue

            sub_problems[prog_id] = BinaryOptimizationProblem(
                _induced_sub_qubo(
                    partition.subproblem, list(partition.subproblem.variables)
                )
            )

        return sub_problems

    def _has_reproducible_decomposition(self) -> bool:
        """Whether repeated decomposition preserves program-slot meaning."""
        return bool(getattr(self._decomposer, "_reproducible", False))

    def order_partitions(self, prog_ids: Sequence[Hashable]) -> list[Hashable]:
        """Partitions ordered so each next one has the largest summed ``|J|``
        coupling to those already placed."""
        coo = self._polish_fields[1].tocoo()
        couplings = ((u, v, w) for u, v, w in zip(coo.row, coo.col, coo.data) if u < v)
        groups = [self._variable_maps[pid] for pid in prog_ids]
        return place_by_coupling(prog_ids, groups, couplings)

    def initial_solution_size(self) -> int:
        """Number of variables in the global solution vector.

        Raises:
            ValueError: If the problem is not quadratic.
        """
        return len(self._bqm.variables)

    def extend_solution(
        self,
        current_solution: Sequence[int],
        prog_id: Hashable,
        candidate_decoded: Sequence[int],
    ) -> list[int]:
        """Splice a sub-problem's decoded bits into the global solution.

        Returns a new list with values at positions corresponding to
        ``prog_id``'s variables overwritten by ``candidate_decoded``.
        """
        extended = list(current_solution)
        global_indices = self._variable_maps[prog_id]

        for local_idx, global_idx in enumerate(global_indices):
            extended[global_idx] = int(candidate_decoded[local_idx])

        return extended

    def evaluate_global_solution(self, solution: Sequence[int]) -> float:
        """Energy of a global bit assignment under the underlying BQM.

        Raises:
            ValueError: If the problem is not quadratic, or ``solution`` has the
                wrong length.
        """
        h, j, _, _ = self._polish_fields
        x = np.array(solution, dtype=np.float64)
        if x.shape != h.shape:
            raise ValueError(
                f"Expected a solution of shape {h.shape}, got shape {x.shape}."
            )
        self._fill_free_variables(x)
        return float(h @ x + 0.5 * (x @ (j @ x)) + self._bqm.offset)

    def _fill_free_variables(self, x: np.ndarray) -> None:
        """Set, in place, each interaction-free variable to its best response."""
        h, j, _, _ = self._polish_fields
        for i in self._free_variables:
            s, e = j.indptr[i], j.indptr[i + 1]
            x[i] = float(h[i] + j.data[s:e] @ x[j.indices[s:e]] < 0)

    def postprocess_candidates(
        self,
        candidates: Sequence[tuple[float, list[int], float]],
        *,
        strict: bool = False,
    ) -> list[SolutionEntry]:
        """Compose global candidate solutions into ``SolutionEntry`` results.

        Each candidate runs through the dwave-hybrid composer; with
        ``local_search=True`` the composed solution is then refined to a local
        minimum by greedy single-bit-flip descent against the full QUBO. Variables
        of partitions without couplings take their best value given the rest of
        the candidate.

        Returns:
            Entries with QUBO energies.
        """
        refined = self._compose_solutions(
            [solution for _score, solution, _prob in candidates]
        )
        if self._local_search:
            refined = [self._greedy_bit_flip(bits) for bits, _energy in refined]
        return self._merge_entries(
            (
                ("".join(map(str, bits)), prob, energy)
                for (bits, energy), (*_, prob) in zip(refined, candidates, strict=True)
            ),
            self.decode_fn,
        )

    def _compose_solutions(
        self, solutions: Sequence[Sequence[int]]
    ) -> list[tuple[np.ndarray, float]]:
        """:meth:`_compose_solution` of each solution, in one pipeline run when
        the composer works row by row."""
        if not self._composes_rowwise or not solutions:
            return [self._compose_solution(solution) for solution in solutions]
        rows = np.array(solutions)
        for row in rows:
            self._fill_free_variables(row)
        states = []
        for prog_id, state in self._bqm_subproblem_states.items():
            partition = (
                rows[:, self._variable_maps[prog_id]],
                list(state.subproblem.variables),
            )
            subsamples = dimod.SampleSet.from_samples(partition, "BINARY", 0)
            states.append(state.updated(subsamples=subsamples))
        base = states[0].samples
        tiled = (
            np.repeat(base.record.sample, len(rows), axis=0),
            list(base.variables),
        )
        states[0] = states[0].updated(
            samples=dimod.SampleSet.from_samples(tiled, base.vartype, 0)
        )
        final = self._aggregating.run(_hybrid().States(*states)).result()
        record = final.samples.record
        return [
            (np.array(sample, dtype=np.int32), float(energy))
            for sample, energy in zip(record.sample, record.energy)
        ]

    def _compose_solution(self, solution):
        """Run a single solution through the hybrid composer pipeline."""
        solution = np.array(solution)
        self._fill_free_variables(solution)
        states_copy = {}
        for prog_id, bqm_subproblem_state in self._bqm_subproblem_states.items():
            variables = list(bqm_subproblem_state.subproblem.variables)
            global_indices = self._variable_maps[prog_id]
            var_to_val = {v: solution[gi] for v, gi in zip(variables, global_indices)}

            sample_set = dimod.SampleSet.from_samples(
                dimod.as_samples(var_to_val), "BINARY", 0
            )
            states_copy[prog_id] = bqm_subproblem_state.updated(subsamples=sample_set)

        states = _hybrid().States(*list(states_copy.values()))
        final_state = self._aggregating.run(states).result()

        sol, energy, _ = final_state.samples.record[0]
        return np.array(sol, dtype=np.int32), float(energy)

    @cached_property
    def _polish_fields(self):
        """``(h, J, J_csc, tol)`` for the incremental single-bit-flip polish.

        ``tol`` is a PER-NODE improvement threshold, ``1e-12 * (|h_i| + sum_j
        |J[i,j]|)``. The incremental field's floating-point drift scales with each
        node's *local* field magnitude, so a per-node bound stays above the drift
        where couplings are large without desensitizing low-scale nodes elsewhere
        (a single global bound would let one huge outlier coupling reject genuine
        improvements across the whole problem).
        """
        _variables, h, j = bqm_to_sparse(self._bqm)
        j_abs = j.copy()
        j_abs.data = np.abs(j_abs.data)
        node_scale = np.abs(h) + np.asarray(j_abs.sum(axis=1)).ravel()
        tol = 1e-12 * np.maximum(1.0, node_scale)
        return h, j, j.tocsc(), tol

    def _greedy_bit_flip(self, solution) -> tuple[np.ndarray, float]:
        """Greedy single-bit-flip descent to a local minimum of the full BQM.

        Maintains an incremental effective field ``g = h + J @ x`` and updates only a
        flipped variable's neighbours, so cost scales with the number of couplings. The
        per-node improvement threshold (see :meth:`_polish_fields`) stays above the
        incremental field's floating-point drift at any coefficient scale.
        """
        h, j, jc, tol = self._polish_fields
        x = np.array(solution, dtype=np.float64)
        g = h + j.dot(x)
        indptr, indices, data = jc.indptr, jc.indices, jc.data

        improved = True
        while improved:
            improved = False
            for i in range(len(x)):
                if (1 - 2 * x[i]) * g[i] < -tol[i]:
                    dx = 1 - 2 * x[i]
                    x[i] = 1 - x[i]
                    s, e = indptr[i], indptr[i + 1]
                    g[indices[s:e]] += data[s:e] * dx
                    improved = True

        bits = x.astype(np.int32)
        return bits, self.evaluate_global_solution(bits.tolist())
