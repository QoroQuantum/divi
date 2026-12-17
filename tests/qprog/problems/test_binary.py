# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import itertools

import dimod
import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sps

hybrid = pytest.importorskip("hybrid")

from hybrid.exceptions import EndOfStream
from qiskit.circuit.library import RYGate, RZGate
from qiskit.quantum_info import SparsePauliOp

import divi.qprog.problems._binary as binary_module
from divi.backends import CircuitRunner
from divi.hamiltonians import BinaryPolynomialProblem, to_spo
from divi.qprog.algorithms import (
    PCE,
    QAOA,
    GenericLayerAnsatz,
    MultiBasisEncoding,
    ProgressivePCE,
)
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.ensembles import (
    BeamSearchStrategy,
    HierarchicalStrategy,
    PartitioningProgramEnsemble,
)
from divi.qprog.mixins import SolutionEntry
from divi.qprog.optimizers import (
    MonteCarloOptimizer,
    PymooMethod,
    PymooOptimizer,
    ScipyMethod,
    ScipyOptimizer,
)
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    CommunityDecomposer,
    GraphPartitioningConfig,
    LinearConstraint,
    MaxCliqueProblem,
    MaxCutProblem,
    QAOAProblem,
    QUBOPartitioningConfig,
)
from divi.qprog.problems._binary import _merge_substates, _sanitize_problem_input
from tests._helpers import exact_match
from tests.qprog._program_contracts import verify_cost_circuit
from tests.qprog.problems._helpers import (
    HUBO_CUBIC,
    QUBO_MATRIX,
    QUBO_SOLUTION,
    exact_hubo_minima,
    fail_after,
    make_bqm_maximize,
    make_bqm_minimize,
    make_decomposed_problem,
    make_known_qubo_bqm,
    make_one_of_two_problem,
    make_zero_offset_bqm,
    seed_zero_one_best_probs,
)


class _OffDiagonalProblem(QAOAProblem):
    """A problem whose cost Hamiltonian has an ``X`` term."""

    @property
    def cost_hamiltonian(self) -> SparsePauliOp:
        return SparsePauliOp.from_list([("ZI", 1.0), ("IX", 0.5)])

    @property
    def decode_fn(self):
        return str


class _ConstantOffsetProblem(_OffDiagonalProblem):
    """A one-qubit problem whose ``Z`` term sits beside a huge constant."""

    @property
    def cost_hamiltonian(self) -> SparsePauliOp:
        return SparsePauliOp.from_list([("I", 1e13), ("Z", 1.0)])


@pytest.fixture
def sample_qubo_matrix():
    """Provides a simple 4x4 QUBO matrix for testing."""
    return np.array(
        [
            [-1, 2, 0, 0],
            [2, -1, 1, 0],
            [0, 1, -1, 3],
            [0, 0, 3, -1],
        ]
    )


class TestBinaryOptimizationProblem:
    def test_invalid_hamiltonian_builder_raises(self):
        with pytest.raises(
            ValueError,
            match="hamiltonian_builder must be either 'native' or 'quadratized'",
        ):
            BinaryOptimizationProblem(
                QUBO_MATRIX.tolist(),
                hamiltonian_builder="custom",  # type: ignore[arg-type]
            )

    def test_non_square_qubo_fails(self):
        with pytest.raises(
            ValueError,
            match=r"Invalid QUBO matrix\. Got array of shape \(3, 2\)\. Must be a square matrix\.",
        ):
            BinaryOptimizationProblem(np.array([[1, 2], [3, 4], [5, 6]]))

    def test_non_symmetrical_qubo_normalizes_problem(self):
        # [[1, 2], [3, 4]] → diagonal: {(0,): 1, (1,): 4}, off-diag summed: {(0,1): 2+3=5}
        test_array = np.array([[1, 2], [3, 4]])
        expected_terms = {(0,): 1.0, (1,): 4.0, (0, 1): 5.0}

        qubo_problem = BinaryOptimizationProblem(test_array)

        assert isinstance(qubo_problem.canonical_problem, BinaryPolynomialProblem)
        assert qubo_problem.canonical_problem.terms == expected_terms

        # Sparse input produces the same result
        qubo_problem_sparse = BinaryOptimizationProblem(sps.csc_matrix(test_array))
        assert qubo_problem_sparse.canonical_problem.terms == expected_terms

    def test_penalty_overflow_raises(self):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Objective plus penalty_weight * penalty overflows at term (0, 1); "
                "reduce penalty_weight or rescale the coefficients."
            ),
        ):
            BinaryOptimizationProblem(
                {(0,): 1.0, (1,): 1.0, (0, 1): 1e308},
                penalty={(0, 1): 1e308},
                penalty_weight=10,
            )

    @pytest.mark.parametrize("method", ["compute_energy", "is_feasible"])
    @pytest.mark.parametrize("bitstring", ["0a", "02", "/0"])
    def test_non_binary_bitstring_raises(self, method, bitstring):
        problem = BinaryOptimizationProblem(np.diag([1.0, 2.0]), penalty={(0, 1): 1.0})
        with pytest.raises(
            ValueError, match=exact_match("Bitstrings must contain only '0' and '1'.")
        ):
            getattr(problem, method)(bitstring)

    def test_wrong_length_bitstring_raises_length_error(self):
        problem = BinaryOptimizationProblem(np.diag([1.0, 2.0]))
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Expected an assignment of 2 bits, one per decision variable, got 3."
            ),
        ):
            problem.compute_energy("010")

    def test_complete_assignment_is_identity_without_constraints(self):
        problem = BinaryOptimizationProblem(np.diag([1.0, 2.0, 3.0]))
        assert problem.complete_assignment("101") == "101"
        assert problem.decision_variables == (0, 1, 2)

    @pytest.mark.parametrize(
        "assignment, message",
        [
            (
                "01",
                "Expected an assignment of 3 bits, one per decision variable, got 2.",
            ),
            (
                "0101",
                "Expected an assignment of 3 bits, one per decision variable, got 4.",
            ),
            ("01a", "Bitstrings must contain only '0' and '1'."),
            ("012", "Bitstrings must contain only '0' and '1'."),
        ],
    )
    def test_complete_assignment_rejects_invalid_input(self, assignment, message):
        problem = BinaryOptimizationProblem(np.diag([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match=exact_match(message)):
            problem.complete_assignment(assignment)

    def test_decision_variables_follow_canonical_order(self):
        problem = BinaryOptimizationProblem({("b",): 1.0, ("a",): 2.0})
        assert problem.decision_variables == ("a", "b")

    def test_penalty_component_builds_weighted_full_problem(self):
        problem = BinaryOptimizationProblem(
            {(0,): -1.0},
            penalty={(1,): -2.0, (0, 1): 3.0},
            penalty_weight=4.0,
        )

        assert problem.objective_canonical_problem.terms == {(0,): -1.0}
        assert problem.penalty_canonical_problem.terms == {
            (1,): -2.0,
            (0, 1): 3.0,
        }
        assert problem.penalty_weight == 4.0
        assert problem.canonical_problem.terms == {
            (0,): -1.0,
            (1,): -8.0,
            (0, 1): 12.0,
        }

    def test_variable_whose_objective_and_penalty_cancel_keeps_its_qubit(self):
        problem = BinaryOptimizationProblem(np.diag([1, -1]), penalty=np.diag([0, 1]))

        assert problem.canonical_problem.variable_order == (0, 1)
        assert problem.compute_energy("01") == -1.0
        assert problem.compute_energy("11") == 0.0

    def test_nonzero_penalty_is_infeasible(self):
        problem = make_one_of_two_problem()

        assert [b for b in ("00", "01", "10", "11") if problem.is_feasible(b)] == [
            "01",
            "10",
        ]

    def test_penalty_without_its_constant_warns(self):
        """A matrix cannot hold the constant of (x0 + x1 - 1)²."""
        problem = make_one_of_two_problem(np.array([[-1.0, 2.0], [0.0, -1.0]]))

        with pytest.warns(UserWarning, match="The penalty is negative"):
            problem.is_feasible("01")

    def test_a_small_penalty_term_is_not_lost_next_to_a_large_one(self):
        problem = make_one_of_two_problem({(0,): 1e6, (1,): 1e-4})

        assert not problem.is_feasible("01")
        assert problem.is_feasible("00")

    def test_constraints_and_penalty_must_both_hold(self):
        problem = BinaryOptimizationProblem(
            np.diag([-1.0, -2.0, -3.0]),
            constraints=[LinearConstraint([1, 1, 1], "<=", 2)],
            penalty={(0, 1): 1.0},
        )

        assert problem.is_feasible("011")
        assert not problem.is_feasible("110")
        assert not problem.is_feasible("111")

    def test_penalty_weight_must_be_finite(self):
        with pytest.raises(ValueError, match="penalty_weight must be finite"):
            BinaryOptimizationProblem(
                {(0,): -1.0}, penalty={(0,): 1.0}, penalty_weight=np.inf
            )

    def test_binary_quadratic_model_with_spin_raises_error(self):
        # Create a BQM with SPIN vartype (non-binary)
        bqm = dimod.BinaryQuadraticModel(
            {"x": -1, "y": -2, "z": 3}, {}, 0.0, dimod.Vartype.SPIN
        )

        with pytest.raises(
            ValueError,
            match=r"BinaryQuadraticModel must have vartype='BINARY', got Vartype\.SPIN",
        ):
            BinaryOptimizationProblem(bqm)

    @pytest.mark.parametrize("solution", [[1, 0, 1], np.array([1, 0, 1])])
    def test_energy_of_a_decoded_solution_asks_for_a_bitstring(self, solution):
        problem = BinaryOptimizationProblem(np.diag([-1.0, -2.0, 3.0]))
        with pytest.raises(TypeError, match="Expected a bitstring"):
            problem.compute_energy(solution)

    @pytest.mark.parametrize(
        "problem",
        [
            MaxCutProblem(
                nx.Graph(
                    [
                        ("v9", "v0", {"weight": 0.1}),
                        ("v0", "v2", {"weight": 0.2}),
                        ("v9", "v2", {"weight": 0.3}),
                        ("v2", "v5", {"weight": 1.7}),
                    ]
                )
            ),
            # Weights 12 orders apart: the light edge must survive.
            MaxCutProblem(
                nx.Graph(
                    [
                        (0, 1, {"weight": 6e6}),
                        (1, 2, {"weight": 6e-6}),
                        (2, 3, {"weight": 1.0}),
                    ]
                )
            ),
            # Its cost omits the penalties; its scoring Hamiltonian keeps them.
            MaxCliqueProblem(nx.path_graph(4), use_constrained_mixer=True),
        ],
        ids=["maxcut", "maxcut-mixed-weights", "constrained-max-clique"],
    )
    def test_from_problem_scores_every_bitstring_like_the_problem(self, problem):
        converted = BinaryOptimizationProblem.from_problem(problem)

        for bits in itertools.product((0, 1), repeat=4):
            assert converted.compute_energy("".join(map(str, bits))) == pytest.approx(
                problem.evaluate_global_solution(bits), rel=0, abs=1e-7
            )

    def test_from_problem_keeps_terms_beside_a_large_constant(self):
        converted = BinaryOptimizationProblem.from_problem(_ConstantOffsetProblem())

        assert converted.compute_energy("0") - converted.compute_energy("1") == 2.0

    def test_from_problem_returns_a_binary_problem_unchanged(self):
        problem = BinaryOptimizationProblem({(0,): -1.0}, penalty={(0, 1): 0.5})

        assert BinaryOptimizationProblem.from_problem(problem) is problem

    def test_from_problem_rejects_an_off_diagonal_hamiltonian(self):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Only a diagonal Hamiltonian converts to a binary problem; got the "
                "term 'IX'."
            ),
        ):
            BinaryOptimizationProblem.from_problem(_OffDiagonalProblem())


class TestLazyIsingInit:
    """The Ising conversion and X-mixer are computed lazily on first access.

    For workflows like ``PartitioningProgramEnsemble`` the parent's full Ising is
    never used after decomposition, so eager construction was wasted work.
    These tests pin both the laziness and the per-property memoization.
    """

    def test_constructor_does_not_build_x_mixer(self, mocker):
        spy = mocker.spy(binary_module, "x_mixer")
        BinaryOptimizationProblem(QUBO_MATRIX)
        spy.assert_not_called()

    def test_cost_hamiltonian_triggers_ising_build(self, mocker):
        spy = mocker.spy(binary_module, "qubo_to_ising")
        problem = BinaryOptimizationProblem(QUBO_MATRIX)
        spy.assert_not_called()

        _ = problem.cost_hamiltonian
        spy.assert_called_once()

    def test_ising_cached_across_dependent_properties(self, mocker):
        """All properties backed by the Ising share one ``qubo_to_ising`` call."""
        spy = mocker.spy(binary_module, "qubo_to_ising")
        problem = BinaryOptimizationProblem(QUBO_MATRIX)

        _ = problem.cost_hamiltonian
        _ = problem.metadata
        _ = problem.decode_fn
        _ = problem.mixer_hamiltonian  # also touches Ising for n_qubits

        spy.assert_called_once()

    def test_mixer_cached_independently(self, mocker):
        spy = mocker.spy(binary_module, "x_mixer")
        problem = BinaryOptimizationProblem(QUBO_MATRIX)

        first = problem.mixer_hamiltonian
        second = problem.mixer_hamiltonian
        assert first is second
        spy.assert_called_once()

    def test_lazy_init_passes_constructor_kwargs(self, mocker):
        """Builder + quadratization strength are forwarded on the deferred call."""
        spy = mocker.spy(binary_module, "qubo_to_ising")
        problem = BinaryOptimizationProblem(
            QUBO_MATRIX,
            hamiltonian_builder="quadratized",
            quadratization_strength=7.5,
        )
        _ = problem.cost_hamiltonian

        assert spy.call_args.kwargs["hamiltonian_builder"] == "quadratized"
        assert spy.call_args.kwargs["quadratization_strength"] == 7.5


class TestSanitizeProblemInput:
    def test_with_bqm_input(self):
        bqm = dimod.BinaryQuadraticModel({"a": 1}, {("a", "b"): -1}, "BINARY")
        orig, sanitized = _sanitize_problem_input(bqm)
        assert orig is bqm
        assert sanitized is bqm

    def test_with_numpy_array(self, sample_qubo_matrix):
        orig, bqm = _sanitize_problem_input(sample_qubo_matrix)
        assert orig is sample_qubo_matrix
        assert isinstance(bqm, dimod.BinaryQuadraticModel)
        assert len(bqm.variables) == 4

    @pytest.mark.parametrize(
        "fmt",
        [
            sps.coo_matrix,
            sps.csr_matrix,
            sps.csc_matrix,
            sps.lil_matrix,
            sps.coo_array,
            sps.csr_array,
            sps.csc_array,
            sps.lil_array,
        ],
        ids=[
            "COO",
            "CSR",
            "CSC",
            "LIL",
            "COO-array",
            "CSR-array",
            "CSC-array",
            "LIL-array",
        ],
    )
    def test_with_sparse_matrix(self, sample_qubo_matrix, fmt):
        sparse_matrix = fmt(sample_qubo_matrix)
        orig, bqm = _sanitize_problem_input(sparse_matrix)
        assert orig is sparse_matrix
        assert isinstance(bqm, dimod.BinaryQuadraticModel)
        assert len(bqm.variables) == 4
        assert {type(variable) for variable in bqm.variables} == {int}

    def test_non_square_sparse_array_is_rejected(self):
        with pytest.raises(ValueError, match="Only square matrices"):
            _sanitize_problem_input(sps.csr_array(np.ones((2, 3))))

    def test_raises_on_non_square_matrix(self):
        non_square = np.array([[1, 2, 3], [4, 5, 6]])
        with pytest.raises(ValueError, match="Only square matrices"):
            _sanitize_problem_input(non_square)

    def test_raises_on_unsupported_type(self):
        unsupported = {"a": 1, "b": 2}
        with pytest.raises(ValueError, match="Got an unsupported QUBO input format"):
            _sanitize_problem_input(unsupported)


class TestEvaluateSolution:
    """Tests for BinaryOptimizationProblem.evaluate_global_solution."""

    @pytest.mark.parametrize(
        "make_qubo, solution, expected",
        [
            pytest.param(
                make_known_qubo_bqm, [1, 1, 0, 0], -1.5, id="known_qubo_optimal"
            ),
            pytest.param(make_zero_offset_bqm, [0, 0], 0.0, id="all_zeros_no_offset"),
            pytest.param(
                lambda: np.diag([-1.0, 2.0, -3.0]),
                [1, 0, 1],
                -4.0,
                id="diagonal_sum_of_selected_biases",
            ),
        ],
    )
    def test_energy(self, make_qubo, solution, expected):
        problem = BinaryOptimizationProblem(make_qubo())
        assert problem.evaluate_global_solution(solution) == pytest.approx(expected)

    @pytest.mark.parametrize("solution", [[1, 1, 0], [1, 1, 0, 0, 0]])
    def test_wrong_length_solution_raises(self, solution):
        problem = BinaryOptimizationProblem(make_known_qubo_bqm())
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"Expected a solution of shape (4,), got shape ({len(solution)},)."
            ),
        ):
            problem.evaluate_global_solution(solution)

    def test_lower_energy_is_better(self):
        """Verify that optimal solution has lowest energy."""
        problem = BinaryOptimizationProblem(make_known_qubo_bqm())
        optimal = problem.evaluate_global_solution([1, 1, 0, 0])
        suboptimal = problem.evaluate_global_solution([1, 0, 0, 0])
        all_ones = problem.evaluate_global_solution([1, 1, 1, 1])
        assert optimal < suboptimal
        assert optimal < all_ones


def test_merges_two_sample_sets():
    """_merge_substates horizontally stacks subsamples from two states.

    hstack_samplesets merges variables from both states into one sample,
    not adding rows.
    """
    ss1 = dimod.SampleSet.from_samples({"a": 0}, "BINARY", -1.0)
    ss2 = dimod.SampleSet.from_samples({"b": 1}, "BINARY", -0.5)

    state1 = hybrid.State(subsamples=ss1)
    state2 = hybrid.State(subsamples=ss2)

    merged = _merge_substates(None, (state1, state2))

    # hstack merges variables: result has both 'a' and 'b'
    merged_vars = set(merged.subsamples.variables)
    assert "a" in merged_vars
    assert "b" in merged_vars


TRIVIAL_QUBO = np.diag([-1, -1, -1, -1])
# Diagonal QUBO: every variable decouples, so decomposition yields trivial
# (no-interaction) subproblems.


class TestDecomposeQUBO:
    def test_decompose_returns_sub_problems(self, sample_qubo_matrix):
        problem = make_decomposed_problem(sample_qubo_matrix)

        sub_problems = problem.decompose()

        assert len(sub_problems) == 2
        for sub_problem in sub_problems.values():
            assert isinstance(sub_problem, BinaryOptimizationProblem)
            assert sub_problem.cost_hamiltonian.num_qubits == 2

    def test_decompose_populates_variable_maps(self, sample_qubo_matrix):
        problem = make_decomposed_problem(sample_qubo_matrix)

        sub_problems = problem.decompose()

        assert set(problem._variable_maps) == set(sub_problems)
        mapped = sorted(
            gi for indices in problem._variable_maps.values() for gi in indices
        )
        assert mapped == list(range(problem.initial_solution_size()))

    def test_decompose_raises_without_decomposer(self, sample_qubo_matrix):
        problem = BinaryOptimizationProblem(sample_qubo_matrix)

        with pytest.raises(ValueError, match="Cannot decompose"):
            problem.decompose()

    def test_subproblem_keeps_zero_bias_variable_coupled_only_across_partitions(
        self,
    ):
        # A 3-variable partition of two coupled pairs holds one variable whose
        # only coupling leaves the partition and whose linear bias is zero.
        qubo = np.zeros((4, 4))
        qubo[0, 1], qubo[2, 3] = -10.0, -5.0
        problem = BinaryOptimizationProblem(
            qubo, decomposer=hybrid.EnergyImpactDecomposer(size=3)
        )

        sub_problems = problem.decompose()

        for prog_id, sub_problem in sub_problems.items():
            n_local = len(problem._variable_maps[prog_id])
            decoded = sub_problem.decode_fn("1" * n_local)
            extended = problem.extend_solution([0] * 4, prog_id, decoded)
            assert sorted(np.flatnonzero(extended)) == sorted(
                problem._variable_maps[prog_id]
            )

    def test_decompose_identifies_trivial_subproblems(self):
        problem = make_decomposed_problem(TRIVIAL_QUBO)

        sub_problems = problem.decompose()

        assert sub_problems == {}
        ((bitstring, _, bits, energy),) = problem.postprocess_candidates(
            [(0.0, [1, 0, 1, 1], 1.0)]
        )
        assert bitstring == "1111"
        np.testing.assert_array_equal(bits, [1, 1, 1, 1])
        assert energy == pytest.approx(-4.0)


def test_initial_solution_size_needs_no_decomposer(sample_qubo_matrix):
    problem = BinaryOptimizationProblem(sample_qubo_matrix)

    assert problem.initial_solution_size() == 4


@pytest.mark.parametrize(
    "hook, args",
    [("initial_solution_size", ()), ("evaluate_global_solution", ([0, 0, 0],))],
    ids=["size", "evaluate"],
)
def test_partitioned_solving_hooks_reject_a_hubo(hook, args):
    message = "Partitioned solving only supports quadratic problems."
    with pytest.raises(ValueError, match=exact_match(message)):
        getattr(BinaryOptimizationProblem(HUBO_CUBIC), hook)(*args)


class TestExtendSolutionQUBO:
    """Tests for BinaryOptimizationProblem.extend_solution."""

    @pytest.mark.parametrize(
        "initial_bit",
        [
            pytest.param(0, id="sets_ones"),
            pytest.param(1, id="overwrites_ones_with_zeros"),
        ],
    )
    def test_maps_local_bits_to_global_positions(self, initial_bit):
        """Decoded bits overwrite exactly the program's mapped global indices."""
        problem = make_decomposed_problem(make_known_qubo_bqm())
        problem.decompose()

        prog_id = list(problem._variable_maps.keys())[0]
        global_indices = problem._variable_maps[prog_id]
        decoded_bit = 1 - initial_bit

        decoded = np.full(len(global_indices), decoded_bit, dtype=np.int32)
        result = problem.extend_solution([initial_bit] * 4, prog_id, decoded)

        for global_idx in global_indices:
            assert result[global_idx] == decoded_bit
        for idx in set(range(4)) - set(global_indices):
            assert result[idx] == initial_bit

    def test_does_not_mutate_input(self):
        """extend_solution returns a new list, not a mutation of the input."""
        problem = make_decomposed_problem(np.diag([-1.0, -1.0, -1.0]))
        problem.decompose()

        prog_id = list(problem._variable_maps.keys())[0]
        global_indices = problem._variable_maps[prog_id]
        n_local = len(global_indices)

        original = [0, 0, 0]
        decoded = np.ones(n_local, dtype=np.int32)
        result = problem.extend_solution(original, prog_id, decoded)

        assert result is not original
        assert original == [0, 0, 0]


def make_free_partition_problem():
    """Four variables whose second partition has no interactions."""
    return BinaryOptimizationProblem(
        np.array(
            [[-1, 2, 0, 0], [0, -1, 0, 0], [0, 0, -5, 0], [0, 0, 0, -3]], dtype=float
        ),
        decomposer=hybrid.EnergyImpactDecomposer(size=2),
    )


class TestComposeSolutionQUBO:
    """Tests for BinaryOptimizationProblem._compose_solution."""

    def test_optimal_solution_has_correct_energy(self):
        """_compose_solution returns (solution, energy) matching the QUBO energy."""
        problem = make_decomposed_problem(make_known_qubo_bqm())
        problem.decompose()

        # [1,1,0,0] is the optimal solution with energy -1.5
        solution_array, energy = problem._compose_solution([1, 1, 0, 0])

        assert isinstance(solution_array, np.ndarray)
        assert energy == pytest.approx(-1.5)
        np.testing.assert_array_equal(solution_array, [1, 1, 0, 0])

    def test_all_zeros_returns_zero_energy(self):
        """All-zero solution has zero energy for a QUBO with no constant offset."""
        problem = make_decomposed_problem(make_zero_offset_bqm())
        problem.decompose()

        solution_array, energy = problem._compose_solution([0, 0])

        assert energy == pytest.approx(0.0)

    def test_does_not_mutate_subproblem_states(self):
        """_compose_solution operates on copies and doesn't alter shared state."""
        problem = make_decomposed_problem(make_known_qubo_bqm())
        problem.decompose()

        # Snapshot subproblem state identities before call
        state_ids_before = {k: id(v) for k, v in problem._bqm_subproblem_states.items()}

        problem._compose_solution([1, 1, 0, 0])

        # Original state objects should not have been replaced
        for k, v in problem._bqm_subproblem_states.items():
            assert id(v) == state_ids_before[k]

    def test_keeps_candidate_bits_of_interaction_free_partitions(self):
        problem = make_free_partition_problem()
        assert list(problem.decompose()) == [("P0", 2)]

        solution_array, energy = problem._compose_solution([1, 0, 1, 1])

        np.testing.assert_array_equal(solution_array, [1, 0, 1, 1])
        assert energy == pytest.approx(-9.0)

    def test_batched_composition_matches_composing_each_solution(self):
        problem = make_free_partition_problem()
        problem.decompose()
        solutions = [[0, 0, 0, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]]
        expected = [problem._compose_solution(solution) for solution in solutions]

        batched = problem._compose_solutions(solutions)

        for (bits, energy), (expected_bits, expected_energy) in zip(
            batched, expected, strict=True
        ):
            np.testing.assert_array_equal(bits, expected_bits)
            assert energy == pytest.approx(expected_energy)


# Variable 4 has an all-zero row; sparse entries first touch 0, 3, 1, 2.
_ZERO_ROW_QUBO = np.zeros((5, 5))
_ZERO_ROW_QUBO[0, 3], _ZERO_ROW_QUBO[1, 2] = 1.0, -2.0
_ZERO_ROW_QUBO[2, 2], _ZERO_ROW_QUBO[3, 3] = -0.5, -1.0

_UNSORTED_LABEL_BQM = dimod.BinaryQuadraticModel(
    {2: -1.0, 0: -1.0, 1: 0.5}, {(2, 0): 2.0, (0, 1): -1.0}, 0.0, dimod.Vartype.BINARY
)


class TestPostprocessCandidatesQUBO:
    def test_returns_array_and_energy(self, sample_qubo_matrix):
        problem = make_decomposed_problem(sample_qubo_matrix)
        problem.decompose()

        result = problem.postprocess_candidates([(-1.0, [1, 1, 0, 0], 0.4)])[0]

        assert isinstance(result, SolutionEntry)
        assert isinstance(result.decoded, np.ndarray)
        assert isinstance(result.energy, float)
        assert result.prob == 0.4

    def test_formats_and_sorts_by_energy(self, sample_qubo_matrix):
        problem = make_decomposed_problem(sample_qubo_matrix)
        problem.decompose()

        results = [(-1.0, [1, 1, 0, 0], 0.3), (-0.5, [0, 0, 1, 1], 0.7)]
        formatted = problem.postprocess_candidates(results)

        assert len(formatted) == 2
        energies = [entry.energy for entry in formatted]
        assert energies == sorted(energies)

    @pytest.mark.parametrize("local_search", [False, True], ids=["composer", "polish"])
    def test_bitstring_decodes_to_the_solution_and_merges_equal_ones(
        self, sample_qubo_matrix, local_search
    ):
        problem = BinaryOptimizationProblem(
            sample_qubo_matrix,
            decomposer=hybrid.EnergyImpactDecomposer(size=2),
            local_search=local_search,
        )
        problem.decompose()

        entries = problem.postprocess_candidates(
            [
                (-1.0, [1, 1, 0, 0], 0.25),
                (-1.0, [1, 1, 0, 0], 0.5),
                (0.0, [1, 1, 1, 1], 0.125),
            ]
        )

        assert sum(entry.prob for entry in entries) == pytest.approx(0.875)
        assert max(entry.prob for entry in entries) >= 0.75
        assert len(entries) == len({entry.bitstring for entry in entries})
        for entry in entries:
            assert len(entry.bitstring) == problem.initial_solution_size()
            np.testing.assert_array_equal(
                problem.decode_fn(entry.bitstring), entry.decoded
            )
            assert entry.energy == pytest.approx(
                problem.evaluate_global_solution(list(entry.decoded))
            )

    def test_named_variables_decode_to_a_dict(self):
        bqm = dimod.BinaryQuadraticModel(
            {"z": -1.0, "a": 0.5, "m": -2.0, "b": 1.0},
            {("z", "a"): 1.5, ("m", "b"): -0.5, ("a", "m"): 0.25},
            0.0,
            dimod.Vartype.BINARY,
        )
        problem = BinaryOptimizationProblem(
            bqm, decomposer=hybrid.EnergyImpactDecomposer(size=2)
        )
        problem.decompose()

        (entry,) = problem.postprocess_candidates([(0.0, [1, 0, 1, 0], 1.0)])

        assert entry.decoded == problem.decode_fn(entry.bitstring)
        assert set(entry.decoded) == {"z", "a", "m", "b"}
        assert entry.energy == pytest.approx(bqm.energy(entry.decoded))

    @pytest.mark.parametrize("local_search", [False, True], ids=["composer", "polish"])
    @pytest.mark.parametrize(
        "source, optimum, energy",
        [
            (np.asarray(_ZERO_ROW_QUBO), [0, 1, 1, 1, 0], -3.5),
            (sps.csr_array(_ZERO_ROW_QUBO), [0, 1, 1, 1, 0], -3.5),
            (_UNSORTED_LABEL_BQM, [1, 1, 0], -1.5),
        ],
        ids=["dense", "sparse", "unsorted-bqm"],
    )
    def test_solution_follows_variable_order(
        self, source, optimum, energy, local_search
    ):
        problem = BinaryOptimizationProblem(
            source,
            decomposer=hybrid.EnergyImpactDecomposer(size=2),
            local_search=local_search,
        )
        problem.decompose()

        ((bitstring, _, bits, got),) = problem.postprocess_candidates(
            [(0.0, optimum, 1.0)]
        )

        assert problem.initial_solution_size() == len(optimum)
        assert bitstring == "".join(map(str, optimum))
        np.testing.assert_array_equal(bits, optimum)
        assert got == pytest.approx(energy)


QUBO_FORMATS_TO_TEST = {
    "argvalues": [
        QUBO_MATRIX.tolist(),
        QUBO_MATRIX,
        sps.csc_matrix(QUBO_MATRIX),
        sps.csr_matrix(QUBO_MATRIX),
        sps.coo_matrix(QUBO_MATRIX),
        sps.lil_matrix(QUBO_MATRIX),
        sps.csr_array(QUBO_MATRIX),
        sps.coo_array(QUBO_MATRIX),
    ],
    "ids": ["List", "Numpy", "CSC", "CSR", "COO", "LIL", "CSR-array", "COO-array"],
}


class TestQUBOInput:
    """Test suite for QUBO problem inputs in QAOA."""

    @pytest.mark.parametrize("input_qubo", **QUBO_FORMATS_TO_TEST)
    def test_qubo_basic_initialization(self, input_qubo, default_test_simulator):
        qubo_problem = BinaryOptimizationProblem(input_qubo)
        qaoa_problem = QAOA(
            qubo_problem,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=10,
            backend=default_test_simulator,
        )

        assert isinstance(qaoa_problem.backend, CircuitRunner)
        assert qaoa_problem.backend.shots == 5000
        assert isinstance(qaoa_problem.optimizer, ScipyOptimizer)
        assert qaoa_problem.optimizer.method == ScipyMethod.NELDER_MEAD
        assert qaoa_problem.max_iterations == 10
        assert isinstance(qaoa_problem.problem, BinaryOptimizationProblem)
        assert qaoa_problem.n_layers == 1
        assert isinstance(qubo_problem.canonical_problem, BinaryPolynomialProblem)
        assert qubo_problem.canonical_problem.n_vars == 3

        # Hand-computed from QUBO_MATRIX [[-3,4,0],[0,2,0],[0,0,-3]]
        assert qubo_problem.canonical_problem.variable_order == (0, 1, 2)
        assert qubo_problem.canonical_problem.terms == {
            (0,): -3.0,
            (1,): 2.0,
            (2,): -3.0,
            (0, 1): 4.0,
        }

        cost_spo = to_spo(qaoa_problem.cost_hamiltonian)
        assert cost_spo.size == 5
        assert all(set(label) <= {"I", "Z"} for label in cost_spo.paulis.to_labels())
        mixer_spo = to_spo(qaoa_problem.problem.mixer_hamiltonian)
        assert mixer_spo.size == 3
        assert set(mixer_spo.paulis.to_labels()) == {"IIX", "IXI", "XII"}

        verify_cost_circuit(qaoa_problem)

    @pytest.mark.parametrize("constant", [3.0, -2.5])
    def test_a_constant_only_problem_trains_to_its_constant(
        self, constant, default_test_simulator, default_optimizer
    ):
        problem = make_decomposed_problem(
            dimod.BinaryQuadraticModel({0: 0.0}, {}, constant, dimod.Vartype.BINARY)
        )

        qaoa = QAOA(
            problem,
            optimizer=default_optimizer,
            backend=default_test_simulator,
            max_iterations=1,
        ).run()

        assert qaoa.best_loss == pytest.approx(constant, abs=1e-12)
        top = qaoa.get_top_solutions(n=1, include_decoded=True)[0]
        assert problem.evaluate_global_solution(top.decoded) == pytest.approx(constant)

    def test_hubo_dict_initialization_native_builder(self, dummy_simulator):
        hubo = {
            ("x0",): -1.0,
            ("x0", "x1"): 2.0,
            ("x0", "x1", "x2"): 1.5,
            (): 0.25,
        }

        qubo_problem = BinaryOptimizationProblem(hubo)
        qaoa_problem = QAOA(
            qubo_problem,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        assert isinstance(qaoa_problem.problem, BinaryOptimizationProblem)
        assert qaoa_problem.n_qubits == 3
        assert qubo_problem.canonical_problem.n_vars == 3
        assert qaoa_problem.problem_metadata["strategy"] == "native"

    def test_hubo_dict_quadratized_builder_adds_ancillas(self, dummy_simulator):
        hubo = {("x0", "x1", "x2"): 1.0}
        qubo_problem = BinaryOptimizationProblem(
            hubo,
            hamiltonian_builder="quadratized",
            quadratization_strength=5.0,
        )
        qaoa_problem = QAOA(
            qubo_problem,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        assert qaoa_problem.problem_metadata["strategy"] == "quadratized"
        assert qaoa_problem.problem_metadata["ancilla_count"] >= 1
        assert qaoa_problem.n_qubits >= qubo_problem.canonical_problem.n_vars

    def test_quadratized_decode_excludes_ancillas(self, mocker, dummy_simulator):
        hubo = {("x0", "x1", "x2"): 1.0}
        qubo_problem = BinaryOptimizationProblem(
            hubo,
            hamiltonian_builder="quadratized",
            quadratization_strength=5.0,
        )
        qaoa_problem = QAOA(
            qubo_problem,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        best_bitstring = "1" * qaoa_problem.n_qubits
        qaoa_problem._best_params = np.zeros(qaoa_problem.n_layers * 2)
        qaoa_problem._results["best_probs"] = {
            "0_NoMitigation:0_0": {best_bitstring: 1.0}
        }
        mocker.patch.object(qaoa_problem, "_run_solution_measurement_for")

        qaoa_problem.sample_solution()

        sol = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0].decoded
        assert isinstance(sol, dict)
        assert set(sol.keys()) == set(qubo_problem.canonical_problem.variable_order)
        assert all(v == 1 for v in sol.values())

    @pytest.mark.e2e
    @pytest.mark.parametrize("builder", ["native", "quadratized"])
    def test_hubo_e2e_recovers_exact_minimum(self, builder, default_test_simulator):
        default_test_simulator.set_seed(1997)
        _, exact_minima = exact_hubo_minima(HUBO_CUBIC, n_vars=3)

        qaoa_problem = QAOA(
            BinaryOptimizationProblem(
                HUBO_CUBIC,
                hamiltonian_builder=builder,
                quadratization_strength=5.0,
            ),
            n_layers=2,
            optimizer=PymooOptimizer(method=PymooMethod.DE, population_size=10),
            max_iterations=18,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem.run()
        top = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0]
        assert any(np.array_equal(top.decoded, x) for x in exact_minima)

    @pytest.mark.e2e
    def test_qubo_returns_correct_solution(self, default_test_simulator):
        default_test_simulator.set_seed(1997)

        qaoa_problem = QAOA(
            BinaryOptimizationProblem(QUBO_MATRIX),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=12,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem.run()

        top = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0]
        np.testing.assert_equal(top.decoded, QUBO_SOLUTION)

    @pytest.mark.e2e
    def test_qubo_e2e_checkpointing_resume(self, default_test_simulator, tmp_path):
        """Test QAOA QUBO e2e with checkpointing and resume functionality."""
        optimizer = MonteCarloOptimizer(population_size=10, n_best_sets=3)

        checkpoint_dir = tmp_path / "checkpoint_test"
        default_test_simulator.set_seed(1997)

        qubo_problem = BinaryOptimizationProblem(QUBO_MATRIX)

        qaoa_problem1 = QAOA(
            qubo_problem,
            n_layers=1,
            optimizer=optimizer,
            max_iterations=6,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem1.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir)
        )

        assert checkpoint_dir.exists()
        checkpoint_path = checkpoint_dir / "checkpoint_006"
        assert checkpoint_path.exists()
        assert (checkpoint_path / "program_state.json").exists()

        first_run_iteration = qaoa_problem1.current_iteration
        first_run_losses_count = len(qaoa_problem1.losses_history)

        qaoa_problem2 = QAOA.load_state(
            checkpoint_dir,
            backend=default_test_simulator,
            problem=qubo_problem,
            n_layers=1,
        )

        assert qaoa_problem2.current_iteration == first_run_iteration
        assert len(qaoa_problem2.losses_history) == first_run_losses_count

        qaoa_problem2.max_iterations = 12
        qaoa_problem2.run()

        top = qaoa_problem2.get_top_solutions(n=1, include_decoded=True)[0]
        np.testing.assert_equal(top.decoded, QUBO_SOLUTION)
        assert qaoa_problem2.current_iteration == 12

    @pytest.fixture
    def binary_quadratic_model(self):
        bqm = dimod.BinaryQuadraticModel(
            {"x": -1, "y": -2, "z": 3}, {}, 0.0, dimod.Vartype.BINARY
        )
        return bqm

    @pytest.fixture
    def bqm_minimize(self):
        """BQM for minimization test: x=1, y=-2, z=3, w=-1"""
        return make_bqm_minimize()

    def test_binary_quadratic_model_initialization(
        self, binary_quadratic_model, default_test_simulator
    ):
        qaoa_problem = QAOA(
            BinaryOptimizationProblem(binary_quadratic_model),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=10,
            backend=default_test_simulator,
        )

        assert isinstance(qaoa_problem.backend, CircuitRunner)
        assert qaoa_problem.backend.shots == 5000
        assert isinstance(qaoa_problem.optimizer, ScipyOptimizer)
        assert qaoa_problem.optimizer.method == ScipyMethod.NELDER_MEAD
        assert qaoa_problem.max_iterations == 10
        assert isinstance(qaoa_problem.problem, BinaryOptimizationProblem)
        assert qaoa_problem.n_layers == 1

        cost_spo = to_spo(qaoa_problem.cost_hamiltonian)
        assert cost_spo.size == 3
        assert all(set(label) <= {"I", "Z"} for label in cost_spo.paulis.to_labels())
        mixer_spo = to_spo(qaoa_problem.problem.mixer_hamiltonian)
        assert mixer_spo.size == 3
        assert set(mixer_spo.paulis.to_labels()) == {"IIX", "IXI", "XII"}

        verify_cost_circuit(qaoa_problem)

    @pytest.mark.e2e
    @pytest.mark.parametrize(
        ("make_bqm", "expected_solution"),
        [
            # linear {x:1, y:-2, z:3, w:-1}: argmin energy -3.
            (make_bqm_minimize, {"w": 1, "x": 0, "y": 1, "z": 0}),
            # linear {x:-1, y:2, z:-3, w:1}: argmin energy -4.
            (make_bqm_maximize, {"w": 0, "x": 1, "y": 0, "z": 1}),
        ],
        ids=["minimize", "maximize"],
    )
    def test_binary_quadratic_model_solution_correct(
        self, make_bqm, expected_solution, default_test_simulator
    ):
        default_test_simulator.set_seed(1997)

        qaoa_problem = QAOA(
            BinaryOptimizationProblem(make_bqm()),
            n_layers=2,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem.run()

        top = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0]
        assert top.decoded == expected_solution

    @pytest.mark.e2e
    def test_binary_quadratic_model_e2e_checkpointing_resume(
        self, bqm_minimize, default_test_simulator, tmp_path
    ):
        """Test QAOA BinaryQuadraticModel e2e with checkpointing and resume."""
        optimizer = MonteCarloOptimizer(population_size=10, n_best_sets=3)

        checkpoint_dir = tmp_path / "checkpoint_test"
        default_test_simulator.set_seed(1997)

        bqm_problem = BinaryOptimizationProblem(bqm_minimize)

        qaoa_problem1 = QAOA(
            bqm_problem,
            n_layers=2,
            optimizer=optimizer,
            max_iterations=7,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem1.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir)
        )

        assert checkpoint_dir.exists()
        checkpoint_path = checkpoint_dir / "checkpoint_007"
        assert checkpoint_path.exists()
        assert (checkpoint_path / "program_state.json").exists()

        first_run_iteration = qaoa_problem1.current_iteration
        first_run_losses_count = len(qaoa_problem1.losses_history)

        qaoa_problem2 = QAOA.load_state(
            checkpoint_dir,
            backend=default_test_simulator,
            problem=bqm_problem,
            n_layers=2,
        )

        assert qaoa_problem2.current_iteration == first_run_iteration
        assert len(qaoa_problem2.losses_history) == first_run_losses_count

        qaoa_problem2.max_iterations = 15
        qaoa_problem2.run()

        expected_solution = {"w": 1, "x": 0, "y": 1, "z": 0}
        top = qaoa_problem2.get_top_solutions(n=1, include_decoded=True)[0]
        assert top.decoded == expected_solution
        assert qaoa_problem2.current_iteration == 15


@pytest.mark.parametrize(
    ("bqm", "bitstrings"),
    [
        (make_bqm_minimize(), ["1010", "0101", "1100", "0000", "1111"]),
        # Insertion order (zebra, alpha, mango) differs from alphabetical order.
        (
            dimod.BinaryQuadraticModel(
                {"zebra": 1.0, "alpha": 2.0, "mango": -3.0},
                {},
                0.0,
                dimod.Vartype.BINARY,
            ),
            ["100", "010", "001", "111"],
        ),
    ],
    ids=["alphabetical-names", "adversarial-insertion-order"],
)
def test_decode_fn_reads_qubits_in_alphabetical_variable_order(bqm, bitstrings):
    decode_fn = BinaryOptimizationProblem(bqm).decode_fn
    variables = sorted(bqm.variables)
    for bitstring in bitstrings:
        decoded = decode_fn(bitstring)
        assert decoded == {v: int(bit) for v, bit in zip(variables, bitstring)}
        assert all(type(bit) is int for bit in decoded.values())


@pytest.fixture
def basic_ansatz() -> GenericLayerAnsatz:
    return GenericLayerAnsatz([RYGate, RZGate])


@pytest.fixture
def qubo_ensemble_qaoa(sample_qubo_matrix, default_test_simulator):
    """Provides a PartitioningProgramEnsemble with BinaryOptimizationProblem for testing."""
    return PartitioningProgramEnsemble(
        problem=make_decomposed_problem(sample_qubo_matrix),
        program_factory=QAOA,
        n_layers=1,
        optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        max_iterations=10,
        backend=default_test_simulator,
    )


@pytest.fixture
def qubo_ensemble_pce(sample_qubo_matrix, basic_ansatz, default_test_simulator):
    """Provides a PartitioningProgramEnsemble configured to use PCE partitions."""
    return PartitioningProgramEnsemble(
        problem=make_decomposed_problem(sample_qubo_matrix),
        n_layers=1,
        program_factory=PCE,
        ansatz=basic_ansatz,
        optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        max_iterations=10,
        backend=default_test_simulator,
    )


class TestQUBOPartitioningEnsemble:
    def test_create_programs(self, qubo_ensemble_qaoa):
        qubo_ensemble_qaoa.create_programs()

        assert len(qubo_ensemble_qaoa.programs) == 2
        assert all(type(p) is QAOA for p in qubo_ensemble_qaoa.programs.values())

    def test_create_programs_pce(self, qubo_ensemble_pce):
        qubo_ensemble_pce.create_programs()

        assert all(type(p) is PCE for p in qubo_ensemble_pce.programs.values())

    def test_trivial_subproblem_is_skipped(self, dummy_simulator):
        problem = make_decomposed_problem(TRIVIAL_QUBO)

        ensemble = PartitioningProgramEnsemble(
            problem=problem,
            program_factory=QAOA,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            backend=dummy_simulator,
        )

        ensemble.create_programs()

        assert len(ensemble.programs) == 0

    def test_aggregate_results_error_handling(self, mocker, qubo_ensemble_qaoa):
        """Test comprehensive error handling in aggregate_results method."""
        qubo_ensemble_qaoa.create_programs()

        mock_program_empty_losses = mocker.MagicMock(spec=QAOA)
        mock_program_empty_losses.best_probs = {}
        mock_program_empty_losses.has_results.return_value = False
        mock_program_empty_losses._results = {}
        qubo_ensemble_qaoa.programs = {("A", 2): mock_program_empty_losses}

        with pytest.raises(RuntimeError, match="Some/All programs have no results"):
            qubo_ensemble_qaoa.aggregate_results()

        mock_program_empty_final_probs = mocker.MagicMock(spec=QAOA)
        mock_program_empty_final_probs.best_probs = {}
        mock_program_empty_final_probs.has_results.return_value = True
        qubo_ensemble_qaoa.programs = {("A", 2): mock_program_empty_final_probs}

        with pytest.raises(
            RuntimeError, match="Not all final probabilities computed yet"
        ):
            qubo_ensemble_qaoa.aggregate_results()

    def test_get_top_solutions_numerical_correctness(self, dummy_simulator):
        """Verify exact solutions and energies for a known QUBO problem."""
        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(make_known_qubo_bqm()),
            program_factory=QAOA,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )
        ensemble.create_programs()
        seed_zero_one_best_probs(ensemble, 0.3, 0.7)

        results = ensemble.get_top_solutions(
            n=4,
            strategy=BeamSearchStrategy(beam_width=4, n_partition_candidates=4),
        )

        assert len(results) == 4

        solutions = [tuple(entry.decoded.tolist()) for entry in results]
        energies = [entry.energy for entry in results]

        assert solutions[0] == (1, 1, 0, 0)
        assert energies[0] == pytest.approx(-1.5)

        assert solutions[1] == (0, 0, 0, 0)
        assert energies[1] == pytest.approx(0.0)

        assert solutions[2] == (1, 1, 1, 1)
        assert energies[2] == pytest.approx(2.5)

        assert solutions[3] == (0, 0, 1, 1)
        assert energies[3] == pytest.approx(4.0)

    def test_get_top_solutions_hierarchical_matches_beam(self, dummy_simulator):
        """HierarchicalStrategy runs through the QUBO compose path and, on the
        (disjoint) decomposition divi produces, returns the same ranked solutions
        as beam search."""
        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(make_known_qubo_bqm()),
            program_factory=QAOA,
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )
        ensemble.create_programs()
        seed_zero_one_best_probs(ensemble, 0.3, 0.7)

        beam = ensemble.get_top_solutions(
            n=4, strategy=BeamSearchStrategy(beam_width=4, n_partition_candidates=4)
        )
        hier = ensemble.get_top_solutions(
            n=4,
            strategy=HierarchicalStrategy(
                group_size=2, k_per_partition=4, max_per_group=50
            ),
        )

        assert [entry.bitstring for entry in hier] == [
            entry.bitstring for entry in beam
        ]
        assert [entry.energy for entry in hier] == pytest.approx(
            [entry.energy for entry in beam]
        )
        assert [entry.prob for entry in hier] == pytest.approx(
            [entry.prob for entry in beam]
        )

    def test_get_top_solutions_best_matches_aggregate(self, qubo_ensemble_qaoa):
        """The best solution from get_top_solutions matches aggregate_results."""
        qubo_ensemble_qaoa.create_programs()
        seed_zero_one_best_probs(qubo_ensemble_qaoa, 0.6, 0.4)

        agg = qubo_ensemble_qaoa.aggregate_results()

        qubo_ensemble_qaoa.reset()
        qubo_ensemble_qaoa.create_programs()
        seed_zero_one_best_probs(qubo_ensemble_qaoa, 0.6, 0.4)

        results = qubo_ensemble_qaoa.get_top_solutions(
            n=1, strategy=BeamSearchStrategy(beam_width=1)
        )
        assert len(results) == 1
        top = results[0]

        assert top.bitstring == agg.bitstring
        np.testing.assert_array_equal(top.decoded, agg.decoded)
        assert top.energy == pytest.approx(agg.energy)
        assert top.prob == pytest.approx(agg.prob)

    def test_get_top_solutions_does_not_mutate_state(self, qubo_ensemble_qaoa):
        """get_top_solutions does not mutate _bqm_subproblem_states."""
        qubo_ensemble_qaoa.create_programs()
        seed_zero_one_best_probs(qubo_ensemble_qaoa, 1.0)

        problem = qubo_ensemble_qaoa._problem
        state_ids_before = {k: id(v) for k, v in problem._bqm_subproblem_states.items()}

        qubo_ensemble_qaoa.get_top_solutions(
            n=2, strategy=BeamSearchStrategy(beam_width=2)
        )

        for k, v in problem._bqm_subproblem_states.items():
            assert id(v) == state_ids_before[k]

    @pytest.mark.e2e
    def test_qubo_partitioning_e2e(self, default_test_simulator):
        """An end-to-end test solving a small QUBO."""
        default_test_simulator.set_seed(1997)

        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(make_known_qubo_bqm()),
            program_factory=QAOA,
            n_layers=2,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=default_test_simulator,
            seed=1997,
        )

        ensemble.run()
        best = ensemble.aggregate_results()

        expected_solution = np.array([1, 1, 0, 0])
        np.testing.assert_array_equal(best.decoded, expected_solution)

        assert isinstance(best.energy, float)
        assert best.energy == pytest.approx(-1.5)

    @pytest.mark.e2e
    def test_qubo_partitioning_pce_e2e(self, default_test_simulator, basic_ansatz):
        """An end-to-end test solving a small QUBO with PCE engine."""
        default_test_simulator.set_seed(1997)

        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(make_known_qubo_bqm()),
            n_layers=2,
            program_factory=PCE,
            ansatz=basic_ansatz,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=default_test_simulator,
            seed=1997,
        )

        ensemble.run()
        best = ensemble.aggregate_results()

        expected_solution = np.array([1, 1, 0, 0])
        np.testing.assert_array_equal(best.decoded, expected_solution)

        assert isinstance(best.energy, float)
        assert best.energy == pytest.approx(-1.5)

    @pytest.mark.e2e
    def test_qubo_partitioning_multi_basis_pce_aggregates_sign_decoded_partitions(
        self, make_maestro_simulator, basic_ansatz
    ):
        """Each multi-basis partition contributes its one sign-decoded
        assignment, and the aggregate's energy is that assignment's."""
        bqm = make_known_qubo_bqm()
        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(bqm),
            n_layers=2,
            program_factory=PCE,
            encoding=MultiBasisEncoding(),
            ansatz=basic_ansatz,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=make_maestro_simulator(),
            seed=1997,
        )

        ensemble.run()
        best = ensemble.aggregate_results()

        assert all(
            len(program.best_probs[0]) == 1 for program in ensemble.programs.values()
        )
        np.testing.assert_array_equal(best.decoded, np.array([1, 1, 0, 0]))
        assert best.energy == pytest.approx(-1.5)

    @pytest.mark.e2e
    def test_qubo_partitioning_progressive_pce_e2e(
        self, make_maestro_simulator, basic_ansatz
    ):
        """Each partition runs its own progressive-alpha steps, and the
        aggregate reaches the known optimum."""
        ensemble = PartitioningProgramEnsemble(
            problem=make_decomposed_problem(make_known_qubo_bqm()),
            n_layers=2,
            program_factory=ProgressivePCE,
            ansatz=basic_ansatz,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations_per_step=15,
            backend=make_maestro_simulator(),
            seed=1997,
        )

        ensemble.run()
        best = ensemble.aggregate_results()

        assert all(
            isinstance(program, ProgressivePCE) and program.step_history
            for program in ensemble.programs.values()
        )
        np.testing.assert_array_equal(best.decoded, np.array([1, 1, 0, 0]))
        assert best.energy == pytest.approx(-1.5)


def _community_decomposer(**config):
    return CommunityDecomposer(QUBOPartitioningConfig(**config))


def _change_bqm(bqm, part):
    """Copy of ``bqm`` that differs from it only in ``part``."""
    if part == "vartype":
        return dimod.BinaryQuadraticModel(
            bqm.linear, bqm.quadratic, bqm.offset, dimod.Vartype.SPIN
        )
    if part == "label":
        return bqm.relabel_variables({3: 7}, inplace=False)
    changed = bqm.copy()
    if part == "offset":
        changed.offset += 1.0
    elif part == "linear":
        changed.add_linear(0, 1.0)
    else:
        changed.add_quadratic(*next(iter(changed.quadratic)), 1.0)
    return changed


class TestCommunityDecomposer:
    """CommunityDecomposer (structure-aware) + local-search polish."""

    def _community_problem(self, source, **kwargs):
        return BinaryOptimizationProblem(
            source,
            decomposer=_community_decomposer(max_n_variables_per_cluster=2),
            composer=hybrid.SplatComposer(),
            **kwargs,
        )

    def test_decomposer_rejects_other_configs(self):
        with pytest.raises(TypeError, match="QUBOPartitioningConfig"):
            CommunityDecomposer(GraphPartitioningConfig(max_n_nodes_per_cluster=2))

    def test_community_decompose_populates_variable_maps(self):
        problem = self._community_problem(make_known_qubo_bqm())
        sub_problems = problem.decompose()

        assert all(
            isinstance(p, BinaryOptimizationProblem) for p in sub_problems.values()
        )
        mapped = sorted(
            gi for indices in problem._variable_maps.values() for gi in indices
        )
        assert mapped == list(range(problem.initial_solution_size()))

    def test_multiview_decompose_rejects_hubo(self):
        with pytest.raises(ValueError, match="quadratic"):
            BinaryOptimizationProblem(
                HUBO_CUBIC,
                decomposer=_community_decomposer(max_n_variables_per_cluster=2),
            )

    @pytest.mark.parametrize("scale", [1.0, 1e6], ids=["unit", "large-scale"])
    @pytest.mark.parametrize(
        "partitioning",
        [
            lambda: {
                "decomposer": _community_decomposer(max_n_variables_per_cluster=2),
                "composer": hybrid.SplatComposer(),
            },
            lambda: {"decomposer": hybrid.EnergyImpactDecomposer(size=2)},
        ],
        ids=["community", "energy-impact"],
    )
    def test_local_search_polishes_candidates(self, partitioning, scale):
        base = make_known_qubo_bqm()
        scaled = dimod.BinaryQuadraticModel(
            {v: scale * b for v, b in base.linear.items()},
            {e: scale * b for e, b in base.quadratic.items()},
            0.0,
            dimod.Vartype.BINARY,
        )
        problem = BinaryOptimizationProblem(scaled, local_search=True, **partitioning())
        problem.decompose()

        raw = problem.evaluate_global_solution([1, 1, 1, 1])
        ((_, _, bits, energy),) = problem.postprocess_candidates(
            [(0.0, [1, 1, 1, 1], 1.0)]
        )
        assert energy < raw
        assert energy == pytest.approx(-1.5 * scale)
        np.testing.assert_array_equal(bits, [1, 1, 0, 0])

    def test_local_search_polishes_the_composed_solution(self, mocker):
        compose = mocker.spy(hybrid.SplatComposer, "next")
        problem = BinaryOptimizationProblem(
            make_known_qubo_bqm(),
            decomposer=hybrid.EnergyImpactDecomposer(size=2),
            composer=hybrid.SplatComposer(),
            local_search=True,
        )
        problem.decompose()

        ((_, _, bits, energy),) = problem.postprocess_candidates(
            [(0.0, [1, 1, 1, 1], 1.0)]
        )

        assert compose.called
        assert energy == pytest.approx(-1.5)
        np.testing.assert_array_equal(bits, [1, 1, 0, 0])

    @pytest.mark.parametrize("local_search", [False, True], ids=["composer", "polish"])
    def test_interaction_free_cluster_takes_its_best_response(self, local_search):
        qubo = {(i,): b for i, b in enumerate([-1.0, -1.0, -5.0, -1.0, -1.0])}
        qubo[(0, 1)] = qubo[(3, 4)] = 2.0
        problem = self._community_problem(qubo, local_search=local_search)
        problem.decompose()
        candidate = [1, 0, 0, 0, 1]

        assert problem.evaluate_global_solution(candidate) == pytest.approx(-7.0)
        ((_, _, bits, energy),) = problem.postprocess_candidates(
            [(0.0, candidate, 1.0)]
        )

        assert bits[2] == 1
        assert energy == pytest.approx(-7.0)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize(
        "decomposer",
        [
            lambda: _community_decomposer(max_n_variables_per_cluster=3),
            lambda: hybrid.EnergyImpactDecomposer(size=3),
        ],
        ids=["community", "energy-impact"],
    )
    def test_local_search_never_raises_candidate_energy(self, decomposer, seed):
        rng = np.random.default_rng(seed)
        qubo = np.triu(rng.uniform(-5.0, 5.0, size=(8, 8)))
        problem = BinaryOptimizationProblem(
            qubo, decomposer=decomposer(), local_search=True
        )
        problem.decompose()
        for _ in range(6):
            candidate = rng.integers(0, 2, 8).tolist()

            ((_, _, bits, energy),) = problem.postprocess_candidates(
                [(0.0, candidate, 1.0)]
            )

            assert energy <= problem.evaluate_global_solution(candidate)
            assert energy == pytest.approx(
                problem.evaluate_global_solution(bits.tolist())
            )

    def test_decompose_min_clusters_exceeding_n_raises(self):
        problem = BinaryOptimizationProblem(
            make_known_qubo_bqm(),
            decomposer=_community_decomposer(minimum_n_clusters=99),
            composer=hybrid.SplatComposer(),
        )
        with pytest.raises(ValueError, match="larger than the number of variables"):
            problem.decompose()

    def test_next_rolls_clusters_then_raises_end_of_stream(self):
        # KNOWN_QUBO has two disconnected 2-variable components → two clusters,
        # then the decomposer signals EndOfStream (the Unwind contract).
        decomposer = _community_decomposer(max_n_variables_per_cluster=2)
        state = hybrid.State.from_problem(make_known_qubo_bqm())

        seen = 0
        while True:
            try:
                state = decomposer.next(state, silent_rewind=False)
                seen += 1
            except EndOfStream:
                break

        assert seen == 2

    def test_decompose_splits_single_component_via_spectral(self):
        # One connected component (two interleaved blocks + weak bridge) with a
        # budget below its size forces the spectral-split branch through the full
        # decompose() wiring, not just the connected-component pre-split.
        block_a, block_b = [0, 2, 4, 6], [1, 3, 5, 7]
        q = np.zeros((8, 8))
        for blk in (block_a, block_b):
            for x in range(len(blk)):
                for y in range(x + 1, len(blk)):
                    q[blk[x], blk[y]] = -5.0
        q[6, 7] = 0.05  # weak inter-block bridge -> single component

        problem = BinaryOptimizationProblem(
            q,
            decomposer=_community_decomposer(
                max_n_variables_per_cluster=4, method="spectral"
            ),
            composer=hybrid.SplatComposer(),
        )
        sub_problems = problem.decompose()

        assert len(sub_problems) == 2
        assert all(pid[1] <= 4 for pid in sub_problems)
        mapped = sorted(
            gi for indices in problem._variable_maps.values() for gi in indices
        )
        assert mapped == list(range(8))

    def test_greedy_bit_flip_polishes_low_scale_amid_huge_coupling(self):
        # A 1e12 coupling must not desensitize the descent in the O(1) part of the
        # problem: the per-node tolerance keeps the small linear rewards live.
        bqm = dimod.BinaryQuadraticModel(
            {2: -1.0, 3: -1.0},  # O(1) rewards -> want x2 = x3 = 1
            {(0, 1): 1e12},  # huge, unrelated coupling
            0.0,
            dimod.Vartype.BINARY,
        )
        problem = BinaryOptimizationProblem(
            bqm,
            decomposer=_community_decomposer(max_n_variables_per_cluster=2),
            composer=hybrid.SplatComposer(),
        )

        bits, _energy = problem._greedy_bit_flip([0, 0, 0, 0])

        variables = list(problem._bqm.variables)
        assert bits[variables.index(2)] == 1
        assert bits[variables.index(3)] == 1

    def test_local_search_without_decomposer_raises(self):
        with pytest.raises(ValueError, match="local_search requires a decomposer"):
            BinaryOptimizationProblem(make_known_qubo_bqm(), local_search=True)

    def test_modularity_method_decomposes_single_component(self):
        block_a, block_b = [0, 2, 4, 6], [1, 3, 5, 7]
        q = np.zeros((8, 8))
        for blk in (block_a, block_b):
            for x in range(len(blk)):
                for y in range(x + 1, len(blk)):
                    q[blk[x], blk[y]] = -5.0
        q[6, 7] = 0.05

        problem = BinaryOptimizationProblem(
            q,
            decomposer=_community_decomposer(
                max_n_variables_per_cluster=4, method="modularity"
            ),
            composer=hybrid.SplatComposer(),
        )
        sub_problems = problem.decompose()

        assert all(pid[1] <= 4 for pid in sub_problems)
        mapped = sorted(
            gi for indices in problem._variable_maps.values() for gi in indices
        )
        assert mapped == list(range(8))

    def test_next_passes_through_single_variable_problem(self):
        bqm = dimod.BinaryQuadraticModel({0: -1.0}, {}, 0.0, dimod.Vartype.BINARY)
        decomposer = _community_decomposer(max_n_variables_per_cluster=2)

        out = decomposer.next(hybrid.State.from_problem(bqm), silent_rewind=False)

        assert list(out.subproblem.variables) == [0]

    @pytest.mark.parametrize(
        ("silent_rewind", "ends"),
        [(False, True), (True, False)],
        ids=["raise", "rewind"],
    )
    def test_next_on_single_variable_problem_ends_after_one_cluster(
        self, silent_rewind, ends
    ):
        bqm = dimod.BinaryQuadraticModel({0: -1.0}, {}, 0.0, dimod.Vartype.BINARY)
        decomposer = _community_decomposer(max_n_variables_per_cluster=2)
        state = decomposer.next(hybrid.State.from_problem(bqm))

        if ends:
            with pytest.raises(EndOfStream):
                decomposer.next(state, silent_rewind=silent_rewind)
        else:
            out = decomposer.next(state, silent_rewind=silent_rewind)
            assert list(out.subproblem.variables) == [0]

    def test_decompose_single_variable_problem_terminates(self, mocker):
        # Run hybrid on the main thread so the alarm can interrupt a runaway loop.
        mocker.patch("hybrid.core.thread_executor", hybrid.immediate_executor)
        problem = self._community_problem(
            dimod.BinaryQuadraticModel({0: -1}, {}, 0, "BINARY")
        )

        with fail_after(10):
            sub_problems = problem.decompose()

        assert sub_problems == {}
        ((_, _, bits, energy),) = problem.postprocess_candidates([(0.0, [1], 1.0)])
        np.testing.assert_array_equal(bits, [1])
        assert energy == pytest.approx(-1.0)

    def test_next_rewinds_to_first_cluster_by_default(self):
        decomposer = _community_decomposer(max_n_variables_per_cluster=2)
        state = hybrid.State.from_problem(make_known_qubo_bqm())

        seen = []
        for _ in range(3):
            state = decomposer.next(state)
            seen.append(set(state.subproblem.variables))

        assert seen[2] == seen[0]
        assert seen[1] != seen[0]

    def test_unwind_emits_each_cluster_of_a_dense_problem_once(self, mocker):
        # Run hybrid on the main thread so the alarm can interrupt a runaway loop.
        mocker.patch("hybrid.core.thread_executor", hybrid.immediate_executor)
        q = np.triu(np.random.default_rng(0).uniform(-1.0, 1.0, size=(30, 30)))
        bqm = dimod.BinaryQuadraticModel.from_qubo(
            {(i, j): q[i, j] for i, j in zip(*np.nonzero(q))}
        )
        unwind = hybrid.Unwind(_community_decomposer(max_n_variables_per_cluster=5))

        with fail_after(10):
            states = unwind.run(hybrid.State.from_problem(bqm)).result()

        clusters = [list(state.subproblem.variables) for state in states]
        assert all(len(cluster) <= 5 for cluster in clusters)
        assert sorted(v for cluster in clusters for v in cluster) == list(range(30))

    @pytest.mark.parametrize(
        "part", ["offset", "linear", "coupling", "vartype", "label"]
    )
    def test_next_restarts_when_the_problem_changes(self, part):
        decomposer = _community_decomposer(max_n_variables_per_cluster=2)
        bqm = make_known_qubo_bqm()
        first = decomposer.next(hybrid.State.from_problem(bqm))

        restarted = decomposer.next(first.updated(problem=_change_bqm(bqm, part)))

        assert set(restarted.subproblem.variables) == set(first.subproblem.variables)

    def test_single_variable_budget_gives_singleton_clusters(self):
        bqm = dimod.BinaryQuadraticModel(
            {0: -1.0, 1: -1.0}, {(0, 1): 2.0}, 0.0, dimod.Vartype.BINARY
        )
        problem = BinaryOptimizationProblem(
            bqm,
            decomposer=_community_decomposer(max_n_variables_per_cluster=1),
            composer=hybrid.SplatComposer(),
        )

        problem.decompose()

        assert sorted(problem._variable_maps.values()) == [[0], [1]]

    @pytest.mark.e2e
    def test_community_partitioning_e2e(self, default_test_simulator):
        """End-to-end QUBO solve via structure-aware decomposition + polish."""
        default_test_simulator.set_seed(1997)

        problem = self._community_problem(make_known_qubo_bqm(), local_search=True)
        ensemble = PartitioningProgramEnsemble(
            problem=problem,
            program_factory=QAOA,
            n_layers=2,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=15,
            backend=default_test_simulator,
            seed=1997,
        )

        ensemble.run()
        best = ensemble.aggregate_results()

        np.testing.assert_array_equal(best.decoded, np.array([1, 1, 0, 0]))
        assert best.energy == pytest.approx(-1.5)
