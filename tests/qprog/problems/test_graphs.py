# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import itertools
import warnings
from collections import Counter

import networkx as nx
import numpy as np
import pytest
import rustworkx as rx
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.hamiltonians import compute_cost_scale, x_mixer
from divi.hamiltonians._term_ops import _spo_to_qiskit_basis_gates
from divi.qprog.algorithms import QAOA
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.ensembles import (
    BeamSearchStrategy,
    HierarchicalStrategy,
    PartitioningProgramEnsemble,
)
from divi.qprog.initial_states import SuperpositionState, ZerosState
from divi.qprog.mixins import SolutionEntry
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
from divi.qprog.problems import (
    GraphPartitioningConfig,
    MaxCliqueProblem,
    MaxCutProblem,
    MaxIndependentSetProblem,
    MaxWeightCycleProblem,
    MinVertexCoverProblem,
)
from tests._helpers import exact_match
from tests.qprog._program_contracts import verify_cost_circuit
from tests.qprog.problems._helpers import (
    make_bull_graph,
    make_string_node_graph,
    seed_zero_one_best_probs,
    skip_without_pymetis,
)


def _naive_diagonal_energy(problem, solution):
    """Reference evaluate: sum Z-eigenvalues by parsing Pauli labels each call.

    Mirrors the pre-hoist implementation exactly (same term order, qubit order,
    and accumulation order) so equality with the cached path is bit-for-bit.
    """
    spo = problem._scoring_hamiltonian
    energy = 0.0
    for label, coeff in zip(spo.paulis.to_labels(), spo.coeffs):
        eigenvalue = 1.0
        for qubit, char in enumerate(reversed(label)):
            if char == "I":
                continue
            eigenvalue *= 1 - 2 * solution[qubit]
        energy += float(np.real(coeff)) * eigenvalue
    return energy


class TestEvaluateSolution:
    """Tests for problem.evaluate_global_solution on graph problems.

    Uses small graphs with analytically-known MaxCut energies so we can
    verify the Hamiltonian evaluation is correct.
    """

    @staticmethod
    def _make_problem(graph, problem_cls=MaxCutProblem):
        """Create a MaxCutProblem with partitioning config for unit-testing."""
        return problem_cls(graph, config=GraphPartitioningConfig(minimum_n_clusters=1))

    def test_evaluate_is_bit_exact_with_naive_label_sum(self):
        """The cached evaluate must equal the naive label-sum *exactly*.

        Guards the accumulation order that makes scores bit-identical (and hence
        tie-breaking deterministic). A future vectorisation that reorders the
        float ops would break this even though ``pytest.approx`` would not catch
        it. A tie-heavy symmetric graph maximises the determinism stakes.
        """
        problem = self._make_problem(nx.cycle_graph(6))
        rng = np.random.default_rng(0)
        for _ in range(200):
            solution = rng.integers(0, 2, 6).tolist()
            assert problem.evaluate_global_solution(solution) == _naive_diagonal_energy(
                problem, solution
            )

    def test_evaluate_bit_exact_for_non_maxcut_subclass(self):
        """The shared cached evaluate path is correct for non-MaxCut problems too."""
        problem = self._make_problem(nx.cycle_graph(5), MaxIndependentSetProblem)
        rng = np.random.default_rng(1)
        for _ in range(200):
            solution = rng.integers(0, 2, 5).tolist()
            assert problem.evaluate_global_solution(solution) == _naive_diagonal_energy(
                problem, solution
            )

    @pytest.mark.parametrize(
        "graph, solution, n_cut",
        [
            pytest.param(nx.cycle_graph(4), [1, 0, 1, 0], 4, id="perfect_4_cycle"),
            pytest.param(nx.cycle_graph(4), [0, 0, 0, 0], 0, id="no_cut_all_zeros"),
            pytest.param(nx.cycle_graph(4), [1, 1, 1, 1], 0, id="no_cut_all_ones"),
            pytest.param(nx.cycle_graph(4), [1, 1, 0, 0], 2, id="partial_4_cycle"),
            pytest.param(
                nx.Graph([(0, 1, {"weight": 3.0}), (1, 2, {"weight": 5.0})]),
                [1, 0, 1],
                8,
                id="weighted_sums_cut_weights",
            ),
            pytest.param(
                nx.Graph([(0, 1, {"weight": -2.0}), (1, 2)]),
                [1, 0, 1],
                -1,
                id="negative_weight_lowers_the_cut",
            ),
            pytest.param(nx.complete_graph(3), [1, 0, 0], 2, id="triangle_best_cut"),
        ],
    )
    def test_energy_is_minus_cut_weight(self, graph, solution, n_cut):
        """The MaxCut Hamiltonian's energy is minus the total weight of the cut
        edges, an unweighted edge counting once."""
        problem = self._make_problem(graph)
        assert problem.evaluate_global_solution(solution) == pytest.approx(-n_cut)

    def test_lower_energy_means_more_cuts(self):
        """Verify that more cuts produce lower (more negative) energy."""
        graph = nx.cycle_graph(4)
        problem = self._make_problem(graph)
        no_cut = problem.evaluate_global_solution([0, 0, 0, 0])
        partial_cut = problem.evaluate_global_solution([1, 1, 0, 0])
        perfect_cut = problem.evaluate_global_solution([1, 0, 1, 0])
        assert no_cut > partial_cut > perfect_cut

    @pytest.mark.parametrize("solution", [[1, 0, 1], [1, 0, 1, 0, 1]])
    def test_wrong_length_solution_raises(self, solution):
        problem = self._make_problem(nx.cycle_graph(4))
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"Expected a solution of shape (4,), got shape ({len(solution)},)."
            ),
        ):
            problem.evaluate_global_solution(solution)

    def test_non_diagonal_hamiltonian_raises(self, mocker):
        problem = self._make_problem(nx.cycle_graph(2))
        mocker.patch.object(
            type(problem),
            "cost_hamiltonian",
            new_callable=mocker.PropertyMock,
            return_value=SparsePauliOp(["ZZ", "XZ"]),
        )
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Cost Hamiltonian contains non-diagonal term 'XZ'; "
                "evaluate_global_solution requires Z-only operators."
            ),
        ):
            problem.evaluate_global_solution([0, 1])

    @pytest.mark.parametrize(
        "problem_cls",
        [MaxIndependentSetProblem, MinVertexCoverProblem, MaxCliqueProblem],
    )
    def test_vertex_subset_scores_ignore_the_mixer(self, problem_cls):
        graph = nx.bull_graph()
        constrained = problem_cls(graph, use_constrained_mixer=True)
        unconstrained = problem_cls(graph, use_constrained_mixer=False)

        for bitstring in _all_bitstrings(5):
            solution = [int(bit) for bit in bitstring]
            assert constrained.evaluate_global_solution(
                solution
            ) == unconstrained.evaluate_global_solution(solution)

    @pytest.mark.parametrize(
        "problem_cls",
        [MaxIndependentSetProblem, MinVertexCoverProblem, MaxCliqueProblem],
    )
    @pytest.mark.parametrize("graph", [nx.path_graph(4), nx.bull_graph()])
    def test_vertex_subset_scoring_prefers_the_best_feasible_set(
        self, problem_cls, graph
    ):
        problem = problem_cls(graph)
        bitstrings = list(_all_bitstrings(len(graph)))
        scores = [
            problem.evaluate_global_solution([int(bit) for bit in bits])
            for bits in bitstrings
        ]
        best = [bits for bits, score in zip(bitstrings, scores) if score == min(scores)]
        optimum = min(
            problem.compute_energy(bits)
            for bits in bitstrings
            if problem.is_feasible(bits)
        )

        assert all(problem.is_feasible(bits) for bits in best)
        assert all(problem.compute_energy(bits) == optimum for bits in best)


def _string_label_graph():
    graph = nx.Graph()
    graph.add_nodes_from(["d", "a", "c", "b"])
    graph.add_edges_from([("d", "a"), ("a", "c"), ("c", "b"), ("d", "c")])
    return graph


def _rustworkx_graph():
    graph = rx.PyGraph()
    graph.add_nodes_from(["x", "y", "z", "w", "v"])
    graph.add_edges_from([(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (2, 3, 1.0)])
    return graph


_FEASIBILITY_GRAPHS = [
    nx.path_graph(4),
    nx.cycle_graph(5),
    nx.bull_graph(),
    nx.complete_graph(4),
    nx.star_graph(5),
    _string_label_graph(),
    _rustworkx_graph(),
]


def _is_independent(graph, nodes):
    return graph.subgraph(nodes).number_of_edges() == 0


def _is_vertex_cover(graph, nodes):
    return graph.subgraph(set(graph.nodes()) - set(nodes)).number_of_edges() == 0


def _is_clique(graph, nodes):
    k = len(nodes)
    return graph.subgraph(nodes).number_of_edges() == k * (k - 1) // 2


def _nx_view(graph):
    if isinstance(graph, rx.PyGraph):
        view = nx.Graph()
        view.add_nodes_from(graph.node_indexes())
        view.add_edges_from(graph.edge_list())
        return view
    return graph


def _all_bitstrings(n):
    return ("".join(bits) for bits in itertools.product("01", repeat=n))


# (problem class, direct feasibility check, sign of energy per selected node)
_FEASIBILITY_CASES = [
    (MaxIndependentSetProblem, _is_independent, -1.0),
    (MinVertexCoverProblem, _is_vertex_cover, 1.0),
    (MaxCliqueProblem, _is_clique, -1.0),
]


@pytest.mark.parametrize("problem_cls,is_valid,sign", _FEASIBILITY_CASES)
@pytest.mark.parametrize("graph", _FEASIBILITY_GRAPHS)
def test_feasibility_and_energy_match_direct_definition(
    problem_cls, is_valid, sign, graph
):
    """Brute force over every bitstring: feasibility and energy follow the
    textbook definitions, with bit ``i`` selecting ``wire_labels[i]``."""
    problem = problem_cls(graph)
    reference = _nx_view(graph)
    labels = problem.wire_labels
    assert labels == tuple(reference.nodes())

    for bitstring in _all_bitstrings(len(labels)):
        selected = [label for label, bit in zip(labels, bitstring) if bit == "1"]
        assert problem.is_feasible(bitstring) == is_valid(reference, selected)
        assert problem.compute_energy(bitstring) == sign * len(selected)


@pytest.mark.parametrize("problem_cls,is_valid,sign", _FEASIBILITY_CASES)
def test_compute_energy_orders_feasible_solutions_like_cost_hamiltonian(
    problem_cls, is_valid, sign
):
    """On feasible bitstrings the global score is an increasing affine function of
    ``compute_energy``, so both rank solutions identically."""
    graph = nx.bull_graph()
    problem = problem_cls(graph)
    feasible = [
        bitstring
        for bitstring in _all_bitstrings(graph.number_of_nodes())
        if problem.is_feasible(bitstring)
    ]
    reference = feasible[0]
    reference_cost = problem.evaluate_global_solution([int(bit) for bit in reference])

    for bitstring in feasible:
        cost = problem.evaluate_global_solution([int(bit) for bit in bitstring])
        assert cost - reference_cost == pytest.approx(
            2 * (problem.compute_energy(bitstring) - problem.compute_energy(reference))
        )


def test_qaoa_filter_returns_only_independent_sets(
    default_test_simulator, default_optimizer
):
    """With the unconstrained mixer QAOA samples infeasible sets; filtering keeps
    only independent sets, ranked by size."""
    graph = nx.cycle_graph(5)
    problem = MaxIndependentSetProblem(graph, use_constrained_mixer=False)
    qaoa = QAOA(
        problem,
        n_layers=1,
        optimizer=default_optimizer,
        max_iterations=2,
        backend=default_test_simulator,
        seed=1997,
    )
    qaoa.run()

    measured = qaoa.get_top_solutions(n=None)
    assert any(not problem.is_feasible(sol.bitstring) for sol in measured)

    solutions = qaoa.get_top_solutions(
        n=None, feasibility="filter", include_decoded=True
    )

    assert solutions
    for sol in solutions:
        assert _is_independent(graph, sol.decoded)
        assert sol.energy == -len(sol.decoded)
    energies = [sol.energy for sol in solutions]
    assert energies == sorted(energies)


@pytest.mark.parametrize(
    "graph",
    [
        nx.Graph(
            [
                (0, 1, {"weight": 3.0}),
                (1, 2, {"weight": -2.0}),
                (2, 3),
                (3, 0),
                (2, 2, {"weight": 5.0}),
            ]
        ),
        _string_label_graph(),
        _rustworkx_graph(),
        nx.petersen_graph(),
    ],
)
def test_maxcut_compute_energy_is_minus_cut_weight(graph):
    problem = MaxCutProblem(graph)
    reference = _nx_view(graph)
    labels = problem.wire_labels

    for bitstring in _all_bitstrings(len(labels)):
        side = [label for label, bit in zip(labels, bitstring) if bit == "1"]
        assert problem.compute_energy(bitstring) == pytest.approx(
            -nx.cut_size(reference, side, weight="weight")
        )


def test_maxcut_compute_energy_rejects_wrong_width():
    with pytest.raises(ValueError, match=exact_match("Expected bitstrings of 4 bits.")):
        MaxCutProblem(nx.path_graph(4)).compute_energy("010")


def test_qaoa_filter_ranks_maxcut_samples_by_cut_weight(
    default_test_simulator, default_optimizer
):
    graph = nx.erdos_renyi_graph(6, 0.6, seed=7)
    qaoa = QAOA(
        MaxCutProblem(graph),
        n_layers=1,
        optimizer=default_optimizer,
        max_iterations=2,
        backend=default_test_simulator,
        seed=1997,
    )
    qaoa.run()

    solutions = qaoa.get_top_solutions(
        n=None, feasibility="filter", include_decoded=True
    )

    assert len(solutions) == len(qaoa.get_top_solutions(n=None))
    for sol in solutions:
        assert sol.energy == pytest.approx(-nx.cut_size(graph, sol.decoded))
    energies = [sol.energy for sol in solutions]
    assert energies == sorted(energies)


def _cycle_test_digraph():
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [
            ("a", "b", 2.0),
            ("b", "c", 3.0),
            ("c", "a", 0.5),
            ("b", "a", 4.0),
            ("c", "d", 1.5),
        ]
    )
    return graph


def _cycle_reference(problem, wires):
    """Direct cycle check and ``-Σ log w`` of the edges on ``wires``."""
    edges = [problem.metadata[wire] for wire in wires]
    chosen = nx.DiGraph(edges)
    feasible = all(
        chosen.in_degree(node) == chosen.out_degree(node) <= 1 for node in chosen
    )
    energy = -sum(np.log(problem.graph.edges[edge]["weight"]) for edge in edges)
    return feasible, energy


def test_max_weight_cycle_feasibility_and_energy_match_direct_definition():
    problem = MaxWeightCycleProblem(_cycle_test_digraph())

    for bitstring in _all_bitstrings(len(problem.wire_labels)):
        feasible, energy = _cycle_reference(problem, problem.decode_fn(bitstring))
        assert problem.is_feasible(bitstring) == feasible
        assert problem.compute_energy(bitstring) == pytest.approx(energy)


def test_max_weight_cycle_penalised_cost_vanishes_exactly_on_feasible_cycles():
    """The cost is the loss ``Σ log w + 2·compute_energy`` plus a
    penalty that is zero exactly where ``is_feasible`` holds."""
    graph = _cycle_test_digraph()
    problem = MaxWeightCycleProblem(graph)
    total = sum(np.log(w) for _, _, w in graph.edges(data="weight"))

    for bitstring in _all_bitstrings(len(problem.wire_labels)):
        cost = problem.evaluate_global_solution([int(bit) for bit in bitstring])
        loss = total + 2 * problem.compute_energy(bitstring)
        if problem.is_feasible(bitstring):
            assert cost == pytest.approx(loss)
        else:
            assert cost > loss + 1


def test_qaoa_filter_keeps_max_weight_cycles_ranked_by_log_weight(
    default_test_simulator, default_optimizer
):
    problem = MaxWeightCycleProblem(_cycle_test_digraph())
    qaoa = QAOA(
        problem,
        n_layers=1,
        cost_scale_fn=compute_cost_scale,
        optimizer=default_optimizer,
        max_iterations=2,
        backend=default_test_simulator,
        seed=1997,
    )
    qaoa.run()

    measured = qaoa.get_top_solutions(n=None)
    assert any(not problem.is_feasible(sol.bitstring) for sol in measured)

    solutions = qaoa.get_top_solutions(
        n=None, feasibility="filter", include_decoded=True
    )

    assert solutions
    for sol in solutions:
        assert _cycle_reference(problem, sol.decoded) == (
            True,
            pytest.approx(sol.energy),
        )
    energies = [sol.energy for sol in solutions]
    assert energies == sorted(energies)


@pytest.mark.parametrize("use_constrained_mixer", [True, False])
@pytest.mark.parametrize(
    "problem_cls,graph_factory",
    [
        (MaxCutProblem, lambda: nx.cycle_graph(4)),
        (MaxWeightCycleProblem, _cycle_test_digraph),
    ],
)
def test_problems_without_constrained_mixer_ignore_the_flag(
    problem_cls, graph_factory, use_constrained_mixer
):
    problem = problem_cls(graph_factory(), use_constrained_mixer=use_constrained_mixer)
    default = problem_cls(graph_factory())

    assert problem.mixer_hamiltonian == default.mixer_hamiltonian
    assert problem.cost_hamiltonian == default.cost_hamiltonian
    assert isinstance(problem.recommended_initial_state, SuperpositionState)


@pytest.mark.parametrize(
    "problem_cls",
    [MaxIndependentSetProblem, MinVertexCoverProblem, MaxCliqueProblem],
)
def test_constrained_mixer_defaults_to_true_where_supported(problem_cls):
    graph = nx.bull_graph()
    default = problem_cls(graph)
    constrained = problem_cls(graph, use_constrained_mixer=True)
    unconstrained = problem_cls(graph, use_constrained_mixer=False)

    assert default.mixer_hamiltonian == constrained.mixer_hamiltonian
    assert default.mixer_hamiltonian != unconstrained.mixer_hamiltonian
    assert type(default.recommended_initial_state) is type(
        constrained.recommended_initial_state
    )
    assert isinstance(unconstrained.recommended_initial_state, SuperpositionState)


@pytest.mark.filterwarnings("ignore:Heuristic-risk graph partitioning objective")
@pytest.mark.parametrize("use_constrained_mixer", [True, False])
@pytest.mark.parametrize(
    "problem_cls",
    [MaxIndependentSetProblem, MinVertexCoverProblem, MaxCliqueProblem],
)
def test_sub_problems_inherit_use_constrained_mixer(problem_cls, use_constrained_mixer):
    problem = problem_cls(
        nx.cycle_graph(8),
        use_constrained_mixer=use_constrained_mixer,
        config=GraphPartitioningConfig(minimum_n_clusters=2),
    )
    expected = type(problem.recommended_initial_state)

    sub_problems = problem.decompose()

    assert len(sub_problems) == 2
    assert all(
        type(sub.recommended_initial_state) is expected for sub in sub_problems.values()
    )


class TestExtendSolutionGraph:
    """Tests for problem.extend_solution on graph problems."""

    def test_sets_selected_nodes_and_zeroes_others(self):
        """Candidate's decoded nodes are set to 1; other partition nodes reset to 0."""
        graph = nx.path_graph(6)  # nodes 0-5
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(
                minimum_n_clusters=2, partitioning_algorithm="spectral"
            ),
        )
        problem.decompose()

        # Pick the first partition
        prog_id = list(problem._reverse_index_maps.keys())[0]
        reverse_map = problem._reverse_index_maps[prog_id]

        # Create a candidate that selects only the first local node
        first_local_node = list(reverse_map.keys())[0]

        initial = [0] * graph.number_of_nodes()
        result = problem.extend_solution(initial, prog_id, [first_local_node])

        # The global index for the selected node should be 1
        assert result[reverse_map[first_local_node]] == 1
        # All other partition positions should be 0
        for local_node, global_idx in reverse_map.items():
            if local_node != first_local_node:
                assert result[global_idx] == 0

    def test_resets_partition_positions_before_applying(self):
        """Pre-existing 1s in the partition's positions are cleared first."""
        graph = nx.path_graph(6)
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(
                minimum_n_clusters=2, partitioning_algorithm="spectral"
            ),
        )
        problem.decompose()

        prog_id = list(problem._reverse_index_maps.keys())[0]
        reverse_map = problem._reverse_index_maps[prog_id]

        # Start with all 1s, apply empty decoded -> all partition positions become 0
        result = problem.extend_solution([1] * graph.number_of_nodes(), prog_id, [])

        # All positions for this partition should be 0
        for global_idx in reverse_map.values():
            assert result[global_idx] == 0

    def test_does_not_mutate_input(self):
        """extend_solution returns a new list, not a mutation of the input."""
        graph = nx.path_graph(4)
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(
                minimum_n_clusters=2, partitioning_algorithm="spectral"
            ),
        )
        problem.decompose()

        prog_id = list(problem._reverse_index_maps.keys())[0]
        original = [0] * graph.number_of_nodes()

        result = problem.extend_solution(original, prog_id, [])

        assert result is not original
        assert original == [0] * graph.number_of_nodes()


class TestDecomposeGraph:
    def test_decompose_builds_maxcut_subproblems_covering_every_node(self):
        problem = MaxCutProblem(
            nx.cycle_graph(10),
            config=GraphPartitioningConfig(
                minimum_n_clusters=2, partitioning_algorithm="kernighan_lin"
            ),
        )

        sub_problems = problem.decompose()

        assert len(sub_problems) == 2
        assert all(type(sub) is MaxCutProblem for sub in sub_problems.values())
        assert set(problem._reverse_index_maps) == set(sub_problems)
        all_original_nodes = set()
        for prog_id in sub_problems:
            all_original_nodes |= set(problem._reverse_index_maps[prog_id].values())
        assert all_original_nodes == set(problem.graph.nodes())

    @pytest.mark.parametrize("backend", ["nx", "rx"])
    def test_decompose_carries_edge_weights_into_sub_problems(self, backend):
        weights = {
            frozenset((u, v)): 1.0 + u + 2 * v for u, v in nx.cycle_graph(8).edges
        }
        if backend == "nx":
            graph = nx.Graph()
            graph.add_weighted_edges_from(
                (*sorted(edge), weight) for edge, weight in weights.items()
            )
        else:
            graph = rx.PyGraph()
            graph.add_nodes_from(range(8))
            graph.add_edges_from(
                [(*sorted(edge), weight) for edge, weight in weights.items()]
            )
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(
                minimum_n_clusters=2, partitioning_algorithm="kernighan_lin"
            ),
        )

        for prog_id, sub in problem.decompose().items():
            reverse = problem._reverse_index_maps[prog_id]
            for bitstring in _all_bitstrings(len(reverse)):
                bits = [int(bit) for bit in bitstring]
                expected = -sum(
                    weights[frozenset((reverse[u], reverse[v]))]
                    for u, v in _nx_view(sub.graph).edges
                    if bits[u] != bits[v]
                )
                assert sub.evaluate_global_solution(bits) == pytest.approx(expected)

    @skip_without_pymetis
    def test_partitions_are_placed_next_to_those_they_couple_to(self):
        # Triangles A, B and C, chained A–C–B: B never touches A.
        graph = nx.disjoint_union_all([nx.complete_graph(3)] * 3)
        graph.add_edges_from([(0, 6), (1, 7), (6, 3), (7, 4)])
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(
                max_n_nodes_per_cluster=3, partitioning_algorithm="metis"
            ),
        )
        prog_ids = list(problem.decompose())
        assert sorted(
            sorted(problem._reverse_index_maps[pid].values()) for pid in prog_ids
        ) == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]

        for order in (prog_ids, prog_ids[::-1]):
            seen: set = set()
            for pid in problem.order_partitions(order):
                nodes = set(problem._reverse_index_maps[pid].values())
                assert not seen or any(
                    graph.has_edge(u, v) for u in nodes for v in seen
                )
                seen |= nodes

    def test_decompose_raises_without_partitioning_config(self):
        graph = nx.complete_graph(6)
        problem = MaxCutProblem(graph)

        with pytest.raises(ValueError, match="Cannot decompose"):
            problem.decompose()


class TestPartitioningWarnings:
    def test_warns_for_max_clique(self):
        graph = nx.cycle_graph(6)
        problem = MaxCliqueProblem(
            graph,
            config=GraphPartitioningConfig(minimum_n_clusters=2),
        )

        with pytest.warns(UserWarning, match="Heuristic-risk"):
            problem.decompose()

    def test_warns_for_max_independent_set(self):
        graph = nx.cycle_graph(6)
        problem = MaxIndependentSetProblem(
            graph,
            config=GraphPartitioningConfig(minimum_n_clusters=2),
        )

        with pytest.warns(UserWarning, match="Heuristic-risk"):
            problem.decompose()

    def test_warns_for_min_vertex_cover(self):
        graph = nx.cycle_graph(6)
        problem = MinVertexCoverProblem(
            graph,
            config=GraphPartitioningConfig(minimum_n_clusters=2),
        )

        with pytest.warns(UserWarning, match="Heuristic-risk"):
            problem.decompose()

    def test_no_warning_for_maxcut(self):
        graph = nx.cycle_graph(6)
        problem = MaxCutProblem(
            graph,
            config=GraphPartitioningConfig(minimum_n_clusters=2),
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            problem.decompose()


def test_returns_number_of_nodes():
    graph = nx.cycle_graph(7)
    problem = MaxCutProblem(graph)

    assert problem.initial_solution_size() == graph.number_of_nodes()


def _clique_conflict_qubits(edges, selected):
    adjacent = {(min(u, v), max(u, v)) for u, v in edges}
    return (
        qubit
        for pair in itertools.combinations(sorted(selected), 2)
        if pair not in adjacent
        for qubit in pair
    )


def _independent_set_conflict_qubits(edges, selected):
    return (
        qubit
        for edge in edges
        if all(end in selected for end in edge)
        for qubit in edge
    )


def _vertex_cover_conflict_qubits(edges, selected):
    return (
        qubit
        for edge in edges
        if not any(end in selected for end in edge)
        for qubit in set(edge)
    )


def _repair_by_recounting(conflict_qubits, adds_qubits, graph, selected):
    """Reference greedy repair: recount every conflict each round, pick the
    qubit with the largest count (lowest position on ties)."""
    edges = list(graph.edges())
    selected = set(selected)
    while True:
        counts = Counter(conflict_qubits(edges, selected))
        if not counts:
            return selected
        pick = max(counts, key=lambda qubit: (counts[qubit], -qubit))
        if adds_qubits:
            selected.add(pick)
        else:
            selected.discard(pick)


class TestPostprocessCandidatesGraph:
    @pytest.mark.parametrize(
        "problem_cls, conflict_qubits, adds_qubits",
        [
            (MaxIndependentSetProblem, _independent_set_conflict_qubits, False),
            (MinVertexCoverProblem, _vertex_cover_conflict_qubits, True),
            (MaxCliqueProblem, _clique_conflict_qubits, False),
        ],
        ids=["mis", "mvc", "clique"],
    )
    def test_repair_matches_recounting_every_round(
        self, problem_cls, conflict_qubits, adds_qubits
    ):
        graph = nx.gnp_random_graph(16, 0.3, seed=3)
        graph.add_edge(5, 5)
        problem = problem_cls(graph)
        rng = np.random.default_rng(0)

        for _ in range(25):
            selected = set(np.flatnonzero(rng.random(16) < 0.6).tolist())
            assert problem._repair_selection(selected) == _repair_by_recounting(
                conflict_qubits, adds_qubits, graph, selected
            )

    def test_returns_node_indices_and_energy(self):
        graph = nx.path_graph(4)
        problem = MaxCutProblem(graph)

        entry = problem.postprocess_candidates([(-5.0, [1, 0, 1, 0], 0.5)])[0]

        assert entry == SolutionEntry("1010", 0.5, [0, 2], -5.0)

    def test_all_zeros_returns_empty(self):
        graph = nx.path_graph(3)
        problem = MaxCutProblem(graph)

        entry = problem.postprocess_candidates([(0.0, [0, 0, 0], 1.0)])[0]

        assert entry == SolutionEntry("000", 1.0, [], 0.0)

    def test_formats_multiple_results(self):
        graph = nx.path_graph(4)
        problem = MaxCutProblem(graph)

        results = [(-5.0, [1, 0, 1, 0], 0.25), (-3.0, [0, 1, 0, 1], 0.75)]
        formatted = problem.postprocess_candidates(results)

        assert formatted == [
            SolutionEntry("1010", 0.25, [0, 2], -5.0),
            SolutionEntry("0101", 0.75, [1, 3], -3.0),
        ]

    def test_candidates_of_one_solution_sum_their_probabilities(self):
        problem = MaxCutProblem(nx.path_graph(4))

        formatted = problem.postprocess_candidates(
            [(-5.0, [1, 0, 1, 0], 0.25), (-5.0, [1, 0, 1, 0], 0.5)]
        )

        assert formatted == [SolutionEntry("1010", 0.75, [0, 2], -5.0)]

    @pytest.mark.parametrize(
        "problem_cls, candidate, objective",
        [
            pytest.param(MaxIndependentSetProblem, [1, 1, 1, 1], -2.0, id="mis"),
            pytest.param(MinVertexCoverProblem, [0, 0, 0, 0], 2.0, id="mvc"),
            pytest.param(MaxCliqueProblem, [1, 1, 1, 1], -2.0, id="clique"),
        ],
    )
    def test_infeasible_candidates_are_repaired_greedily(
        self, problem_cls, candidate, objective
    ):
        problem = problem_cls(nx.path_graph(4))

        (entry, *rest) = problem.postprocess_candidates([(0.0, candidate, 1.0)])

        assert not rest
        assert problem.is_feasible(entry.bitstring)
        assert problem.decode_fn(entry.bitstring) == entry.decoded
        assert entry.energy == objective

    @pytest.mark.parametrize(
        "problem_cls, candidate",
        [
            (MaxIndependentSetProblem, [1, 1, 0, 0]),
            (MinVertexCoverProblem, [0, 0, 0, 0]),
            (MaxCliqueProblem, [1, 1, 1, 1]),
        ],
    )
    def test_strict_drops_infeasible_candidates(self, problem_cls, candidate):
        problem = problem_cls(nx.path_graph(4))

        assert (
            problem.postprocess_candidates([(0.0, candidate, 1.0)], strict=True) == []
        )

    def test_feasible_candidates_are_ranked_by_objective_and_merged(self):
        problem = MaxIndependentSetProblem(nx.path_graph(5))

        results = problem.postprocess_candidates(
            [
                (0.0, [0, 1, 0, 1, 0], 0.5),
                (0.0, [1, 0, 1, 0, 1], 0.125),
                (0.0, [1, 0, 1, 0, 1], 0.25),
            ],
            strict=True,
        )

        assert results == [
            SolutionEntry("10101", 0.375, [0, 2, 4], -3.0),
            SolutionEntry("01010", 0.5, [1, 3], -2.0),
        ]

    @pytest.mark.parametrize(
        "problem_cls, better_bit",
        [
            pytest.param(MaxIndependentSetProblem, "1", id="mis"),
            pytest.param(MinVertexCoverProblem, "0", id="mvc"),
            pytest.param(MaxCliqueProblem, "1", id="clique"),
        ],
    )
    def test_repair_ranking_ends_where_no_single_node_improves(
        self, problem_cls, better_bit
    ):
        graph = nx.gnp_random_graph(8, 0.4, seed=3)
        graph.add_node(8)
        graph.add_edge(5, 5)
        problem = problem_cls(graph)

        for bits in itertools.product("01", repeat=9):
            sample = "".join(bits)
            (entry,) = problem._rank_feasible(
                [(sample, 1.0)], "repair", problem.decode_fn
            )
            final = entry.bitstring

            assert problem.is_feasible(final)
            assert entry.energy == problem.compute_energy(final)
            if problem.is_feasible(sample):
                assert entry.energy <= problem.compute_energy(sample)
            assert not any(
                problem.is_feasible(final[:q] + better_bit + final[q + 1 :])
                for q in range(9)
                if final[q] != better_bit
            )

    def test_repaired_candidates_merge_with_the_feasible_solution_they_become(self):
        problem = MaxIndependentSetProblem(nx.path_graph(4))
        repaired = problem.postprocess_candidates([(0.0, [1, 1, 1, 0], 1.0)])[0]

        results = problem.postprocess_candidates(
            [
                (0.0, [1, 1, 1, 0], 0.25),
                (0.0, [int(bit) for bit in repaired.bitstring], 0.5),
            ]
        )

        assert [entry.bitstring for entry in results] == [repaired.bitstring]
        assert results[0].prob == 0.75


class TestGraphInput:
    def test_graph_problem_builds_cost_circuit(
        self, default_test_simulator, default_optimizer
    ):
        qaoa_problem = QAOA(
            MaxCliqueProblem(make_bull_graph(), use_constrained_mixer=True),
            n_layers=1,
            optimizer=default_optimizer,
            backend=default_test_simulator,
        )

        verify_cost_circuit(qaoa_problem)

    def test_graph_unsupported_initial_state(self, dummy_simulator, default_optimizer):
        with pytest.raises(
            TypeError, match="initial_state must be an InitialState instance or None"
        ):
            QAOA(
                MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
                initial_state="Bell",
                backend=dummy_simulator,
                optimizer=default_optimizer,
            )

    def test_graph_initial_state_recommended(self, dummy_simulator, default_optimizer):
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

        assert isinstance(qaoa_problem.initial_state, ZerosState)

    def test_graph_initial_state_superposition(
        self, dummy_simulator, default_optimizer
    ):
        qaoa_problem = QAOA(
            MaxCliqueProblem(nx.bull_graph(), use_constrained_mixer=True),
            initial_state=SuperpositionState(),
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

        assert isinstance(qaoa_problem.initial_state, SuperpositionState)
        # SuperpositionState seeds each qubit with a Hadamard; verify via DAG.
        _, dag = qaoa_problem.cost_circuit.circuit_bodies[0]
        n_hadamards = sum(1 for n in dag.op_nodes() if n.op.name == "h")
        assert n_hadamards >= nx.bull_graph().number_of_nodes()

    def test_perform_final_computation_extracts_correct_solution(
        self, mocker, dummy_simulator
    ):
        G = make_bull_graph()
        qaoa_problem = QAOA(
            MaxCliqueProblem(G, use_constrained_mixer=True),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        # Simulate post-run state: trained params + measurement results
        qaoa_problem._best_params = np.zeros(qaoa_problem.n_layers * 2)
        qaoa_problem._results["best_probs"] = {
            "0_NoMitigation:0_0": {"11001": 0.1444, "00101": 0.0526}
        }

        # Patch measurement to do nothing (since we set probs manually)
        mocker.patch.object(qaoa_problem, "_run_solution_measurement_for")

        qaoa_problem.sample_solution()

        # Should extract bitstring "11001"
        top = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0]
        assert top.decoded == [0, 1, 4]

    @pytest.mark.e2e
    def test_graph_qaoa_e2e_solution(
        self, gradient_free_optimizer, default_test_simulator
    ):
        G = nx.bull_graph()

        default_test_simulator.set_seed(1997)

        qaoa_problem = QAOA(
            MaxCliqueProblem(G, use_constrained_mixer=True),
            n_layers=1,
            optimizer=gradient_free_optimizer,
            max_iterations=10,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem.run()

        assert all(
            len(bitstring) == G.number_of_nodes()
            for probs_dict in qaoa_problem.best_probs.values()
            for bitstring in probs_dict.keys()
        )

        top = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0]
        assert set(top.decoded) == nx.algorithms.approximation.max_clique(G)

    @pytest.mark.e2e
    def test_graph_qaoa_e2e_checkpointing_resume(
        self, checkpointing_optimizer, default_test_simulator, tmp_path
    ):
        """Test QAOA e2e with checkpointing and multiple resume cycles.

        Tests checkpoint infrastructure (multiple save/load cycles) with all checkpointing-capable
        optimizers to verify their nuanced checkpoint handling (CMAES generator reinit, DE pop handling).
        """
        G = nx.bull_graph()
        checkpoint_dir = tmp_path / "checkpoint_test"
        default_test_simulator.set_seed(1997)

        max_clique_problem = MaxCliqueProblem(G, use_constrained_mixer=True)

        # First run: iterations 1-3
        qaoa_problem1 = QAOA(
            max_clique_problem,
            n_layers=1,
            optimizer=checkpointing_optimizer,
            max_iterations=3,
            backend=default_test_simulator,
            seed=1997,
        )
        qaoa_problem1.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir)
        )
        assert qaoa_problem1.current_iteration == 3

        # Verify checkpoint was created
        checkpoint_path = checkpoint_dir / "checkpoint_003"
        assert checkpoint_path.exists()
        assert (checkpoint_path / "program_state.json").exists()

        # Store state from first run for comparison
        first_run_iteration = qaoa_problem1.current_iteration
        first_run_losses_count = len(qaoa_problem1.losses_history)

        # Second run: resume and run iterations 4-6
        qaoa_problem2 = QAOA.load_state(
            checkpoint_dir,
            backend=default_test_simulator,
            problem=max_clique_problem,
            n_layers=1,
        )

        # Verify loaded state matches first run
        assert qaoa_problem2.current_iteration == first_run_iteration
        assert len(qaoa_problem2.losses_history) == first_run_losses_count

        qaoa_problem2.max_iterations = 6
        qaoa_problem2.run(
            checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir)
        )
        assert qaoa_problem2.current_iteration == 6
        assert (checkpoint_dir / "checkpoint_006").exists()

        # Third run: resume and run iterations 7-10
        qaoa_problem3 = QAOA.load_state(
            checkpoint_dir,
            backend=default_test_simulator,
            problem=max_clique_problem,
            n_layers=1,
        )
        assert qaoa_problem3.current_iteration == 6
        qaoa_problem3.max_iterations = 10
        qaoa_problem3.run()
        assert qaoa_problem3.current_iteration == 10

        # Verify final results are correct
        assert all(
            len(bitstring) == G.number_of_nodes()
            for probs_dict in qaoa_problem3.best_probs.values()
            for bitstring in probs_dict.keys()
        )
        top = qaoa_problem3.get_top_solutions(n=1, include_decoded=True)[0]
        assert set(top.decoded) == nx.algorithms.approximation.max_clique(G)

    def test_string_node_labels_bitstring_length(self, mocker, dummy_simulator):
        """Test that graphs with string node labels produce correct bitstring lengths."""
        G = nx.Graph()
        G.add_nodes_from(["0", "1", "2", "3"])
        G.add_edges_from([("0", "1"), ("1", "2"), ("2", "3")])

        qaoa_problem = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        # Verify circuit_wires are correctly set up with string node labels
        assert len(qaoa_problem._circuit_wires) == G.number_of_nodes()
        assert all(wire in G.nodes() for wire in qaoa_problem._circuit_wires)

        # Mock optimizer and measurement to skip expensive circuit execution
        mock_result = mocker.MagicMock()
        mock_result.x, mock_result.fun, mock_result.nfev, mock_result.njev = (
            np.array([[0.1, 0.2]]),
            0.5,
            1,
            0,
        )
        mocker.patch.object(
            qaoa_problem.optimizer, "optimize", return_value=mock_result
        )

        # Mock best_probs with bitstrings of correct length (4 bits for 4 nodes)
        n_nodes = G.number_of_nodes()
        mock_probs = {"0_0": {f"{i:0{n_nodes}b}": 0.25 for i in range(4)}}

        def measure(_param_sets, *, backend=None):
            qaoa_problem._results["best_probs"] = mock_probs

        mocker.patch.object(
            qaoa_problem, "_run_solution_measurement_for", side_effect=measure
        )

        qaoa_problem.run()

        # Verify all bitstrings have the correct length
        assert all(
            len(bitstring) == n_nodes
            for probs_dict in qaoa_problem.best_probs.values()
            for bitstring in probs_dict.keys()
        )

    def test_string_node_labels_solution_mapping(self, mocker, dummy_simulator):
        """Test that solution correctly maps to string node labels."""
        G = nx.Graph()
        G.add_nodes_from(["a", "b", "c"])
        G.add_edges_from([("a", "b"), ("b", "c")])

        qaoa_problem = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        qaoa_problem._best_params = np.zeros(qaoa_problem.n_layers * 2)
        qaoa_problem._results["best_probs"] = {
            "0_NoMitigation:0_0": {"101": 0.6, "010": 0.4}
        }
        mocker.patch.object(qaoa_problem, "_run_solution_measurement_for")

        qaoa_problem.sample_solution()

        solution = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0].decoded
        assert all(isinstance(node, str) for node in solution)
        assert len(solution) == 2
        assert all(node in G.nodes() for node in solution)

    def test_string_node_labels_circuit_wires(self, dummy_simulator):
        """Test that circuit_wires correctly uses Hamiltonian wire labels."""
        G = nx.Graph()
        G.add_nodes_from(["x", "y", "z"])
        G.add_edges_from([("x", "y"), ("y", "z")])

        qaoa_problem = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        assert isinstance(qaoa_problem._circuit_wires, tuple)
        assert len(qaoa_problem._circuit_wires) == G.number_of_nodes()
        assert all(wire in G.nodes() for wire in qaoa_problem._circuit_wires)
        assert all(isinstance(wire, str) for wire in qaoa_problem._circuit_wires)

    def test_mixed_type_node_labels(self, mocker, dummy_simulator):
        """Test that graphs with mixed type node labels work correctly."""
        G = nx.Graph()
        G.add_nodes_from([0, "1", 2, "3"])
        G.add_edges_from([(0, "1"), ("1", 2), (2, "3")])

        qaoa_problem = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
            max_iterations=1,
            backend=dummy_simulator,
        )

        assert len(qaoa_problem._circuit_wires) == G.number_of_nodes()
        assert all(wire in G.nodes() for wire in qaoa_problem._circuit_wires)

        qaoa_problem._best_params = np.zeros(qaoa_problem.n_layers * 2)
        qaoa_problem._results["best_probs"] = {
            "0_NoMitigation:0_0": {"1010": 0.5, "0101": 0.5}
        }
        mocker.patch.object(qaoa_problem, "_run_solution_measurement_for")

        qaoa_problem.sample_solution()

        solution = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0].decoded
        assert len(solution) == 2
        assert all(node in G.nodes() for node in solution)

    @pytest.mark.e2e
    def test_string_node_labels_e2e(self, default_test_simulator):
        """End-to-end test with string node labels."""
        G = make_string_node_graph()

        default_test_simulator.set_seed(1997)

        qaoa_problem = QAOA(
            MaxCutProblem(G),
            n_layers=1,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=5,
            backend=default_test_simulator,
            seed=1997,
        )

        qaoa_problem.run()

        assert all(
            len(bitstring) == G.number_of_nodes()
            for probs_dict in qaoa_problem.best_probs.values()
            for bitstring in probs_dict.keys()
        )
        solution = qaoa_problem.get_top_solutions(n=1, include_decoded=True)[0].decoded
        assert all(isinstance(node, str) for node in solution)
        assert all(node in G.nodes() for node in solution)


_GRAPH = nx.erdos_renyi_graph(15, 0.2, seed=1997)
_PARTITIONING_CONFIG = GraphPartitioningConfig(
    minimum_n_clusters=2, partitioning_algorithm="spectral"
)
_PROBLEM = MaxCutProblem(_GRAPH, config=_PARTITIONING_CONFIG)
_ENSEMBLE_ARGS = {
    "problem": _PROBLEM,
    "program_factory": QAOA,
    "n_layers": 1,
    "optimizer": ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
    "max_iterations": 10,
}


@pytest.fixture
def ensemble_args(dummy_simulator):
    return {**_ENSEMBLE_ARGS, "backend": dummy_simulator}


@pytest.fixture
def graph_ensemble(ensemble_args):
    return PartitioningProgramEnsemble(**ensemble_args)


def test_each_partition_gets_its_own_cost_scale(ensemble_args):
    ensemble = PartitioningProgramEnsemble(
        **ensemble_args, cost_scale_fn=compute_cost_scale
    )
    ensemble.create_programs()

    programs = list(ensemble.programs.values())

    scales = [program.cost_scale for program in programs]
    assert scales == [compute_cost_scale(p.cost_hamiltonian) for p in programs]
    assert len(set(scales)) > 1


def _seed_second_partition_all_ones(ensemble):
    """Seed partition 1 with all-ones and every other partition with all-zeros.

    Returns the set of global node indices owned by partition 1 (the expected
    aggregated solution).
    """
    prog_keys = list(ensemble.programs.keys())
    for i, key in enumerate(prog_keys):
        n_qubits = ensemble.programs[key].n_qubits
        bit = "1" if i == 1 else "0"
        ensemble.programs[key]._results["best_probs"] = {"tag": {bit * n_qubits: 1.0}}
        ensemble.programs[key]._losses_history = [{"dummy_loss": 0.0}]
    return set(ensemble._problem._reverse_index_maps[prog_keys[1]].values())


def _sparse_int_label_graph():
    return nx.relabel_nodes(
        nx.erdos_renyi_graph(12, 0.35, seed=7), lambda n: 10 * n + 3
    )


def _string_label_gnp_graph():
    return nx.relabel_nodes(nx.erdos_renyi_graph(12, 0.35, seed=7), lambda n: f"v{n}")


def _rx_holed_gnp_graph():
    graph = rx.undirected_gnp_random_graph(13, 0.35, seed=7)
    for index in graph.node_indexes():
        graph[index] = f"payload{index}"
    graph.remove_node(5)
    return graph


@pytest.mark.parametrize(
    "make_graph",
    [_sparse_int_label_graph, _string_label_gnp_graph, _rx_holed_gnp_graph],
    ids=["nx-int-labels", "nx-string-labels", "rx-indices"],
)
def test_partitioned_solution_names_nodes_like_unpartitioned(
    make_graph, dummy_simulator
):
    """An aggregated partitioned solution reports the same node ids that the
    unpartitioned problem decodes from the same bit assignment."""
    graph = make_graph()
    problem = MaxCutProblem(
        graph, config=GraphPartitioningConfig(max_n_nodes_per_cluster=5)
    )
    ensemble = PartitioningProgramEnsemble(
        **{**_ENSEMBLE_ARGS, "problem": problem, "backend": dummy_simulator}
    )
    ensemble.create_programs()
    expected_nodes = _seed_second_partition_all_ones(ensemble)

    best = ensemble.aggregate_results()

    unpartitioned = MaxCutProblem(graph)
    bitstring = "".join(
        "1" if node in expected_nodes else "0" for node in unpartitioned.wire_labels
    )
    assert best.bitstring == bitstring
    assert best.decoded == unpartitioned.decode_fn(bitstring)
    assert set(best.decoded) == expected_nodes


class TestGraphPartitioningEnsemble:
    def test_correct_number_of_programs_created(self, graph_ensemble):
        graph_ensemble.create_programs()

        assert len(graph_ensemble.programs) >= _PARTITIONING_CONFIG.minimum_n_clusters

    def test_results_aggregated_correctly(self, graph_ensemble):
        graph_ensemble.create_programs()
        expected_nodes = _seed_second_partition_all_ones(graph_ensemble)

        best = graph_ensemble.aggregate_results()

        assert set(best.decoded) == expected_nodes
        assert isinstance(best.energy, float)
        assert best.prob == pytest.approx(1.0)
        assert len(best.bitstring) == _GRAPH.number_of_nodes()

    def test_get_top_solutions_numerical_correctness(self, graph_ensemble):
        """Verify that get_top_solutions returns correctly ranked, distinct solutions."""
        graph_ensemble.create_programs()
        seed_zero_one_best_probs(graph_ensemble, 0.3, 0.7)

        n_expected = 2 ** len(graph_ensemble.programs)

        results = graph_ensemble.get_top_solutions(
            n=n_expected,
            strategy=BeamSearchStrategy(
                beam_width=n_expected, n_partition_candidates=n_expected
            ),
        )

        assert len(results) == n_expected
        assert all(isinstance(r, SolutionEntry) for r in results)

        problem = graph_ensemble._problem
        graph_nodes = set(_GRAPH.nodes())
        for entry in results:
            assert isinstance(entry.decoded, list)
            assert isinstance(entry.energy, float)
            assert set(entry.decoded).issubset(graph_nodes)
            assert len(entry.bitstring) == _GRAPH.number_of_nodes()
            assert problem.decode_fn(entry.bitstring) == entry.decoded

        energies = [entry.energy for entry in results]
        assert energies == sorted(energies)

        solution_tuples = [tuple(sorted(entry.decoded)) for entry in results]
        assert len(set(solution_tuples)) == len(results)
        assert sum(entry.prob for entry in results) == pytest.approx(1.0)

    def test_get_top_solutions_matches_aggregate_results(self, graph_ensemble):
        """The best solution from get_top_solutions matches aggregate_results."""
        graph_ensemble.create_programs()
        expected_nodes = _seed_second_partition_all_ones(graph_ensemble)

        results = graph_ensemble.get_top_solutions(
            n=1, strategy=BeamSearchStrategy(beam_width=1)
        )
        assert len(results) == 1
        assert set(results[0].decoded) == expected_nodes
        assert isinstance(results[0].energy, float)

    def test_get_top_solutions_hierarchical_matches_beam(self, graph_ensemble):
        """HierarchicalStrategy runs through the graph post-processing path and, on
        the (disjoint) partitions divi produces, returns the same ranked solutions
        as beam search."""
        graph_ensemble.create_programs()
        seed_zero_one_best_probs(graph_ensemble, 0.3, 0.7)

        n_expected = 2 ** len(graph_ensemble.programs)

        beam = graph_ensemble.get_top_solutions(
            n=n_expected,
            strategy=BeamSearchStrategy(
                beam_width=n_expected, n_partition_candidates=n_expected
            ),
        )
        hier = graph_ensemble.get_top_solutions(
            n=n_expected,
            strategy=HierarchicalStrategy(
                group_size=2, k_per_partition=n_expected, max_per_group=n_expected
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


def _seed_partitions_selecting(ensemble, selected_nodes):
    """Seed each program with the one bitstring selecting ``selected_nodes``."""
    for prog_id, program in ensemble.programs.items():
        reverse = ensemble._problem._reverse_index_maps[prog_id]
        bitstring = "".join(
            "1" if reverse[local] in selected_nodes else "0"
            for local in range(program.n_qubits)
        )
        program._results["best_probs"] = {"tag": {bitstring: 1.0}}
        program._losses_history = [{"dummy_loss": 0.0}]


_SPLIT_PATH_CONFIG = GraphPartitioningConfig(
    minimum_n_clusters=2, partitioning_algorithm="kernighan_lin"
)


@pytest.mark.filterwarnings("ignore:Heuristic-risk graph partitioning objective")
class TestPartitionedFeasibility:
    """Partitions that are each feasible can still combine into an infeasible set."""

    @pytest.mark.parametrize(
        "problem_cls, selected, is_valid",
        [
            pytest.param(MaxIndependentSetProblem, {1, 2}, _is_independent, id="mis"),
            pytest.param(MinVertexCoverProblem, {0, 3}, _is_vertex_cover, id="mvc"),
            pytest.param(MaxCliqueProblem, {0, 1, 2, 3}, _is_clique, id="clique"),
        ],
    )
    def test_aggregated_solution_is_feasible(
        self, problem_cls, selected, is_valid, dummy_simulator
    ):
        graph = nx.path_graph(4)
        ensemble = PartitioningProgramEnsemble(
            **{
                **_ENSEMBLE_ARGS,
                "problem": problem_cls(graph, config=_SPLIT_PATH_CONFIG),
                "backend": dummy_simulator,
            }
        )
        ensemble.create_programs()
        _seed_partitions_selecting(ensemble, selected)

        best = ensemble.aggregate_results()

        assert is_valid(graph, best.decoded)
        assert best.energy == ensemble._problem.compute_energy(best.bitstring)
        assert ensemble._problem.decode_fn(best.bitstring) == best.decoded
        assert ensemble.get_top_solutions(n=1, strict=True) == []

    @skip_without_pymetis
    def test_regular_graph_aggregation_with_metis_is_feasible(self, dummy_simulator):
        graph = nx.random_regular_graph(3, 12, seed=1)
        problem = MaxIndependentSetProblem(
            graph,
            config=GraphPartitioningConfig(
                max_n_nodes_per_cluster=4, partitioning_algorithm="metis"
            ),
        )
        ensemble = PartitioningProgramEnsemble(
            **{**_ENSEMBLE_ARGS, "problem": problem, "backend": dummy_simulator}
        )
        ensemble.create_programs()
        _seed_partitions_selecting(ensemble, set(graph.nodes))

        best = ensemble.aggregate_results()

        assert _is_independent(graph, best.decoded)


@pytest.mark.filterwarnings("ignore:Heuristic-risk graph partitioning objective")
class TestIsolatedNodes:
    """Degree-0 nodes sit outside every partition and take their trivial value."""

    @staticmethod
    def _decompose_path_and_lone_node(problem_cls, self_loop=False):
        graph = nx.path_graph(4)
        graph.add_node(4)
        if self_loop:
            graph.add_edge(4, 4)
        problem = problem_cls(graph, config=_SPLIT_PATH_CONFIG)
        problem.decompose()
        return problem, next(iter(problem._reverse_index_maps))

    @pytest.mark.parametrize(
        "problem_cls, candidate, expected",
        [
            (MinVertexCoverProblem, [0, 1, 1, 0, 0], [1, 2, 4]),
            (MaxIndependentSetProblem, [1, 0, 1, 0, 1], [0, 2]),
        ],
    )
    def test_node_with_only_a_self_loop_takes_the_value_its_loop_forces(
        self, problem_cls, candidate, expected
    ):
        problem, _ = self._decompose_path_and_lone_node(problem_cls, self_loop=True)

        ((_, _, nodes, _),) = problem.postprocess_candidates(
            [(0.0, candidate, 1.0)], strict=True
        )

        assert nodes == expected

    @pytest.mark.parametrize(
        "problem_cls, value",
        [
            (MaxCutProblem, 0),
            (MaxIndependentSetProblem, 1),
            (MinVertexCoverProblem, 0),
            (MaxCliqueProblem, 0),
        ],
    )
    def test_extend_and_evaluate_set_the_trivial_value(self, problem_cls, value):
        problem, prog_id = self._decompose_path_and_lone_node(problem_cls)

        assert all(
            4 not in mapping.values()
            for mapping in problem._reverse_index_maps.values()
        )
        extended = problem.extend_solution([1 - value] * 5, prog_id, [])
        assert extended[4] == value
        base = [0, 1, 0, 1, value]
        assert problem.evaluate_global_solution(
            base[:4] + [1 - value]
        ) == problem.evaluate_global_solution(base)

    @pytest.mark.parametrize(
        "problem_cls",
        [MaxIndependentSetProblem, MinVertexCoverProblem, MaxCliqueProblem],
    )
    def test_skipping_every_partition_still_fills_the_isolated_node(
        self, problem_cls, dummy_simulator
    ):
        graph = nx.path_graph(4)
        graph.add_node(4)
        problem = problem_cls(graph, config=_SPLIT_PATH_CONFIG)
        ensemble = PartitioningProgramEnsemble(
            **{**_ENSEMBLE_ARGS, "problem": problem, "backend": dummy_simulator}
        )
        ensemble.create_programs()
        _seed_partitions_selecting(ensemble, set(range(4)))
        all_skipped = problem.postprocess_candidates([(0.0, [0] * 5, 1.0)])[0]

        entries = ensemble.get_top_solutions(
            n=None, strategy=BeamSearchStrategy(allow_skip=True)
        )

        assert all_skipped.decoded in [entry.decoded for entry in entries]

    @pytest.mark.parametrize(
        "problem_cls, expected",
        [
            (MaxIndependentSetProblem, [0, 2, 4]),
            (MinVertexCoverProblem, [1, 2]),
            (MaxCliqueProblem, [4]),
        ],
    )
    def test_postprocess_sets_the_trivial_value(self, problem_cls, expected):
        problem, _ = self._decompose_path_and_lone_node(problem_cls)
        candidate = {
            MaxIndependentSetProblem: [1, 0, 1, 0, 0],
            MinVertexCoverProblem: [0, 1, 1, 0, 1],
            MaxCliqueProblem: [0, 0, 0, 0, 0],
        }[problem_cls]

        ((_, _, nodes, _),) = problem.postprocess_candidates([(0.0, candidate, 1.0)])

        assert nodes == expected

    def test_edge_variable_problem_ignores_a_lone_node(self):
        cycle = nx.DiGraph()
        cycle.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (2, 0, 3.0)])
        with_lone_node = cycle.copy()
        with_lone_node.add_node(3)
        problem = MaxWeightCycleProblem(with_lone_node)
        bits = [1] * len(problem.wire_labels)

        assert problem.evaluate_global_solution(bits) == (
            MaxWeightCycleProblem(cycle).evaluate_global_solution(bits)
        )


_CONSTRAINED_PROBLEMS = [
    MaxIndependentSetProblem,
    MinVertexCoverProblem,
    MaxCliqueProblem,
]


def _mixer_state(simulator, apply, n_qubits, beta):
    """Statevector of a fixed product state after one mixer layer."""
    angle = Parameter("β")
    circuit = QuantumCircuit(n_qubits)
    for qubit in range(n_qubits):
        circuit.ry(0.3 + 0.2 * qubit, qubit)
    apply(circuit, angle, list(range(n_qubits)))
    return simulator.statevector(circuit.assign_parameters({angle: beta}))


class TestConstrainedMixerGates:
    """Constrained vertex-subset mixers are applied as multi-controlled rotations."""

    @pytest.mark.parametrize("problem_cls", _CONSTRAINED_PROBLEMS)
    @pytest.mark.parametrize(
        "graph", [nx.bull_graph(), nx.star_graph(4), nx.path_graph(5)], ids=str
    )
    def test_gates_match_the_expanded_hamiltonian(
        self, problem_cls, graph, make_maestro_simulator
    ):
        simulator = make_maestro_simulator()
        problem = problem_cls(graph)
        n_qubits = len(graph)

        gates = _mixer_state(simulator, problem.apply_mixer, n_qubits, 0.37)
        expanded = _mixer_state(
            simulator,
            lambda circuit, beta, qubits: _spo_to_qiskit_basis_gates(
                circuit, problem.mixer_hamiltonian, beta, qubits
            ),
            n_qubits,
            0.37,
        )

        assert abs(np.vdot(gates, expanded)) == pytest.approx(1.0, abs=1e-10)

    def test_high_degree_clique_builds_without_the_hamiltonian(
        self, dummy_simulator, default_optimizer
    ):
        problem = MaxCliqueProblem(nx.random_regular_graph(3, 30, seed=0))
        qaoa = QAOA(problem, backend=dummy_simulator, optimizer=default_optimizer)

        assert qaoa.cost_circuit.circuit_bodies
        with pytest.raises(ValueError, match="has 26 neighbours"):
            problem.mixer_hamiltonian

    @pytest.mark.parametrize("problem_cls", _CONSTRAINED_PROBLEMS)
    def test_mixer_frequency_is_linear_in_the_node_count(
        self, problem_cls, dummy_simulator, default_optimizer
    ):
        qaoa = QAOA(
            problem_cls(nx.bull_graph()),
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

        assert qaoa.parameter_space.frequencies[1] == (1.0, 10)

    def test_an_assigned_mixer_replaces_the_declared_frequency(
        self, dummy_simulator, default_optimizer
    ):
        qaoa = QAOA(
            MaxIndependentSetProblem(nx.bull_graph()),
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )
        assert qaoa.parameter_space.frequencies[1] == (1.0, 10)

        qaoa.mixer_hamiltonian = x_mixer(5)

        assert qaoa.parameter_space.frequencies[1] == (2.0, 5)

    def test_unconstrained_problem_uses_the_x_mixer(self, make_maestro_simulator):
        simulator = make_maestro_simulator()
        problem = MaxIndependentSetProblem(nx.bull_graph(), use_constrained_mixer=False)

        applied = _mixer_state(simulator, problem.apply_mixer, 5, 0.37)
        expanded = _mixer_state(
            simulator,
            lambda circuit, beta, qubits: _spo_to_qiskit_basis_gates(
                circuit, x_mixer(5), beta, qubits
            ),
            5,
            0.37,
        )

        assert not problem._applies_mixer_as_gates
        assert abs(np.vdot(applied, expanded)) == pytest.approx(1.0, abs=1e-10)
