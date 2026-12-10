# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import networkx as nx
import numpy as np
import pytest

from divi.qprog import EarlyStopping, VariationalQuantumAlgorithm
from divi.qprog.algorithms import PCE, QAOA, VQE, IterativeQAOA
from divi.qprog.algorithms import _qaoa as _qaoa_module
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.ensembles import (
    BeamSearchStrategy,
    HierarchicalStrategy,
    PartitioningProgramEnsemble,
)
from divi.qprog.ensembles._base import ReportingLevel, _derive_child_seed
from divi.qprog.mixins import SolutionEntry
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    MaxWeightMatchingProblem,
    QUBOPartitioningConfig,
)
from tests._helpers import exact_match
from tests.qprog._program_contracts import verify_basic_program_ensemble_behaviour
from tests.qprog.algorithms._helpers import TWO_LAYER_REPORT, make_characterization
from tests.qprog.problems._helpers import matchings_and_weights

_DEFAULT_OPTIMIZER = ScipyOptimizer(method=ScipyMethod.NELDER_MEAD)


def _make_stub_problem(mocker, solution_size=4):
    """Create a mock QAOAProblem that supports the decomposition protocol."""
    problem = mocker.MagicMock()
    problem.candidate_feasibility = "ignore"
    problem.decompose.return_value = {}
    problem.initial_solution_size.return_value = solution_size
    problem.order_partitions.side_effect = list
    problem.extend_solution.side_effect = lambda current, prog_id, decoded: [
        int(decoded[i]) if i < len(decoded) else current[i] for i in range(len(current))
    ]
    problem.evaluate_global_solution.side_effect = lambda sol: -sum(sol)
    problem.postprocess_candidates.side_effect = lambda candidates, *, strict=False: [
        SolutionEntry("".join(map(str, sol)), prob, list(sol), score)
        for score, sol, prob in candidates
    ]
    return problem


def _make_mock_program(mocker, best_probs, top_solutions):
    """Create a mock VQA program with the given best_probs and top_solutions."""
    prog = mocker.MagicMock(spec=QAOA)
    prog.best_probs = best_probs
    prog.losses_history = [1.0]
    prog.results = {"some": "result"}
    prog.has_results.return_value = True
    prog.get_top_solutions.return_value = top_solutions
    return prog


def _make_ensemble(problem, backend, **overrides):
    """Construct a PartitioningProgramEnsemble with the common test defaults."""
    kwargs = {
        "problem": problem,
        "backend": backend,
        "optimizer": _DEFAULT_OPTIMIZER,
        "program_factory": QAOA,
        **overrides,
    }
    return PartitioningProgramEnsemble(**kwargs)


_CONFLICT_CANDIDATES = [
    SolutionEntry(bitstring="1", prob=0.9, decoded=[1]),
    SolutionEntry(bitstring="0", prob=0.1, decoded=[0]),
]


def _make_matching_conflict_ensemble(mocker, backend, best_probs, top_solutions):
    """A two-edge matching whose partitions A/B share node 1 (a conflict).

    Both partitions are wired with the same ``best_probs``/``top_solutions``.
    """
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 10.0), (1, 2, 10.0)])
    problem = MaxWeightMatchingProblem(graph)
    problem._edge_index_maps = {
        "A": [problem._edges.index((0, 1))],
        "B": [problem._edges.index((1, 2))],
    }
    ensemble = _make_ensemble(problem, backend)
    for pid in ("A", "B"):
        ensemble._programs[pid] = _make_mock_program(
            mocker, best_probs=best_probs, top_solutions=top_solutions
        )
    return ensemble


def _attach_program_with_candidates(ensemble, mocker, decoded_candidates):
    """Wire a single mock program ``"A"`` emitting the given decoded candidates.

    Probabilities are assigned by rank (``1/(rank+1)``), so a single-candidate
    list yields ``prob=1.0``; the exact values are irrelevant to the aggregation
    routing these tests exercise.
    """
    candidates = [
        SolutionEntry(
            bitstring="".join(str(b) for b in decoded),
            prob=1.0 / (rank + 1),
            decoded=list(decoded),
        )
        for rank, decoded in enumerate(decoded_candidates)
    ]
    prog = _make_mock_program(
        mocker,
        best_probs={c.bitstring: c.prob for c in candidates},
        top_solutions=candidates,
    )
    ensemble._programs["A"] = prog
    return prog


_TWO_VARIABLE_QUBO = np.array([[1.0, -2.0], [0.0, 1.0]])


def _make_two_partition_problem(mocker):
    """A stub problem decomposing into two two-variable QUBO partitions."""
    problem = _make_stub_problem(mocker, solution_size=2)
    problem.decompose.return_value = {
        pid: BinaryOptimizationProblem(_TWO_VARIABLE_QUBO) for pid in ("A", "B")
    }
    return problem


@pytest.mark.parametrize(
    "factory, factory_kwargs",
    [
        pytest.param(QAOA, {"n_layers": 2, "max_iterations": 7}, id="qaoa"),
        pytest.param(PCE, {"n_layers": 2, "max_iterations": 7}, id="pce"),
        pytest.param(
            IterativeQAOA,
            {
                "max_depth": 2,
                "max_iterations_per_depth": 7,
                "convergence_threshold": 0.5,
            },
            id="iterative_qaoa",
        ),
    ],
)
def test_program_classes_accept_the_ensemble_wiring(
    mocker, dummy_simulator, factory, factory_kwargs
):
    """Each program class builds from the ensemble's wiring and its own kwargs."""
    ensemble = _make_ensemble(
        _make_two_partition_problem(mocker),
        dummy_simulator,
        program_factory=factory,
        early_stopping=EarlyStopping(patience=3),
        seed=5,
        **factory_kwargs,
    )

    ensemble.create_programs()

    assert [type(child) for child in ensemble.programs.values()] == [factory, factory]


def test_aggregation_extends_from_an_all_zero_global_solution(mocker, dummy_simulator):
    problem = _make_stub_problem(mocker, solution_size=3)
    ensemble = _make_ensemble(problem, dummy_simulator)
    ensemble.create_programs()
    _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

    assert ensemble.aggregate_results() == SolutionEntry("110", 1.0, [1, 1, 0], -2)


def test_get_top_solutions_defaults_to_ten(mocker, dummy_simulator):
    problem = _make_stub_problem(mocker, solution_size=4)
    ensemble = _make_ensemble(problem, dummy_simulator)
    ensemble.create_programs()
    _attach_program_with_candidates(
        ensemble,
        mocker,
        [[(index >> bit) & 1 for bit in range(4)] for index in range(12)],
    )

    assert len(ensemble.get_top_solutions()) == 10


@pytest.mark.parametrize(
    "n, n_expected", [pytest.param(None, 12, id="all"), pytest.param(0, 0, id="none")]
)
def test_get_top_solutions_n_bounds_the_results(mocker, dummy_simulator, n, n_expected):
    problem = _make_stub_problem(mocker, solution_size=4)
    ensemble = _make_ensemble(problem, dummy_simulator)
    ensemble.create_programs()
    _attach_program_with_candidates(
        ensemble,
        mocker,
        [[(index >> bit) & 1 for bit in range(4)] for index in range(12)],
    )

    assert len(ensemble.get_top_solutions(n)) == n_expected


class TestPartitioningProgramEnsemble:
    def test_program_factory_receives_the_ensemble_wiring(
        self, mocker, dummy_simulator
    ):
        """The factory gets each sub-problem, a per-slot seed, private optimizer
        and early-stopping copies, the backend and the extra kwargs only."""
        problem = _make_two_partition_problem(mocker)
        calls = []

        def record(**kwargs):
            calls.append(kwargs)
            return mocker.MagicMock(spec=QAOA)

        early_stopping = EarlyStopping(patience=3)
        ensemble = _make_ensemble(
            problem,
            dummy_simulator,
            program_factory=record,
            early_stopping=early_stopping,
            sampling_backend=dummy_simulator,
            reporting_level="off",
            seed=5,
            n_layers=2,
        )

        ensemble.create_programs()

        assert ensemble.reporting_level == ReportingLevel.OFF
        expected_keys = {
            "problem",
            "seed",
            "optimizer",
            "early_stopping",
            "backend",
            "n_layers",
        }
        assert [set(call) for call in calls] == [expected_keys, expected_keys]
        for slot, (call, sub_problem) in enumerate(
            zip(calls, problem.decompose.return_value.values())
        ):
            assert call["problem"] is sub_problem
            assert call["seed"] == _derive_child_seed(5, slot)
            assert call["backend"] is dummy_simulator
            assert call["n_layers"] == 2
            assert call["optimizer"] is not _DEFAULT_OPTIMIZER
            assert call["early_stopping"] is not early_stopping
            assert call["early_stopping"].patience == 3
        assert calls[0]["optimizer"] is not calls[1]["optimizer"]
        assert calls[0]["early_stopping"] is not calls[1]["early_stopping"]

    def test_program_factory_must_return_solution_sampling_programs(
        self, mocker, dummy_simulator
    ):
        ensemble = _make_ensemble(
            _make_two_partition_problem(mocker),
            dummy_simulator,
            program_factory=lambda **_: mocker.MagicMock(
                spec=VariationalQuantumAlgorithm
            ),
        )

        with pytest.raises(TypeError, match="must sample solutions .* program 'A'"):
            ensemble.create_programs()

    def test_program_factory_must_build_a_new_program_per_partition(
        self, mocker, dummy_simulator
    ):
        shared = mocker.MagicMock(spec=QAOA)
        ensemble = _make_ensemble(
            _make_two_partition_problem(mocker),
            dummy_simulator,
            program_factory=lambda **_: shared,
        )

        with pytest.raises(ValueError, match="Program 'B' is the same object"):
            ensemble.create_programs()

    def test_failed_factory_leaves_no_programs_behind(self, mocker, dummy_simulator):
        """A factory failing on a later partition keeps none of the earlier
        programs, so ``create_programs`` can run again."""
        factory = mocker.Mock(
            side_effect=[
                mocker.MagicMock(spec=QAOA),
                RuntimeError("factory failed"),
                mocker.MagicMock(spec=QAOA),
                mocker.MagicMock(spec=QAOA),
            ]
        )
        ensemble = _make_ensemble(
            _make_two_partition_problem(mocker),
            dummy_simulator,
            program_factory=factory,
        )

        with pytest.raises(RuntimeError, match="factory failed"):
            ensemble.create_programs()
        assert ensemble.programs == {}

        ensemble.create_programs()
        assert list(ensemble.programs) == ["A", "B"]

    def test_any_solution_sampling_program_aggregates(self, mocker, dummy_simulator):
        """A non-QAOA/PCE sampling program is aggregated without ``feasibility``
        when the problem ignores feasibility."""
        candidates = [SolutionEntry(bitstring="11", prob=1.0, decoded=[1, 1])]

        def make_program(**_):
            program = mocker.MagicMock(spec=VQE)
            program.best_probs = {"11": 1.0}
            program.has_results.return_value = True
            program.get_top_solutions.return_value = candidates
            return program

        ensemble = _make_ensemble(
            _make_two_partition_problem(mocker),
            dummy_simulator,
            program_factory=make_program,
        )
        ensemble.create_programs()

        assert ensemble.aggregate_results() == SolutionEntry("11", 1.0, [1, 1], -2)
        for program in ensemble.programs.values():
            program.get_top_solutions.assert_called_once_with(n=6, include_decoded=True)

    def test_checkpointing_rejects_arbitrary_binary_decomposer(
        self, dummy_simulator, tmp_path
    ):
        hybrid = pytest.importorskip("hybrid")
        qubo = np.ones((4, 4)) - np.eye(4)
        problem = BinaryOptimizationProblem(
            qubo, decomposer=hybrid.EnergyImpactDecomposer(size=2)
        )
        ensemble = _make_ensemble(problem, dummy_simulator)

        with pytest.raises(ValueError, match="deterministic decomposer"):
            ensemble.run(checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path))

    def test_checkpointing_accepts_seeded_community_decomposer(
        self, dummy_simulator, tmp_path
    ):
        decomposers = pytest.importorskip(
            "divi.qprog.problems._community_decomposer",
            reason="requires the 'qubo-decompose' extra",
        )
        qubo = np.ones((4, 4)) - np.eye(4)
        problem = BinaryOptimizationProblem(
            qubo,
            decomposer=decomposers.CommunityDecomposer(
                QUBOPartitioningConfig(max_n_variables_per_cluster=2)
            ),
        )
        ensemble = _make_ensemble(problem, dummy_simulator)

        ensemble.run(checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path))

        assert (tmp_path / "round_001" / "round_completion.json").is_file()

    def test_get_top_solutions_calls_problem_hooks(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        results = ensemble.get_top_solutions(n=1)

        assert results == [SolutionEntry("11", 1.0, [1, 1], -2.0)]

    def test_aggregate_raises_if_no_best_probs(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        prog = mocker.MagicMock(spec=VariationalQuantumAlgorithm)
        prog.has_results.return_value = True
        prog.best_probs = {}
        ensemble._programs["A"] = prog

        with pytest.raises(
            RuntimeError,
            match="Not all final probabilities computed yet",
        ):
            ensemble.aggregate_results()

    def test_get_top_solutions_raises_if_not_run(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        prog = mocker.MagicMock(spec=VariationalQuantumAlgorithm)
        prog.has_results.return_value = False
        ensemble._programs["A"] = prog

        with pytest.raises(RuntimeError, match="Some/All programs have no results"):
            ensemble.get_top_solutions(n=1)

    def test_get_top_solutions_rejects_a_negative_n(self, mocker, dummy_simulator):
        ensemble = _make_ensemble(_make_stub_problem(mocker), dummy_simulator)

        with pytest.raises(
            ValueError, match=exact_match("n must be non-negative, got -1")
        ):
            ensemble.get_top_solutions(n=-1)

    def test_characterize_characterises_every_partition(self, mocker, dummy_simulator):
        characterize = mocker.patch.object(
            _qaoa_module,
            "characterize_and_validate",
            return_value=make_characterization(TWO_LAYER_REPORT),
        )
        problem = _make_two_partition_problem(mocker)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        results = ensemble.characterize("service", lambda _: ["00"])

        assert results == {
            prog_id: program.characterization
            for prog_id, program in ensemble.programs.items()
        }
        assert {id(call.args[0]) for call in characterize.call_args_list} == {
            id(sub_problem) for sub_problem in problem.decompose.return_value.values()
        }
        assert all(call.args[1] == ["00"] for call in characterize.call_args_list)
        assert [program.n_layers for program in ensemble.programs.values()] == [2, 2]

    def test_verify_basic_behaviour(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker)
        ensemble = _make_ensemble(problem, dummy_simulator)
        verify_basic_program_ensemble_behaviour(ensemble, mocker)

    def test_aggregation_places_partitions_in_the_problem_order(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        problem.order_partitions.side_effect = lambda prog_ids: prog_ids[::-1]
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        for pid in ("A", "B"):
            ensemble._programs[pid] = _make_mock_program(
                mocker, best_probs={"1": 1.0}, top_solutions=_CONFLICT_CANDIDATES
            )
        ensemble.aggregate_results()

        placed = [call.args[1] for call in problem.extend_solution.call_args_list]
        assert placed[0] == "B" and placed[-1] == "A"


class TestStrictAggregation:
    """Strict mode is passed to problem-specific post-processing only."""

    def test_aggregate_results_uses_default_postprocessing(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        _attach_program_with_candidates(ensemble, mocker, [[1, 1], [1, 0]])

        result = ensemble.aggregate_results(
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None)
        )

        assert result == SolutionEntry("11", 1.0, [1, 1], -2)
        problem.evaluate_global_solution.assert_called()
        problem.postprocess_candidates.assert_called_once_with(
            [(-2, [1, 1], 1.0), (-1, [1, 0], 0.5)], strict=False
        )

    def test_aggregate_results_warns_when_postprocessing_rejects_everything(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        problem.postprocess_candidates.side_effect = None
        problem.postprocess_candidates.return_value = []
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        with pytest.warns(
            UserWarning,
            match=(
                r"BeamSearchStrategy.*"
                r"Try wider parameters or "
                r"get_top_solutions\(\.\.\., strict=True\)"
            ),
        ):
            result = ensemble.aggregate_results(
                strategy=BeamSearchStrategy(beam_width=3, n_partition_candidates=5),
            )

        assert result is None

    def test_get_top_solutions_passes_strict_to_postprocess(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        _attach_program_with_candidates(ensemble, mocker, [[1, 1], [1, 0]])

        ensemble.get_top_solutions(
            n=2,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
            strict=True,
        )

        problem.postprocess_candidates.assert_called_once()
        assert problem.postprocess_candidates.call_args.kwargs == {"strict": True}

    def test_get_top_solutions_postprocesses_every_retained_solution(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=3)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        prog = _attach_program_with_candidates(ensemble, mocker, [[1, 1, 1], [1, 1, 0]])

        results = ensemble.get_top_solutions(
            n=1,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
            strict=True,
        )

        prog.get_top_solutions.assert_called_once_with(n=2**20, include_decoded=True)
        candidates = problem.postprocess_candidates.call_args.args[0]
        assert [solution for _, solution, _ in candidates] == [[1, 1, 1], [1, 1, 0]]
        assert [entry.decoded for entry in results] == [[1, 1, 1]]

    def test_problem_feasibility_is_passed_to_every_program(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        problem.candidate_feasibility = "filter"
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        prog = _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        ensemble.get_top_solutions(
            n=1,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
        )

        prog.get_top_solutions.assert_called_once_with(
            n=2**20, include_decoded=True, feasibility="filter"
        )

    def test_matching_partitions_are_asked_to_repair(self, mocker, dummy_simulator):
        ensemble = _make_matching_conflict_ensemble(
            mocker,
            dummy_simulator,
            best_probs={"1": 0.9, "0": 0.1},
            top_solutions=_CONFLICT_CANDIDATES,
        )

        ensemble.get_top_solutions(
            n=1,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
            strict=True,
        )

        for program in ensemble.programs.values():
            program.get_top_solutions.assert_called_once_with(
                n=2**20, include_decoded=True, feasibility="repair"
            )

    def test_matching_strict_filters_cross_partition_conflict(
        self, mocker, dummy_simulator
    ):
        ensemble = _make_matching_conflict_ensemble(
            mocker,
            dummy_simulator,
            best_probs={"1": 0.9, "0": 0.1},
            top_solutions=_CONFLICT_CANDIDATES,
        )

        best = ensemble.get_top_solutions(
            n=1,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
            strict=True,
        )
        assert matchings_and_weights(best) == [([(1, 2)], 10.0)]

        results = ensemble.get_top_solutions(
            n=3,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
            strict=True,
        )
        assert matchings_and_weights(results) == [
            ([(1, 2)], 10.0),
            ([(0, 1)], 10.0),
            ([], 0.0),
        ]
        assert [entry.bitstring for entry in results] == ["01", "10", "00"]
        assert [entry.prob for entry in results] == [
            pytest.approx(0.09),
            pytest.approx(0.09),
            pytest.approx(0.01),
        ]

    @pytest.mark.parametrize(
        "strategy",
        [BeamSearchStrategy(), HierarchicalStrategy(max_per_group=6)],
        ids=["beam", "hierarchical"],
    )
    def test_results_do_not_depend_on_n(self, mocker, dummy_simulator, strategy):
        """Ten candidates exist; the strategy retains six whatever ``n`` is."""
        problem = _make_stub_problem(mocker, solution_size=4)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        prog = _attach_program_with_candidates(
            ensemble,
            mocker,
            [[(index >> bit) & 1 for bit in range(4)] for index in range(10)],
        )
        candidates = prog.get_top_solutions.return_value
        prog.get_top_solutions.side_effect = lambda n, **_: candidates[:n]

        every = ensemble.get_top_solutions(n=None, strategy=strategy)

        assert len(every) == 6
        for n in (1, 6, 7, 10):
            assert ensemble.get_top_solutions(n=n, strategy=strategy) == every[:n]

    def test_combinations_repaired_to_one_solution_sum_their_probabilities(
        self, mocker, dummy_simulator
    ):
        ensemble = _make_matching_conflict_ensemble(
            mocker,
            dummy_simulator,
            best_probs={"1": 0.9, "0": 0.1},
            top_solutions=_CONFLICT_CANDIDATES,
        )

        results = ensemble.get_top_solutions(
            n=None,
            strategy=BeamSearchStrategy(beam_width=None, n_partition_candidates=None),
        )

        assert sorted(entry.bitstring for entry in results) == ["01", "10"]
        assert sum(entry.prob for entry in results) == pytest.approx(1.0)
        assert all(entry.prob > 0.09 for entry in results)


class TestHierarchicalStrategy:
    """Test HierarchicalStrategy through the PartitioningProgramEnsemble API."""

    def test_aggregate_results_hierarchical(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        result = ensemble.aggregate_results(strategy=HierarchicalStrategy())

        assert result == SolutionEntry("11", 1.0, [1, 1], -2)
        problem.evaluate_global_solution.assert_called()
        problem.postprocess_candidates.assert_called_once()

    def test_get_top_solutions_hierarchical(self, mocker, dummy_simulator):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()

        _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        results = ensemble.get_top_solutions(n=1, strategy=HierarchicalStrategy())

        assert results == [SolutionEntry("11", 1.0, [1, 1], -2.0)]

    def test_get_top_solutions_hierarchical_passes_strict(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        _attach_program_with_candidates(ensemble, mocker, [[1, 1], [1, 0]])

        ensemble.get_top_solutions(n=2, strategy=HierarchicalStrategy(), strict=True)

        problem.postprocess_candidates.assert_called_once()
        assert problem.postprocess_candidates.call_args.kwargs == {"strict": True}

    def test_aggregate_results_hierarchical_warns_on_empty(
        self, mocker, dummy_simulator
    ):
        problem = _make_stub_problem(mocker, solution_size=2)
        problem.postprocess_candidates.side_effect = None
        problem.postprocess_candidates.return_value = []
        ensemble = _make_ensemble(problem, dummy_simulator)
        ensemble.create_programs()
        _attach_program_with_candidates(ensemble, mocker, [[1, 1]])

        with pytest.warns(
            UserWarning,
            match=(
                r"HierarchicalStrategy.*"
                r"Try wider parameters or "
                r"get_top_solutions\(\.\.\., strict=True\)"
            ),
        ):
            result = ensemble.aggregate_results(strategy=HierarchicalStrategy())

        assert result is None

    def test_matching_hierarchical_strict_filters_conflict(
        self, mocker, dummy_simulator
    ):
        """Hierarchical strategy with strict=True filters cross-partition conflicts."""
        ensemble = _make_matching_conflict_ensemble(
            mocker,
            dummy_simulator,
            best_probs={"1": 0.9, "0": 0.1},
            top_solutions=_CONFLICT_CANDIDATES,
        )

        results = ensemble.get_top_solutions(
            n=3, strategy=HierarchicalStrategy(), strict=True
        )
        assert matchings_and_weights(results) == [
            ([(1, 2)], 10.0),
            ([(0, 1)], 10.0),
            ([], 0.0),
        ]
