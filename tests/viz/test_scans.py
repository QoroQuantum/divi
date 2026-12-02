# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from sklearn.decomposition import PCA

from divi.qprog.algorithms import (
    PCE,
    QAOA,
    CustomVQA,
    CVaRObjective,
    InterpolationStrategy,
    IterativeQAOA,
)
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
from divi.qprog.problems import BinaryOptimizationProblem, MaxCutProblem
from divi.reporting._events import EventKind, ProgressEvent
from divi.viz import (
    compute_hessian,
    run_neb,
    scan_1d,
    scan_2d,
    scan_interp_1d,
    scan_interp_2d,
    scan_pca,
)
from divi.viz._api import (
    _evaluate_param_sets_reported,
    _require_supported_program,
    _resolve_2d_directions,
    _resolve_center,
)
from tests._helpers import exact_match


@pytest.fixture
def qaoa_program(dummy_simulator):
    return QAOA(
        MaxCutProblem(nx.path_graph(2)),
        n_layers=1,
        optimizer=ScipyOptimizer(method=ScipyMethod.NELDER_MEAD),
        backend=dummy_simulator,
    )


@pytest.fixture
def pce_program_soft(dummy_simulator, basic_ansatz, default_optimizer):
    return PCE(
        problem=BinaryOptimizationProblem(np.array([[1.0, 0.2], [0.2, 2.0]])),
        ansatz=basic_ansatz,
        n_layers=1,
        backend=dummy_simulator,
        optimizer=default_optimizer,
    )


@pytest.fixture
def custom_vqa_program(dummy_simulator, default_optimizer):
    """Two-parameter single-qubit circuit; the basis measurement reads as <Z0>."""
    qc = QuantumCircuit(1, 1)
    qc.rx(Parameter("theta"), 0)
    qc.rz(Parameter("phi"), 0)
    qc.measure(0, 0)
    return CustomVQA(qscript=qc, backend=dummy_simulator, optimizer=default_optimizer)


class TestDirectAPI:
    def test_unsupported_program_retains_documented_type_error(self):
        with pytest.raises(
            TypeError,
            match="divi.viz currently supports VariationalQuantumAlgorithm only",
        ):
            scan_1d(object(), center=np.zeros(1), n_points=2)

    @pytest.mark.parametrize(
        "operation",
        [
            lambda program: scan_1d(program, center=np.zeros(2), n_points=3),
            lambda program: scan_2d(
                program, center=np.zeros(2), grid_shape=(2, 2), rng=0
            ),
            lambda program: scan_pca(
                program,
                center=np.zeros(2),
                samples=np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0]]),
                grid_shape=(2, 2),
            ),
            lambda program: scan_interp_1d(
                program, np.zeros(2), np.ones(2), n_points=3
            ),
            lambda program: scan_interp_2d(
                program, np.zeros(2), np.ones(2), grid_shape=(2, 2), rng=0
            ),
        ],
    )
    def test_each_scan_uses_one_direct_session(self, vqe_program, mocker, operation):
        emitted = []
        session = mocker.MagicMock()
        session.__enter__.return_value = session
        session.emit.side_effect = emitted.append
        direct = mocker.patch(
            "divi.reporting._session.ProgressSession.direct",
            return_value=session,
        )

        operation(vqe_program)

        direct.assert_called_once()
        session.__enter__.assert_called_once_with()
        session.__exit__.assert_called_once_with(None, None, None)
        assert any(
            event.kind == ProgressEvent.show(vqe_program._progress_key, "").kind
            for event in emitted
        )

    def test_scan_closes_direct_session_on_validation_error(self, vqe_program, mocker):
        session = mocker.MagicMock()
        session.__enter__.return_value = session
        direct = mocker.patch(
            "divi.reporting._session.ProgressSession.direct",
            return_value=session,
        )

        with pytest.raises(ValueError, match="n_points must be >= 2"):
            scan_1d(vqe_program, center=np.zeros(2), n_points=1)

        direct.assert_called_once()
        assert session.__exit__.call_count == 1
        assert session.__exit__.call_args.args[0] is ValueError

    def test_scan_1d_vqe_returns_expected_shapes(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        result = scan_1d(vqe_program, center=center, n_points=5, span=(-0.5, 0.5))

        assert result.offsets.shape == (5,)
        assert result.values.shape == (5,)
        assert result.parameter_sets.shape == (5, center.size)

    def test_scan_1d_random_direction_reproducible_with_rng(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        a = scan_1d(vqe_program, center=center, n_points=4, rng=123, direction=None)
        b = scan_1d(vqe_program, center=center, n_points=4, rng=123, direction=None)
        np.testing.assert_allclose(a.parameter_sets, b.parameter_sets)
        np.testing.assert_allclose(a.direction, b.direction)

    def test_scan_1d_normalize_directions_false_scales_step(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        direction = np.array([2.0, 0.0])
        off = np.linspace(-1.0, 1.0, 3, dtype=np.float64)
        unnorm = scan_1d(
            vqe_program,
            center=center,
            direction=direction,
            n_points=3,
            span=(-1.0, 1.0),
            normalize_directions=False,
        )
        norm = scan_1d(
            vqe_program,
            center=center,
            direction=direction,
            n_points=3,
            span=(-1.0, 1.0),
            normalize_directions=True,
        )
        np.testing.assert_allclose(unnorm.offsets, off)
        np.testing.assert_allclose(norm.offsets, off)
        np.testing.assert_allclose(
            unnorm.parameter_sets, center + off[:, None] * direction[None, :]
        )
        np.testing.assert_allclose(
            norm.parameter_sets, center + off[:, None] * (direction / 2.0)[None, :]
        )

    def test_scan_1d_pce_soft_mode_runs(self, pce_program_soft):
        center = np.zeros(pce_program_soft.get_expected_param_shape()[1])
        result = scan_1d(pce_program_soft, center=center, n_points=4)

        assert result.values.shape == (4,)
        assert result.program_type == "PCE"

    def test_scan_1d_pce_preserves_cvar_backend_guard(
        self, dummy_expval_backend, basic_ansatz, default_optimizer
    ):
        pce = PCE(
            problem=BinaryOptimizationProblem(np.array([[1.0, 0.2], [0.2, 2.0]])),
            ansatz=basic_ansatz,
            n_layers=1,
            backend=dummy_expval_backend,
            optimizer=default_optimizer,
            objective=CVaRObjective(),
        )
        center = np.zeros(pce.get_expected_param_shape()[1])

        with pytest.raises(
            ValueError,
            match="CVaRObjective.*cannot use expectation-value backends",
        ):
            scan_1d(pce, center=center, n_points=3)

    def test_scan_pca_returns_expected_shapes(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        samples = np.array(
            [
                [-0.4, -0.2],
                [-0.2, 0.3],
                [0.2, -0.1],
                [0.4, 0.5],
            ]
        )
        result = scan_pca(
            vqe_program, center=center, samples=samples, grid_shape=(4, 3)
        )

        assert result.x_offsets.shape == (4,)
        assert result.y_offsets.shape == (3,)
        assert result.values.shape == (3, 4)
        assert result.parameter_sets.shape == (12, center.size)
        assert result.explained_variance_ratio.shape == (2,)
        assert result.projected_samples.shape == (4, 2)
        assert result.scan_component_ids == (0, 1)

    def test_scan_pca_center_none_matches_sample_mean(self, vqe_program):
        """orqviz-style default: anchor at sample mean when center is omitted."""
        samples = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        )
        result = scan_pca(
            vqe_program,
            samples=samples,
            center=None,
            grid_shape=(3, 3),
            offset=(0.0, 0.0),
            span_x=(-0.5, 0.5),
            span_y=(-0.5, 0.5),
        )
        np.testing.assert_allclose(
            result.center, np.mean(samples, axis=0), rtol=0, atol=1e-10
        )

    def test_scan_pca_projected_samples_relative_to_center(self, vqe_program):
        """When center != mean, projected_samples must be relative to center."""
        samples = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float64,
        )
        mean = samples.mean(axis=0)
        center = np.array([2.0, 3.0], dtype=np.float64)

        result = scan_pca(
            vqe_program,
            samples=samples,
            center=center,
            grid_shape=(3, 3),
            span_x=(-2.0, 2.0),
            span_y=(-2.0, 2.0),
        )

        # The projected samples should be (sample - center) projected onto PCs,
        # NOT (sample - mean) projected onto PCs.
        pca = PCA(n_components=2)
        pca.fit(samples)
        expected = pca.transform(samples)
        shift = center - mean
        expected[:, 0] -= np.dot(shift, pca.components_[0])
        expected[:, 1] -= np.dot(shift, pca.components_[1])
        np.testing.assert_allclose(
            result.projected_samples, expected, rtol=0, atol=1e-10
        )

        # Roundtrip is exact because n_params == n_components (no PCA truncation).
        # With higher-dimensional parameters this would only be approximate.
        for k in range(len(samples)):
            sx, sy = result.projected_samples[k]
            reconstructed = (
                sx * result.principal_component_x
                + sy * result.principal_component_y
                + center
            )
            np.testing.assert_allclose(reconstructed, samples[k], atol=1e-10)

    def test_scan_pca_rejects_rank_deficient_samples(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        samples = np.array(
            [
                [-1.0, -1.0],
                [0.0, 0.0],
                [1.0, 1.0],
            ]
        )

        with pytest.raises(
            ValueError,
            match="samples must span at least two independent directions",
        ):
            scan_pca(vqe_program, center=center, samples=samples)

    def test_scan_2d_plot_returns_figure_and_axes(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = scan_2d(custom_vqa_program, center=center, grid_shape=(3, 3), rng=0)
        fig, ax = result.plot(show=False)

        try:
            assert fig is ax.figure
            assert len(ax.collections) > 0
        finally:
            plt.close(fig)

    def test_scan_1d_plot_returns_figure_and_axes(self, vqe_program):
        center = np.zeros(vqe_program.get_expected_param_shape()[1])
        result = scan_1d(vqe_program, center=center, n_points=3, rng=0)
        fig, ax = result.plot(show=False)

        try:
            assert fig is ax.figure
            assert len(ax.lines) == 1
        finally:
            plt.close(fig)

    def test_iterative_qaoa_scan_is_rejected(self, dummy_simulator, default_optimizer):
        program = IterativeQAOA(
            problem=MaxCutProblem(nx.path_graph(2)),
            max_depth=2,
            strategy=InterpolationStrategy.INTERP,
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )
        center = np.zeros(2)

        with pytest.raises(
            NotImplementedError, match="IterativeQAOA varies its parameter space"
        ):
            scan_1d(program, center=center, n_points=3)


class TestProgramVizWrapper:
    def test_scan_2d_qaoa_returns_grid(self, qaoa_program):
        center = np.zeros(qaoa_program.get_expected_param_shape()[1])
        result = qaoa_program.viz.scan_2d(center=center, grid_shape=(3, 4), rng=0)

        assert result.x_offsets.shape == (3,)
        assert result.y_offsets.shape == (4,)
        assert result.values.shape == (4, 3)

    def test_scan_1d_custom_vqa_runs(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = custom_vqa_program.viz.scan_1d(center=center, n_points=3, rng=0)

        assert result.values.shape == (3,)
        assert result.program_type == "CustomVQA"

    def test_scan_pca_qaoa_returns_projected_samples(self, qaoa_program):
        center = np.zeros(qaoa_program.get_expected_param_shape()[1])
        samples = np.array(
            [
                [-0.3, 0.1],
                [0.0, -0.2],
                [0.2, 0.4],
                [0.5, -0.1],
            ]
        )
        result = qaoa_program.viz.scan_pca(
            center=center,
            samples=samples,
            grid_shape=(3, 3),
        )

        assert result.values.shape == (3, 3)
        assert result.projected_samples.shape == (4, 2)
        assert result.program_type == "QAOA"

    def test_scan_pca_wrap_periodic_aligns_trajectory_to_center(
        self, qaoa_program, mocker
    ):
        # Synthetic trajectory whose last row is best_params + (2π, 0): same
        # parameter point modulo 2π, but in a different periodic lift.  Without
        # the alignment shift, `shift = center - mean(wrapped_samples)` carries
        # a bogus 2π·k component that pushes projected_samples far from origin.
        best_params = np.array([0.3, 0.2])
        traj = np.array(
            [
                [0.0, 0.0],
                [0.10, 0.05],
                [0.20, 0.10],
                [0.30, 0.20],
            ]
        )
        offset_traj = traj + np.array(
            [2 * np.pi, 0.0]
        )  # same lift mismatch as last row
        blocks = [row.reshape(1, -1).copy() for row in offset_traj]
        mocker.patch.object(qaoa_program, "param_history", return_value=blocks)

        result = qaoa_program.viz.scan_pca(
            wrap_periodic=True,
            center=best_params,
            grid_shape=(3, 3),
            span_x=(-0.5, 0.5),
            span_y=(-0.5, 0.5),
        )

        # After alignment, samples[-1] coincides with center, so its projection
        # onto either PC must be (numerically) zero.
        np.testing.assert_allclose(result.projected_samples[-1], 0.0, atol=1e-12)
        # And the whole projected cloud lies inside the user's chosen span —
        # the span is wide enough to hold the genuine ~0.3-unit trajectory but
        # would NOT contain a 2π-offset cloud.
        assert np.all(np.abs(result.projected_samples[:, 0]) <= 0.5 + 1e-9)
        assert np.all(np.abs(result.projected_samples[:, 1]) <= 0.5 + 1e-9)

    def test_scan_pca_wrap_periodic_uses_each_parameter_period(
        self, qaoa_program, mocker
    ):
        """beta has period pi here, so a jump of pi in it is no jump at all."""
        assert qaoa_program.parameter_space.periods[1] == pytest.approx(np.pi)
        traj = np.array([[0.0, 0.0], [0.1, 0.05 + np.pi], [0.2, 0.1], [0.3, 0.2]])
        mocker.patch.object(
            qaoa_program,
            "param_history",
            return_value=[row.reshape(1, -1) for row in traj],
        )

        result = qaoa_program.viz.scan_pca(
            wrap_periodic=True,
            center=traj[-1],
            grid_shape=(3, 3),
            span_x=(-0.5, 0.5),
            span_y=(-0.5, 0.5),
        )

        assert np.all(np.abs(result.projected_samples) <= 0.5)


class TestScanInterp1D:
    def test_endpoints_match_theta_1_and_theta_2(self, vqe_program):
        t1 = np.array([0.0, 1.0])
        t2 = np.array([2.0, 3.0])
        result = scan_interp_1d(vqe_program, t1, t2, n_points=5)

        np.testing.assert_allclose(result.parameter_sets[0], t1, atol=1e-12)
        np.testing.assert_allclose(result.parameter_sets[-1], t2, atol=1e-12)

    def test_offsets_span_zero_to_one(self, vqe_program):
        t1 = np.array([0.0, 0.0])
        t2 = np.array([1.0, 1.0])
        result = scan_interp_1d(vqe_program, t1, t2, n_points=3)

        np.testing.assert_allclose(result.offsets, [0.0, 0.5, 1.0])

    def test_center_is_theta_1_and_direction_is_delta(self, vqe_program):
        t1 = np.array([0.5, 0.5])
        t2 = np.array([1.5, 2.5])
        result = scan_interp_1d(vqe_program, t1, t2, n_points=3)

        np.testing.assert_allclose(result.center, t1)
        np.testing.assert_allclose(result.direction, t2 - t1)

    def test_shapes(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.ones(2)
        result = scan_interp_1d(vqe_program, t1, t2, n_points=7)

        assert result.offsets.shape == (7,)
        assert result.values.shape == (7,)
        assert result.parameter_sets.shape == (7, 2)

    def test_rejects_mismatched_shapes(self, vqe_program):
        with pytest.raises(ValueError, match="theta_1 must have shape"):
            scan_interp_1d(vqe_program, np.zeros(3), np.ones(2), n_points=3)

    def test_fluent_api(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.ones(2)
        result = vqe_program.viz.scan_interp_1d(t1, t2, n_points=3)

        assert result.values.shape == (3,)


class TestPCAScanTrajectoryOverlay:
    def test_trajectory_overlay_adds_line(self, vqe_program):
        samples = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])
        center = np.zeros(2)
        result = scan_pca(
            vqe_program, samples=samples, center=center, grid_shape=(3, 3)
        )
        fig, ax = result.plot(show=False, show_trajectory=True)

        try:
            lines = ax.get_lines()
            # At least 3 lines: trajectory line + start marker + end marker
            assert len(lines) >= 3
        finally:
            plt.close(fig)

    def test_trajectory_kwargs_override(self, vqe_program):
        samples = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])
        center = np.zeros(2)
        result = scan_pca(
            vqe_program, samples=samples, center=center, grid_shape=(3, 3)
        )
        fig, ax = result.plot(
            show=False,
            show_trajectory=True,
            trajectory_kwargs={"color": "red", "linewidth": 3.0},
        )

        try:
            line = ax.get_lines()[0]
            assert line.get_color() == "red"
            assert line.get_linewidth() == 3.0
        finally:
            plt.close(fig)

    def test_no_trajectory_by_default(self, vqe_program):
        samples = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])
        center = np.zeros(2)
        result = scan_pca(
            vqe_program, samples=samples, center=center, grid_shape=(3, 3)
        )
        fig, ax = result.plot(show=False)

        try:
            assert len(ax.get_lines()) == 0
        finally:
            plt.close(fig)


class TestScanInterp2D:
    def test_endpoints_on_interpolation_axis(self, vqe_program):
        t1 = np.array([0.0, 1.0])
        t2 = np.array([2.0, 3.0])
        result = scan_interp_2d(
            vqe_program, t1, t2, grid_shape=(5, 3), span_x=(0.0, 1.0)
        )

        # At y=0 (middle row when span_y is symmetric), x=0 -> theta_1, x=1 -> theta_2
        mid_y = 1  # middle of 3 y-points with default symmetric span
        row = result.parameter_sets.reshape(3, 5, 2)[mid_y]
        np.testing.assert_allclose(row[0], t1, atol=1e-12)
        np.testing.assert_allclose(row[-1], t2, atol=1e-12)

    def test_direction_x_is_interpolation_vector(self, vqe_program):
        t1 = np.array([0.5, 0.5])
        t2 = np.array([1.5, 2.5])
        result = scan_interp_2d(vqe_program, t1, t2, grid_shape=(3, 3), rng=0)

        np.testing.assert_allclose(result.center, t1)
        np.testing.assert_allclose(result.direction_x, t2 - t1)

    def test_y_direction_orthogonal_to_interpolation(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.array([1.0, 0.0])
        result = scan_interp_2d(vqe_program, t1, t2, grid_shape=(3, 3), rng=42)

        dot = float(np.dot(result.direction_x, result.direction_y))
        np.testing.assert_allclose(dot, 0.0, atol=1e-12)

    def test_random_y_has_same_norm_as_interp_dir(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.array([3.0, 4.0])
        result = scan_interp_2d(vqe_program, t1, t2, grid_shape=(3, 3), rng=0)

        np.testing.assert_allclose(
            np.linalg.norm(result.direction_y),
            np.linalg.norm(result.direction_x),
            rtol=1e-10,
        )

    def test_shapes(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.ones(2)
        result = scan_interp_2d(vqe_program, t1, t2, grid_shape=(5, 4), rng=0)

        assert result.x_offsets.shape == (5,)
        assert result.y_offsets.shape == (4,)
        assert result.values.shape == (4, 5)
        assert result.parameter_sets.shape == (20, 2)

    def test_rejects_identical_points(self, vqe_program):
        t = np.zeros(2)
        with pytest.raises(ValueError, match="must be distinct"):
            scan_interp_2d(vqe_program, t, t, grid_shape=(3, 3))

    def test_accepts_nearby_points(self, vqe_program):
        t2 = np.array([1e-16, 0.0])
        result = scan_interp_2d(vqe_program, np.zeros(2), t2, grid_shape=(2, 2))

        np.testing.assert_allclose(result.direction_x, t2)

    def test_rejects_a_direction_y_parallel_to_the_interpolation(self, vqe_program):
        message = "theta_2 - theta_1 and direction_y must be linearly independent."
        with pytest.raises(ValueError, match=exact_match(message)):
            scan_interp_2d(vqe_program, np.zeros(2), np.ones(2), direction_y=[2, 2])

    def test_rejects_single_parameter_program(self, vqe_program, mocker):
        mocker.patch("divi.viz._api._n_program_params", return_value=1)

        with pytest.raises(ValueError, match="2D scans need at least 2 parameters"):
            scan_interp_2d(vqe_program, np.zeros(1), np.ones(1))

    def test_fluent_api(self, vqe_program):
        t1 = np.zeros(2)
        t2 = np.ones(2)
        result = vqe_program.viz.scan_interp_2d(t1, t2, grid_shape=(3, 3), rng=0)

        assert result.values.shape == (3, 3)


class TestPlot3D:
    def test_scan_2d_plot_3d_returns_3d_axes(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = scan_2d(custom_vqa_program, center=center, grid_shape=(3, 3), rng=0)
        fig, ax = result.plot_3d(show=False)

        try:
            assert fig is ax.figure
            # A surface was actually drawn, not merely a 3D-capable axes returned.
            assert any(isinstance(c, Poly3DCollection) for c in ax.collections)
        finally:
            plt.close(fig)

    def test_pca_scan_plot_3d_returns_3d_axes(self, vqe_program):
        samples = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])
        center = np.zeros(2)
        result = scan_pca(
            vqe_program, samples=samples, center=center, grid_shape=(3, 3)
        )
        fig, ax = result.plot_3d(show=False)

        try:
            assert fig is ax.figure
            assert any(isinstance(c, Poly3DCollection) for c in ax.collections)
        finally:
            plt.close(fig)

    def test_plot_3d_kwargs_forwarded(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = scan_2d(custom_vqa_program, center=center, grid_shape=(3, 3), rng=0)
        fig, ax = result.plot_3d(show=False, cmap="plasma", alpha=0.5)

        try:
            assert fig is ax.figure
            surface = ax.collections[-1]
            assert surface.get_cmap().name == "plasma"
            assert surface.get_alpha() == 0.5
        finally:
            plt.close(fig)


class TestGradientOverlay:
    def test_scan_2d_gradient_overlay_adds_quiver(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = scan_2d(custom_vqa_program, center=center, grid_shape=(4, 4), rng=0)
        fig, ax = result.plot(show=False, show_gradients=True)

        try:
            quivers = [c for c in ax.get_children() if type(c).__name__ == "Quiver"]
            assert len(quivers) == 1
        finally:
            plt.close(fig)

    def test_pca_scan_gradient_overlay_adds_quiver(self, vqe_program):
        samples = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])
        center = np.zeros(2)
        result = scan_pca(
            vqe_program, samples=samples, center=center, grid_shape=(4, 4)
        )
        fig, ax = result.plot(show=False, show_gradients=True)

        try:
            quivers = [c for c in ax.get_children() if type(c).__name__ == "Quiver"]
            assert len(quivers) == 1
        finally:
            plt.close(fig)

    def test_no_gradient_by_default(self, custom_vqa_program):
        center = np.zeros(custom_vqa_program.get_expected_param_shape()[1])
        result = scan_2d(custom_vqa_program, center=center, grid_shape=(3, 3), rng=0)
        fig, ax = result.plot(show=False)

        try:
            quivers = [c for c in ax.get_children() if type(c).__name__ == "Quiver"]
            assert len(quivers) == 0
        finally:
            plt.close(fig)


_VIZ_ATTRS = (
    "n_layers",
    "n_params_per_layer",
    "_best_params",
    "_progress_key",
    "_progress_emitter",
    "_supports_fixed_param_scans",
)
_VIZ_METHODS = (
    "_has_run_optimization",
    "_evaluate_cost_param_sets",
    "_evaluate_gradients",
    "_evaluate_hessian",
)
_PCA_SAMPLES = np.array([[-0.4, -0.2], [-0.2, 0.3], [0.2, -0.1], [0.4, 0.5]])


def _resolve(direction_x=None, direction_y=None, *, n_params=3, normalize=True):
    return _resolve_2d_directions(
        direction_x,
        direction_y,
        n_params=n_params,
        rng=np.random.default_rng(0),
        normalize_directions=normalize,
    )


def _assert_orthogonal(dx, dy):
    assert float(np.dot(dx, dy)) == pytest.approx(0.0, abs=1e-12)


def test_scan_2d_rejects_single_parameter_program(vqe_program, mocker):
    mocker.patch("divi.viz._api._n_program_params", return_value=1)

    with pytest.raises(ValueError, match="2D scans need at least 2 parameters, got 1"):
        scan_2d(vqe_program, center=np.zeros(1), grid_shape=(2, 2), rng=0)


@pytest.mark.parametrize(
    "scan, direction",
    [(scan_1d, "direction"), (scan_2d, "direction_x")],
    ids=["scan_1d", "scan_2d"],
)
def test_a_direction_whose_norm_underflows_is_zero(vqe_program, scan, direction):
    with pytest.raises(ValueError, match=f"{direction} must be non-zero"):
        scan(vqe_program, center=np.zeros(2), **{direction: [1e-200, 0.0]})


def test_a_tiny_orthogonal_sample_stays_orthogonal():
    dx, dy = _resolve(direction_x=1e-16 * np.array([1.0, 0.0, 0.0]))

    _assert_orthogonal(dx, dy)


@pytest.mark.parametrize(
    "normalize, expected_x, expected_y",
    [(True, [1.0, 0.0], [0.0, 1.0]), (False, [2.0, 0.0], [0.0, 3.0])],
    ids=["normalised", "raw"],
)
def test_resolve_2d_given_directions(normalize, expected_x, expected_y):
    dx, dy = _resolve([2.0, 0.0], [0.0, 3.0], n_params=2, normalize=normalize)

    np.testing.assert_allclose(dx, expected_x)
    np.testing.assert_allclose(dy, expected_y)


@pytest.mark.parametrize("normalize", [True, False], ids=["normalised", "raw"])
@pytest.mark.parametrize("given", ["x", "y"])
def test_resolve_2d_fills_missing_direction_orthogonally(given, normalize):
    ref = np.array([0.0, 3.0, 4.0])

    dx, dy = _resolve(**{f"direction_{given}": ref}, normalize=normalize)

    fixed, filled = (dx, dy) if given == "x" else (dy, dx)
    np.testing.assert_allclose(fixed, ref / 5.0 if normalize else ref)
    assert np.linalg.norm(filled) == pytest.approx(1.0 if normalize else 5.0)
    _assert_orthogonal(dx, dy)


@pytest.mark.parametrize("normalize", [True, False], ids=["normalised", "raw"])
def test_resolve_2d_random_pair(normalize):
    dx, dy = _resolve(normalize=normalize)

    assert np.linalg.norm(dy) == pytest.approx(np.linalg.norm(dx))
    assert bool(np.linalg.norm(dx) == pytest.approx(1.0)) is normalize
    _assert_orthogonal(dx, dy)


@pytest.mark.parametrize(
    "direction_x, direction_y, match",
    [
        ([1.0, 0.0], [0.0, 1.0, 0.0], "direction_x must have shape"),
        ([1.0, 0.0, 0.0], [0.0, 1.0], "direction_y must have shape"),
        ([1.0, 0.0], None, "direction_x must have shape"),
        (None, [1.0, 0.0], "direction_y must have shape"),
        ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], "must be non-zero"),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], "must be non-zero"),
        ([0.0, 0.0, 0.0], None, "direction_x must be non-zero"),
        (None, [0.0, 0.0, 0.0], "direction_y must be non-zero"),
        ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], "linearly independent"),
        ([1.0, 0.0, 0.0], [-2.0, 0.0, 0.0], "linearly independent"),
    ],
)
def test_resolve_2d_rejects_invalid_directions(direction_x, direction_y, match):
    with pytest.raises(ValueError, match=match):
        _resolve(direction_x, direction_y)


@pytest.mark.parametrize(
    "direction_x, direction_y",
    [([1.0, 0.0, 0.0], None), (None, [1.0, 0.0, 0.0]), (None, None)],
    ids=["x_given", "y_given", "neither"],
)
def test_resolve_2d_rejects_parallel_random_sample(mocker, direction_x, direction_y):
    mocker.patch(
        "divi.viz._api._sample_gaussian_direction",
        return_value=np.array([2.0, 0.0, 0.0]),
    )

    with pytest.raises(RuntimeError, match="parallel to the reference"):
        _resolve(direction_x, direction_y)


def test_scan_2d_parameter_sets_span_the_plane(vqe_program):
    center = np.array([0.1, -0.2])
    dx = np.array([2.0, 0.0])
    dy = np.array([0.0, 3.0])

    result = scan_2d(
        vqe_program,
        center=center,
        direction_x=dx,
        direction_y=dy,
        grid_shape=(3, 2),
        span_x=(-1.0, 1.0),
        span_y=(0.0, 0.5),
        normalize_directions=False,
    )

    np.testing.assert_allclose(result.x_offsets, [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(result.y_offsets, [0.0, 0.5])
    xx, yy = np.meshgrid(result.x_offsets, result.y_offsets)
    np.testing.assert_allclose(
        result.parameter_sets,
        center + xx.ravel()[:, None] * dx + yy.ravel()[:, None] * dy,
    )


@pytest.mark.parametrize(
    "direction, match",
    [(np.zeros(2), "direction must be non-zero"), (np.ones(3), "must have shape")],
)
def test_scan_1d_rejects_bad_direction(vqe_program, direction, match):
    with pytest.raises(ValueError, match=match):
        scan_1d(vqe_program, center=np.zeros(2), direction=direction, n_points=2)


def test_scan_interp_2d_random_y_orthogonal_to_non_unit_direction(vqe_program):
    result = scan_interp_2d(
        vqe_program, np.zeros(2), np.array([0.3, 0.4]), grid_shape=(2, 2), rng=0
    )

    _assert_orthogonal(result.direction_x, result.direction_y)


def test_evaluate_param_sets_reported_emits_progress(mocker):
    program = mocker.Mock()
    program._evaluate_cost_param_sets.return_value = {2: 3.0, 0: 1.0, 1: 2.0}

    values = _evaluate_param_sets_reported(
        program, np.zeros((3, 2)), scan_label="probe"
    )

    np.testing.assert_array_equal(values, [1.0, 2.0, 3.0])
    events = [c.args[0] for c in program._progress_emitter.call_args_list]
    assert [e.kind for e in events] == [
        EventKind.SHOW,
        EventKind.ADVANCE,
        EventKind.SHOW,
    ]
    assert all(e.progress_key is program._progress_key for e in events)
    assert "evaluating 3 parameter set(s)" in events[0].message
    assert events[1].amount == 3
    assert "finished (3 evaluations)" in events[2].message


@pytest.mark.parametrize("missing", _VIZ_ATTRS + _VIZ_METHODS)
def test_require_supported_program_rejects_missing_member(mocker, missing):
    program = mocker.Mock(spec=[n for n in _VIZ_ATTRS + _VIZ_METHODS if n != missing])

    with pytest.raises(TypeError, match="supports VariationalQuantumAlgorithm only"):
        _require_supported_program(program)


@pytest.mark.parametrize("method", _VIZ_METHODS)
def test_require_supported_program_rejects_non_callable_method(mocker, method):
    program = mocker.Mock(spec=_VIZ_ATTRS + _VIZ_METHODS)
    setattr(program, method, 0)

    with pytest.raises(TypeError, match="supports VariationalQuantumAlgorithm only"):
        _require_supported_program(program)


def test_require_supported_program_checks_fixed_parameter_space(mocker):
    program = mocker.Mock(spec=_VIZ_ATTRS + _VIZ_METHODS)
    program._supports_fixed_param_scans = True
    _require_supported_program(program)

    program._supports_fixed_param_scans = False
    with pytest.raises(NotImplementedError, match="no fixed parameter space"):
        _require_supported_program(program)


def test_resolve_center_requires_optimisation(vqe_program):
    with pytest.raises(ValueError, match="center must be provided"):
        _resolve_center(vqe_program, None)


@pytest.mark.parametrize(
    "best_params, expected",
    [
        pytest.param(np.array([[0.4, -0.3]]), [0.4, -0.3], id="best_params"),
        pytest.param(np.array([]), None, id="empty_best_params"),
    ],
)
def test_resolve_center_after_optimisation(vqe_program, mocker, best_params, expected):
    mocker.patch.object(vqe_program, "_has_run_optimization", return_value=True)
    vqe_program._best_params = best_params

    if expected is None:
        with pytest.raises(ValueError, match="center must be provided"):
            _resolve_center(vqe_program, None)
    else:
        np.testing.assert_array_equal(_resolve_center(vqe_program, None), expected)


def test_resolve_center_flattens_explicit_center_to_float(vqe_program):
    center = _resolve_center(vqe_program, [[1], [2]])

    assert center.dtype == np.float64
    np.testing.assert_array_equal(center, [1.0, 2.0])


def test_resolve_center_rejects_wrong_shape(vqe_program):
    with pytest.raises(ValueError, match="center must have shape"):
        _resolve_center(vqe_program, np.zeros(3))


@pytest.mark.parametrize(
    "samples, match",
    [
        pytest.param([[0.1, 0.2]], "at least two parameter vectors", id="one_sample"),
        pytest.param([0.1, 0.2], "2D array", id="flat"),
        pytest.param(
            [[0.1, 0.2, 0.3], [0.2, 0.1, 0.0]], "samples must have shape", id="width"
        ),
    ],
)
def test_scan_pca_rejects_bad_samples(vqe_program, samples, match):
    with pytest.raises(ValueError, match=match):
        scan_pca(vqe_program, samples=samples)


def test_scan_pca_collects_best_per_iteration_history(vqe_program, mocker):
    history = mocker.patch.object(
        vqe_program,
        "param_history",
        return_value=[row.reshape(1, -1) for row in _PCA_SAMPLES],
    )

    result = vqe_program.viz.scan_pca(grid_shape=(2, 2))

    history.assert_called_once_with(mode="best_per_iteration")
    assert result.projected_samples.shape == (len(_PCA_SAMPLES), 2)


def test_scan_pca_without_history_raises(vqe_program, mocker):
    mocker.patch.object(vqe_program, "param_history", return_value=[])

    with pytest.raises(ValueError, match="No param_history available"):
        vqe_program.viz.scan_pca()


@pytest.mark.parametrize(
    "offset, pad",
    [
        ((-0.5, 0.7), (-0.5, 0.7)),
        (0.3, (-0.3, 0.3)),
        (-0.3, (-0.3, 0.3)),
        ([-0.5, 0.7], (-0.5, 0.7)),
        (np.array([-0.5, 0.7]), (-0.5, 0.7)),
        (np.float32(0.25), (-0.25, 0.25)),
        (np.array(-0.25), (-0.25, 0.25)),
    ],
    ids=[
        "tuple",
        "scalar",
        "negative_scalar",
        "list",
        "array_pair",
        "numpy_scalar",
        "zero_dimensional_array",
    ],
)
@pytest.mark.parametrize("scale", [1.0, 0.05], ids=["unit_cloud", "small_cloud"])
@pytest.mark.parametrize(
    "center",
    [None, np.array([5.0, 3.0]), np.array([-5.0, -3.0])],
    ids=["sample_mean", "shifted_up", "shifted_down"],
)
def test_scan_pca_auto_span_pads_projected_extent(
    vqe_program, offset, pad, scale, center
):
    result = scan_pca(
        vqe_program,
        samples=scale * _PCA_SAMPLES,
        center=center,
        grid_shape=(3, 3),
        offset=offset,
    )

    proj = result.projected_samples
    for offsets, scores in (
        (result.x_offsets, proj[:, 0]),
        (result.y_offsets, proj[:, 1]),
    ):
        assert offsets[0] == pytest.approx(scores.min() + pad[0])
        assert offsets[-1] == pytest.approx(scores.max() + pad[1])


@pytest.mark.parametrize(
    ("span_kwarg", "fixed_offsets", "automatic_offsets"),
    [("span_x", "x_offsets", "y_offsets"), ("span_y", "y_offsets", "x_offsets")],
    ids=["span_x", "span_y"],
)
def test_scan_pca_one_span_leaves_the_other_axis_automatic(
    vqe_program, span_kwarg, fixed_offsets, automatic_offsets
):
    options = dict(samples=_PCA_SAMPLES, grid_shape=(3, 3))
    unspanned = scan_pca(vqe_program, **options)

    result = scan_pca(vqe_program, **options, **{span_kwarg: (-2.0, 3.0)})

    fixed = getattr(result, fixed_offsets)
    assert (fixed[0], fixed[-1]) == (-2.0, 3.0)
    np.testing.assert_allclose(
        getattr(result, automatic_offsets), getattr(unspanned, automatic_offsets)
    )


@pytest.mark.parametrize("offset", [[1.0, 2.0, 3.0], np.zeros((2, 2)), []])
def test_scan_pca_rejects_an_offset_that_is_not_a_scalar_or_pair(vqe_program, offset):
    with pytest.raises(ValueError, match="offset must be a scalar or a pair"):
        scan_pca(vqe_program, samples=_PCA_SAMPLES, grid_shape=(2, 2), offset=offset)


def test_scan_pca_flat_component_gets_unit_span(vqe_program, mocker, mock_landscape):
    mocker.patch("divi.viz._api._n_program_params", return_value=3)
    mock_landscape(vqe_program, lambda p: np.sum(p**2))
    samples = np.column_stack([_PCA_SAMPLES, np.zeros(len(_PCA_SAMPLES))])

    result = scan_pca(
        vqe_program,
        samples=samples,
        components_ids=(0, 2),
        grid_shape=(3, 3),
        offset=(-0.5, 0.7),
    )

    assert result.y_offsets[0] == pytest.approx(-1.5, abs=1e-9)
    assert result.y_offsets[-1] == pytest.approx(1.7, abs=1e-9)


@pytest.mark.parametrize(
    "center", [None, np.array([2.0, 3.0])], ids=["sample_mean", "explicit"]
)
def test_scan_pca_symmetric_grid_is_centred_on_anchor(vqe_program, center):
    result = scan_pca(
        vqe_program,
        samples=_PCA_SAMPLES,
        center=center,
        grid_shape=(3, 3),
        span_x=(-1.0, 1.0),
        span_y=(-1.0, 1.0),
    )

    anchor = _PCA_SAMPLES.mean(axis=0) if center is None else center
    np.testing.assert_allclose(
        result.parameter_sets.reshape(3, 3, 2)[1, 1], anchor, atol=1e-12
    )


@pytest.mark.parametrize(
    "seed",
    [np.int64(7), np.random.SeedSequence(7), np.random.PCG64(7)],
    ids=["numpy_integer", "seed_sequence", "bit_generator"],
)
def test_scan_2d_accepts_every_seed_numpy_does(vqe_program, seed):
    scan = scan_2d(vqe_program, center=np.zeros(2), grid_shape=(2, 2), rng=seed)

    assert scan.parameter_sets.shape == (4, 2)


_COMPLEX_CENTER = np.array([1.0 + 0.5j, 2.0])


_ZEROS, _ONES, _COMPLEX = np.zeros(2), np.ones(2), [1j, 0.0]


@pytest.mark.parametrize(
    "operation, kwargs, source",
    [
        (_resolve_center, {"center": _COMPLEX_CENTER}, "center"),
        (scan_1d, {"center": _COMPLEX_CENTER, "n_points": 2}, "center"),
        (scan_1d, {"center": _ZEROS, "direction": _COMPLEX}, "direction"),
        (scan_2d, {"center": _ZEROS, "direction_x": _COMPLEX}, "direction_x"),
        (scan_interp_1d, {"theta_1": _COMPLEX, "theta_2": _ONES}, "theta_1"),
        (
            scan_interp_2d,
            {"theta_1": _ZEROS, "theta_2": _ONES, "direction_y": _COMPLEX},
            "direction_y",
        ),
        (run_neb, {"theta_1": _ZEROS, "theta_2": _COMPLEX}, "theta_2"),
        (scan_pca, {"samples": _PCA_SAMPLES, "center": _COMPLEX_CENTER}, "center"),
        (scan_pca, {"samples": _PCA_SAMPLES * (1 + 1j)}, "samples"),
        (compute_hessian, {"center": _COMPLEX_CENTER}, "center"),
        (
            lambda program, **kwargs: program.viz.scan_pca(**kwargs),
            {"samples": _PCA_SAMPLES, "center": _COMPLEX_CENTER},
            "center",
        ),
    ],
    ids=[
        "resolve_center",
        "scan_1d-center",
        "scan_1d-direction",
        "scan_2d",
        "scan_interp_1d",
        "scan_interp_2d",
        "run_neb",
        "scan_pca-center",
        "scan_pca-samples",
        "compute_hessian",
        "viz_scan_pca",
    ],
)
def test_complex_vectors_are_rejected(vqe_program, operation, kwargs, source):
    message = (
        f"{source} must be real; got complex values with a non-zero imaginary part."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        operation(vqe_program, **kwargs)


def test_a_center_with_no_imaginary_part_is_taken_as_real(vqe_program):
    center = _resolve_center(vqe_program, np.array([1.0 + 0.0j, 2.0 + 0.0j]))

    assert center.dtype == np.float64
    np.testing.assert_array_equal(center, [1.0, 2.0])
