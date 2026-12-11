Visualising Variational Landscapes
==================================

The :mod:`divi.viz` module provides loss-landscape scans and analysis tools for
variational programs. It scans the local geometry of an objective around a
chosen parameter vector, interpolates between minima, computes curvature, and
finds minimum-energy paths between solutions.

Divi's scan API is inspired by `orqviz <https://github.com/zapata-engineering/orqviz>`_
(Zapata Engineering, Apache-2.0; see also `arXiv:2111.04695
<https://arxiv.org/abs/2111.04695>`_), but the implementation is specific to
Divi's program model, batching, and pipeline execution. Its scan geometry
follows orqviz's conventions. ``divi.viz`` provides 1D, 2D, PCA and
interpolation scans, Hessian eigenvalue analysis, Fourier power spectra,
gradient overlays, 3D rendering, trajectory overlays on PCA scans, and the
Nudged Elastic Band algorithm — all evaluated through Divi's batched cost
pipeline.

Scan Types
----------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Computes
     - Function
     - Result type
   * - Scan around a centre point
     - :func:`~divi.viz.scan_1d` / :func:`~divi.viz.scan_2d`
     - :class:`~divi.viz.Scan1DResult` / :class:`~divi.viz.Scan2DResult`
   * - Scan along principal components of an optimisation trajectory
     - :func:`~divi.viz.scan_pca`
     - :class:`~divi.viz.PCAScanResult`
   * - Scan along the line between two parameter vectors
     - :func:`~divi.viz.scan_interp_1d` / :func:`~divi.viz.scan_interp_2d`
     - :class:`~divi.viz.Scan1DResult` / :class:`~divi.viz.Scan2DResult`
   * - Matrix of second derivatives at a point
     - :func:`~divi.viz.compute_hessian`
     - :class:`~divi.viz.HessianResult`
   * - 2D FFT power spectrum of a scan
     - :func:`~divi.viz.compute_fourier_analysis_2d`
     - :class:`~divi.viz.Fourier2DResult`
   * - Minimum-energy path between two parameter vectors
     - :func:`~divi.viz.run_neb`
     - :class:`~divi.viz.NEBResult`

Every scan function returns a result object with a ``.plot()`` method for
quick visualisation. Two-dimensional results also have ``.plot_3d()`` for
surface rendering. The exception is :class:`~divi.viz.HessianResult`, which
has no ``.plot()``.

Basic Scans
-----------

The standalone API makes the scan call explicit:

.. dashboard-example: variational-landscape

.. code-block:: python

   import numpy as np
   from qiskit.circuit.library import RYGate, RZGate
   from qiskit.quantum_info import SparsePauliOp

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import GenericLayerAnsatz, VQE
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import HamiltonianProblem
   from divi.viz import scan_1d, scan_2d

   hamiltonian = SparsePauliOp.from_sparse_list(
       [("Z", [0], -1.0), ("ZZ", [0, 1], 0.5)], num_qubits=2
   )

   vqe = VQE(
       HamiltonianProblem(hamiltonian),
       ansatz=GenericLayerAnsatz([RYGate, RZGate]),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=12,
       backend=MaestroSimulator(shots=5000),
   )
   vqe.run()

   line = scan_1d(vqe, n_points=31, rng=0)
   plane = scan_2d(vqe, grid_shape=(21, 21), rng=0)

   line.plot(show=True)    # line chart of objective vs offset
   plane.plot(show=True)   # filled contour plot

``line.plot`` opens a matplotlib figure with the scanned offset on the x-axis and
the objective value on the y-axis. ``plane.plot`` renders a filled contour plot
over the two scan axes with the optimum at the centre, giving a 2-D picture of
the local loss landscape. Both return the underlying :class:`matplotlib.figure.Figure`
and :class:`matplotlib.axes.Axes` so you can customise the rendering.

.. invisible-code-block: python

   program = vqe
   theta_1 = np.asarray(vqe.best_params, dtype=float)
   theta_2 = theta_1 + 0.05
   other_params = theta_2

If ``center`` is omitted, the scan is centred on ``program.best_params`` from a
previous optimisation run.

By default, scalar spans use :math:`(-\pi, \pi)` along each scan axis. Omitted
directions are filled with random vectors (in 2D, the second axis is orthogonal
to the first). Pass an integer or :class:`numpy.random.Generator` as ``rng``
for reproducible slices.

Direction vectors are normalised to unit length by default, so span offsets are
in parameter-space Euclidean distance: ``offset=1.0`` moves exactly 1.0 in
parameter space regardless of the direction's original length. Set
``normalize_directions=False`` to use the raw direction vector, where
``offset=1.0`` moves by the full (unnormalised) direction. This matches the
orqviz convention.

Using ``program.viz``
---------------------

Supported variational programs also expose scan and analysis functions through a
convenience wrapper:

.. code-block:: python

   scan = vqe.viz.scan_2d(grid_shape=(25, 25), rng=0)
   fig, ax = scan.plot(show=True)

The wrapper exposes ``scan_1d``, ``scan_2d``, ``scan_pca``, ``scan_interp_1d``,
``scan_interp_2d``, ``compute_hessian``, and ``run_neb``. Utility functions
like :func:`~divi.viz.periodic_trajectory_wrap` and
:func:`~divi.viz.compute_fourier_analysis_2d` operate on results or arrays and should be
imported directly from :mod:`divi.viz`.

PCA Scans
---------

PCA scans build scan directions from the principal components of the
optimisation trajectory, showing the landscape along the directions that
captured the most variance during optimisation. See
`tutorials/visualization/viz_qaoa_pce_comparison.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/visualization/viz_qaoa_pce_comparison.py>`_
for an example.

Use :func:`~divi.viz.scan_pca` with parameter vectors from the optimisation
history:

.. code-block:: python

   from divi.viz import scan_pca

   samples = np.vstack(vqe.param_history(mode="best_per_iteration"))
   pca_scan = scan_pca(
       vqe,
       samples=samples,
       center=vqe.best_params,
       grid_shape=(21, 21),
       offset=0.2,   # expand grid 0.2 beyond the sample cloud (default is 1.0)
   )
   pca_scan.plot(show=True)   # cell heatmap with sample dots

``samples`` must have shape ``(n_samples, n_params)`` and span at least two
independent directions. After ``run()``, ``samples`` can be built by stacking
``program.param_history(mode="best_per_iteration")`` (one best row per callback)
or ``program.param_history(mode="all_evaluated")`` (every evaluated member).

Omit ``center`` to anchor the affine plane at the sample mean (orqviz
default). Pass ``center=program.best_params`` to translate the plane so the
same PC directions pass through the optimum.

Periodic Wrapping for PCA
~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~divi.viz.periodic_trajectory_wrap` wraps a trajectory over the
:math:`2\pi` period before it is passed to :func:`~divi.viz.scan_pca`:

.. code-block:: python

   from divi.viz import periodic_trajectory_wrap, scan_pca

   raw_samples = np.vstack(vqe.param_history(mode="best_per_iteration"))
   samples = periodic_trajectory_wrap(raw_samples)
   pca_scan = scan_pca(vqe, samples=samples, center=vqe.best_params)

The function iterates forward through the rows, wrapping each row relative to
its predecessor so that no single-step jump exceeds half a period.
``vqe.viz.scan_pca(wrap_periodic=True)`` does the same with each parameter's own
period, leaving parameters of unknown period unwrapped.

Trajectory Overlay
~~~~~~~~~~~~~~~~~~

Pass ``show_trajectory=True`` to :meth:`~divi.viz.PCAScanResult.plot` to draw
the optimisation path as a connected line on top of the heatmap:

.. code-block:: python

   pca_scan.plot(show=True, show_trajectory=True)

Start and end points are marked with distinct markers. You can combine
``show_trajectory`` with ``show_samples`` (scatter dots, enabled by default).

Interpolation Scans
-------------------

Use :func:`~divi.viz.scan_interp_1d` to evaluate the objective along the
straight line between two parameter vectors — for example, to check if there is
a barrier between two local minima:

.. code-block:: python

   from divi.viz import scan_interp_1d

   result = scan_interp_1d(program, theta_1=vqe.best_params, theta_2=other_params)
   result.plot(show=True)   # line chart with t on the x-axis

The offsets in the result are the interpolation parameter *t* ranging from 0
(``theta_1``) to 1 (``theta_2``).

:func:`~divi.viz.scan_interp_2d` extends this to 2D: the x-direction is the
interpolation vector and the y-direction is orthogonal (random if omitted):

.. code-block:: python

   from divi.viz import scan_interp_2d

   result = scan_interp_2d(program, theta_1, theta_2, grid_shape=(21, 21))
   result.plot(show=True)   # filled contour plot

Default spans are ``(-0.5, 1.5)`` along x (extending the interpolation line)
and ``(-0.5, 0.5)`` along y.

Hessian Analysis
----------------

:func:`~divi.viz.compute_hessian` computes the matrix of second partial
derivatives at a parameter point.

By default (``GradientMethod.PROGRAM``) the program computes its own Hessian by
the chain rule: the **parameter-shift rule** applied to its gradients, plus,
for a loss non-linear in the expectation values (as for
:class:`~divi.qprog.algorithms.PCE` and supervised losses), the loss's
curvature carried through the expectations' Jacobian. Pass
``gradient_method=GradientMethod.FINITE_DIFFERENCE`` for centred finite
differences of the loss with step ``eps``, which also cover QAOA with stochastic
or approximate trotterisation:

.. code-block:: python

   from divi.viz import GradientMethod

   # The program's own Hessian (default):
   hess = program.viz.compute_hessian()

   # Finite-difference alternative:
   hess = program.viz.compute_hessian(gradient_method=GradientMethod.FINITE_DIFFERENCE, eps=1e-4)

Via ``program.viz``, the center defaults to ``best_params``:

.. code-block:: python

   hess = program.viz.compute_hessian()  # at best_params

   # Eigenvalues are sorted ascending (smallest first).
   print("Eigenvalues:", hess.eigenvalues)
   # Ratio of smallest to largest eigenvalue; negative at a saddle point.
   print("Eigenvalue ratio:", hess.eigenvalues[0] / hess.eigenvalues[-1])

   # Use steepest-curvature directions for a 2D scan.
   d1, d2 = hess.top_eigenvectors(k=2)
   scan = program.viz.scan_2d(direction_x=d1, direction_y=d2)
   scan.plot(show=True)

With *n* parameters, the default evaluates the program's gradient at :math:`2n`
points (more for parameters with several frequencies, such as a QAOA cost
angle), whose values also give the expectations' Jacobian for a non-linear loss;
finite differences evaluate the loss at :math:`4n^2` points in one batch.

Fourier Analysis
----------------

:func:`~divi.viz.compute_fourier_analysis_2d` applies a 2D FFT to any
:class:`~divi.viz.Scan2DResult` or :class:`~divi.viz.PCAScanResult` and
returns the power spectrum:

.. code-block:: python

   from divi.viz import compute_fourier_analysis_2d

   spectrum = compute_fourier_analysis_2d(plane)
   spectrum.plot(show=True)   # heatmap of the power spectrum

Nudged Elastic Band (NEB)
-------------------------

.. warning::
   NEB is **experimental**.

:func:`~divi.viz.run_neb` finds a minimum-energy path by relaxing a chain of
images via gradient descent perpendicular to the chain tangent. Like
:func:`~divi.viz.compute_hessian`, it accepts a ``gradient_method`` parameter
(defaults to :attr:`~divi.viz.GradientMethod.PROGRAM`, the program's own
gradients); each step differentiates every image in one batch:

.. code-block:: python

   from divi.viz import run_neb

   result = run_neb(program, theta_1, theta_2, n_pivots=12, n_steps=50)
   result.plot(show=True)   # energy profile along the relaxed path

Set ``convergence_tol`` to stop early when the maximum pivot displacement falls
below a threshold:

.. code-block:: python

   result = run_neb(program, theta_1, theta_2, convergence_tol=1e-4)

3D Surface Plots
----------------

Both :class:`~divi.viz.Scan2DResult` and :class:`~divi.viz.PCAScanResult` have
a ``plot_3d()`` method for matplotlib 3D surface rendering:

.. code-block:: python

   plane.plot_3d(show=True)

Gradient Overlay
----------------

Pass ``show_gradients=True`` to any 2D ``.plot()`` call to overlay a quiver plot
of the numerical gradient (computed via :func:`numpy.gradient` on the grid, no
extra evaluations):

.. code-block:: python

   plane.plot(show=True, show_gradients=True)

Batching Behaviour
------------------

Scans evaluate all grid points in a single batched call through the program's
existing cost pipeline. This means scan evaluations reuse the same backend,
batching, and circuit-compilation behaviour as normal optimisation. A 41x41 grid
sends 1,681 parameter sets in one batch, not 1,681 separate evaluations.

Supported Programs
------------------

Scans apply to any
:class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`
with a fixed parameter space. A program whose parameter space changes during
optimisation raises ``NotImplementedError``.

Limitations:

- Scans keep the backend rules of ordinary cost evaluation: a cost read from raw counts still requires a sampling backend.

Next Steps
----------

- :doc:`optimizers` — early stopping and interpreting optimizer convergence data.
- :ref:`Result properties <reading-results>` — find parameter and loss
  histories on a variational program.
- :ref:`dry-run` — preview one cost-pipeline evaluation used by a landscape
  scan, not the full grid.
