# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""VQE fragment preparation: the fragment VQE program and its CCSD seed."""

import copy
import math
from collections.abc import Mapping
from contextlib import closing
from typing import Any
from warnings import warn

import numpy as np
from pyscf import cc, scf

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner, MaestroConfig, MaestroSimulator
from divi.qprog.algorithms import (
    VQE,
    AmplitudeSeededAnsatz,
    AmplitudeSeedError,
    Ansatz,
    ElectronCounts,
    LUCJAnsatz,
)
from divi.qprog.optimizers import Optimizer
from divi.qprog.problems import MolecularProblem

from ._preparation import run_fragment_coupled_cluster, run_fragment_mean_field
from ._state import FragmentSpec, FragmentState

# Below this the embedding potential's spin channels are the same to seeding precision.
_SEED_SPIN_ASYMMETRY_TOL = 1e-6

# Minimum energy gain over the reference determinant, in Hartree, for a seed to be used.
_SEED_ACCEPTANCE_MARGIN = 1e-4

# What a coupled-cluster solve raises on a fragment it cannot handle;
# ``numpy.linalg.LinAlgError`` is a ``ValueError``.
_CC_FAILURES = (ArithmeticError, RuntimeError, ValueError)

# Widest fragment whose seed is checked exactly (ten orbitals).
_SEED_CHECK_MAX_QUBITS = 20


class _FragmentVQE(VQE):
    """A fragment VQE whose fresh parameters can be supplied by the workflow.

    An explicit ``seed_params`` vector replaces VQE's default start.

    Raises:
        ValueError: If ``seed_params`` is given and its length does not match
            this VQE's parameter count.
    """

    def __init__(
        self,
        problem: MolecularProblem,
        *,
        seed_params: np.ndarray | None = None,
        **kwargs,
    ):
        super().__init__(problem, **kwargs)
        self._fragment_problem = problem
        if seed_params is None:
            self._seed_params = None
        else:
            seed_params = np.asarray(seed_params, dtype=float)
            if seed_params.shape != (self.n_params,):
                raise ValueError(
                    f"seed_params has shape {seed_params.shape}, but this "
                    f"VQE expects {self.n_params} parameters."
                )
            self._seed_params = seed_params

    def _initialize_param_sets(self):
        if self._seed_params is None:
            return super()._initialize_param_sets()
        return self.parameter_space.build_population(
            self._seed_params, self.optimizer.n_param_sets, self._rng
        )

    @property
    def sampled_problem(self) -> MolecularProblem:
        """The fragment's Hamiltonian in the basis it was sampled in."""
        return self._fragment_problem

    @property
    def orbital_rotation(self) -> np.ndarray:
        """Identity: a fragment VQE samples in the fragment's own orbitals."""
        return np.eye(self._fragment_problem.n_orbitals)


class _SeedUnavailable(Exception):
    """A fragment gets no CCSD seed; the message is the reason, one sentence."""


def _unrestricted_ccsd(h_eff: np.ndarray, g_frag: np.ndarray, spec: FragmentSpec):
    """Unrestricted CCSD on the fragment's reference determinant.

    Raises:
        _SeedUnavailable: If PySCF fails; non-convergence only warns.
    """
    n_orb = spec.n_orbitals
    occupations = np.zeros((2, n_orb))
    occupations[0, : spec.n_alpha] = 1.0
    occupations[1, : spec.n_beta] = 1.0
    mean_field = _embedded_mean_field(
        h_eff,
        g_frag,
        spec,
        np.array([np.eye(n_orb), np.eye(n_orb)]),
        occupations,
        unrestricted=True,
    )
    return _coupled_cluster(cc.UCCSD, "UCCSD", mean_field, spec)


def _coupled_cluster(solver, name: str, mean_field, spec: FragmentSpec):
    """``solver`` run on ``mean_field``.

    Raises:
        _SeedUnavailable: If PySCF raises a numerical or runtime error;
            non-convergence only warns.
    """
    try:
        return run_fragment_coupled_cluster(solver, name, mean_field, spec)
    except _CC_FAILURES as exc:
        raise _SeedUnavailable(f"the coupled-cluster solve raised: {exc}.") from exc


def _embedded_mean_field(
    h_eff: np.ndarray,
    g_frag: np.ndarray,
    spec: FragmentSpec,
    mo_coeff: np.ndarray,
    occupations: np.ndarray,
    *,
    unrestricted: bool,
):
    """A pyscf mean field carrying the fragment's integrals and reference.

    ``unrestricted`` selects UHF over RHF. No orbital energies or SCF energy are
    set, since coupled cluster builds its Fock matrix from ``mo_coeff`` and
    ``mo_occ``.
    """
    mean_field = run_fragment_mean_field(
        scf.UHF if unrestricted else scf.RHF, h_eff, g_frag, spec
    )
    mean_field.mo_coeff = mo_coeff
    mean_field.mo_occ = occupations
    return mean_field


def _unrestricted_amplitudes(
    coupled_cluster,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A restricted CCSD solution's ``(t1, t2)`` in UCCSD's spin-blocked layout."""
    t1, t2 = np.asarray(coupled_cluster.t1), np.asarray(coupled_cluster.t2)
    t2_same_spin = t2 - t2.transpose(0, 1, 3, 2)
    return (t1, t1), (t2_same_spin, t2, t2_same_spin)


def _compute_seed_energy_gain(
    seed: np.ndarray,
    hamiltonian,
    ansatz: Ansatz,
    n_qubits: int,
    n_layers: int,
    electron_counts: ElectronCounts,
) -> float:
    """How far below the reference determinant the seed sits, in Hartree.

    Positive means the seed is an improvement. ``inf`` means the fragment is too
    wide to check exactly, so the caller accepts the seed unchecked. A seed built
    in the wrong orbital basis can land above the reference determinant. All-zero
    parameters realise the reference determinant exactly, so it is the baseline.
    """
    if n_qubits > _SEED_CHECK_MAX_QUBITS:
        return math.inf

    hamiltonian = ansatz.transform_observable(hamiltonian)
    # Exact and in double precision, whatever backend the run itself uses.
    with closing(
        MaestroSimulator(maestro_config=MaestroConfig(simulation_type="Statevector"))
    ) as simulator:
        reference, seeded = (
            simulator.expectation_value(
                ansatz.build(params, n_qubits, n_layers, electron_counts), hamiltonian
            )
            for params in (np.zeros_like(seed), seed)
        )
    return reference - seeded


def _compute_ccsd_seeds(
    h_eff: np.ndarray,
    g_frag: np.ndarray,
    spec: FragmentSpec,
    n_layers: int,
    ansatz: Ansatz,
) -> list[np.ndarray]:
    """Map a fragment's CCSD amplitudes onto candidate ansatz parameter vectors.

    A fresh fragment's first round is seeded from coupled-cluster amplitudes
    computed on its own effective integrals instead of the optimiser's random
    initial guess.

    The ansatz maps the amplitudes onto its own parameters
    (:meth:`~divi.qprog.algorithms.AmplitudeSeededAnsatz.params_from_amplitudes`).
    A spin-imbalanced fragment (``n_alpha != n_beta``) is seeded from
    unrestricted CCSD, a balanced one from restricted CCSD.

    CCSD runs in the fragment's own orbitals on the ansatz's reference
    determinant, not on SCF canonical orbitals, which would permute the
    amplitudes onto the wrong excitations. :func:`_compute_seed_energy_gain` rejects a
    seed that still went wrong.

    Args:
        h_eff: Fragment's effective one-body integrals, shape
            ``(n_orbitals, n_orbitals)``.
        g_frag: Fragment's bare two-body integrals, shape
            ``(n_orbitals,) * 4``.
        spec: Fragment specification.
        n_layers: Ansatz layers to seed.
        ansatz: The fragment's configured ansatz, whose options fix the
            parameter layout the seed has to fill.

    Returns:
        The ansatz's seed, then, for a refitting
        :class:`~divi.qprog.algorithms.LUCJAnsatz`, the seed without refit,
        which wins where a refit lands above the reference.

    Raises:
        _SeedUnavailable: If ``ansatz`` is not an
            :class:`~divi.qprog.algorithms.AmplitudeSeededAnsatz`, the
            coupled-cluster calculation raises, or the ansatz cannot map the
            amplitudes. Non-convergence only warns.
    """
    if not isinstance(ansatz, AmplitudeSeededAnsatz):
        raise _SeedUnavailable(
            f"no CCSD correspondence is defined for {type(ansatz).__name__}."
        )

    if spec.n_alpha != spec.n_beta:
        coupled_cluster = _unrestricted_ccsd(h_eff, g_frag, spec)
        t1, t2 = coupled_cluster.t1, coupled_cluster.t2
    else:
        n_orb = spec.n_orbitals
        occupations = np.zeros(n_orb)
        occupations[: spec.n_alpha] = 2.0
        mean_field = _embedded_mean_field(
            h_eff, g_frag, spec, np.eye(n_orb), occupations, unrestricted=False
        )
        coupled_cluster = _coupled_cluster(cc.CCSD, "CCSD", mean_field, spec)
        t1, t2 = _unrestricted_amplitudes(coupled_cluster)

    seeders = [ansatz]
    if isinstance(ansatz, LUCJAnsatz) and ansatz.refit:
        plain = copy.copy(ansatz)
        plain.refit, plain.regularization = False, 0.0
        seeders.append(plain)
    reference = ElectronCounts(spec.n_alpha + spec.n_beta, spec.n_alpha, spec.n_beta)
    try:
        return [
            seeder.params_from_amplitudes(
                t1, t2, 2 * spec.n_orbitals, reference, n_layers
            )
            for seeder in seeders
        ]
    except AmplitudeSeedError as error:
        raise _SeedUnavailable(str(error)) from error


def build_fragment_vqe(
    problem: MolecularProblem,
    fragment: FragmentState,
    *,
    ansatz: Ansatz,
    optimizer: Optimizer,
    max_iterations: int,
    backend: CircuitRunner,
    seed: int,
    options: Mapping[str, Any],
) -> _FragmentVQE:
    """Build one fragment's VQE from its embedded problem.

    A fresh fragment (``fragment.params is None``) is seeded from its own CCSD
    amplitudes via :func:`_compute_ccsd_seeds`, keeping the candidate that gains
    most over the reference determinant; a warm-started fragment uses
    ``fragment.params`` and never calls CCSD.

    Seeding uses the spin-averaged embedding potential, which affects only the
    starting point; the optimised Hamiltonian keeps both channels. A materially
    asymmetric embedding is warned about, since the seed can land in a
    different basin than the symmetry-broken solution.

    Warns:
        UserWarning: If the embedding's spin channels differ materially, or the
            fragment gets no CCSD seed and falls back to VQE's default start.
    """
    h_alpha, h_beta = problem.one_body, problem.one_body_beta

    if fragment.params is not None:
        seed_params = fragment.params
    else:
        n_qubits = 2 * problem.n_orbitals
        n_layers = options.get("n_layers", 1)
        electron_counts = ElectronCounts(
            problem.n_electrons, problem.n_alpha, problem.n_beta
        )
        spin_asymmetry = float(np.abs(h_alpha - h_beta).max())
        if spin_asymmetry > _SEED_SPIN_ASYMMETRY_TOL:
            warn(
                f"CCSD seeding for fragment {fragment.spec.orbitals} averages "
                f"embedding-potential spin channels that differ by "
                f"{spin_asymmetry:.3e} Hartree. The seed may sit in a "
                "different basin than the symmetry-broken solution; the "
                "optimised Hamiltonian keeps both channels.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        try:
            seeds = _compute_ccsd_seeds(
                0.5 * (h_alpha + h_beta),
                problem.two_body,
                fragment.spec,
                n_layers,
                ansatz,
            )
            gains = [
                _compute_seed_energy_gain(
                    seed,
                    problem.hamiltonian,
                    ansatz,
                    n_qubits,
                    n_layers,
                    electron_counts,
                )
                for seed in seeds
            ]
            best = int(np.argmax(gains))
            seed_params, gain = seeds[best], gains[best]
            if gain < _SEED_ACCEPTANCE_MARGIN:
                raise _SeedUnavailable(
                    f"the seed gains {gain:.3e} Hartree over the reference "
                    f"determinant, below the {_SEED_ACCEPTANCE_MARGIN:g} required."
                )
        except _SeedUnavailable as reason:
            warn(
                f"CCSD seeding skipped for fragment {fragment.spec.orbitals}: "
                f"{reason} Falling back to VQE's default start.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
            seed_params = None

    return _FragmentVQE(
        problem,
        ansatz=ansatz,
        optimizer=copy.deepcopy(optimizer),
        max_iterations=max_iterations,
        backend=backend,
        seed=seed,
        seed_params=seed_params,
        **options,
    )
