# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for LASSQD's VQE fragment preparation: the fragment VQE and its CCSD seed."""

import itertools
import math

import ffsim
import ffsim.qiskit
import numpy as np
import pytest
from pyscf import cc, fci, scf
from pyscf.cc import addons as cc_addons
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.backends import MaestroSimulator
from divi.circuits._core import lower_to_basis_gates
from divi.hamiltonians._openfermion import _spo_from_integrals
from divi.qprog.algorithms import (
    ElectronCounts,
    LUCJAnsatz,
    QCCAnsatz,
    UCCSDAnsatz,
)
from divi.qprog.algorithms._ansatze import (
    decompose_orbital_rotation,
    n_rotation_params,
    uccsd_excitations,
)
from divi.qprog.ensembles.lassqd import _preparation, _vqe_preparation
from divi.qprog.ensembles.lassqd._integrals import (
    AOIntegrals,
    build_fragment_effective_integrals,
    transform_integrals,
)
from divi.qprog.ensembles.lassqd._state import FragmentSpec, FragmentState
from divi.qprog.optimizers import GridSearchOptimizer
from divi.qprog.problems import HamiltonianProblem
from tests._helpers import exact_match
from tests.qprog.algorithms._helpers import one_pair_amplitudes
from tests.qprog.ensembles.lassqd._helpers import (  # noqa: F401
    H4_WHOLE_SPACE,
    H8_HALF_CHAINS,
    ansatz_energy,
    cobyla,
    embedded_fragment_ccsd,
    fragment_integrals,
    fragment_problem,
    h4_chain_mean_field,
    h8_frontier_lassqd,
)


def test_fragment_vqe_rejects_mismatched_seed_params_length(dummy_expval_backend):
    problem = HamiltonianProblem(SparsePauliOp(["ZZ"], [1.0]), n_electrons=2)
    baseline = _vqe_preparation._FragmentVQE(
        problem,
        ansatz=LUCJAnsatz(),
        optimizer=cobyla(),
        backend=dummy_expval_backend,
    )
    bad_params = np.ones(baseline.n_params + 1)

    with pytest.raises(ValueError, match="seed_params"):
        _vqe_preparation._FragmentVQE(
            problem,
            ansatz=LUCJAnsatz(),
            optimizer=cobyla(),
            backend=dummy_expval_backend,
            seed_params=bad_params,
        )


def test_fragment_vqe_samples_its_own_problem_in_its_own_basis(
    dummy_expval_backend,
):
    """SQD reduces every fragment program through ``sampled_problem`` and
    ``orbital_rotation``; a VQE samples in the fragment's own orbitals, so its
    rotation is the identity."""
    spec = FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1)
    problem = fragment_problem(
        np.array([[-1.0, 0.1], [0.1, 0.5]]),
        np.array([[-0.9, 0.2], [0.2, 0.4]]),
        np.full((2,) * 4, 0.05),
        spec,
    )
    program = _vqe_preparation._FragmentVQE(
        problem,
        ansatz=UCCSDAnsatz(),
        optimizer=cobyla(),
        backend=dummy_expval_backend,
    )

    assert program.sampled_problem is problem
    np.testing.assert_array_equal(program.orbital_rotation, np.eye(2))


_FALLBACK = "Falling back to VQE's default start."


def test_an_ansatz_without_a_ccsd_correspondence_gets_no_seed():
    # Neither the t1/t2 read-off nor the factorization means anything for an
    # ansatz whose parameters are unrelated to coupled-cluster amplitudes.
    spec = FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1)

    with pytest.raises(
        _vqe_preparation._SeedUnavailable,
        match=exact_match("no CCSD correspondence is defined for QCCAnsatz."),
    ):
        _vqe_preparation._compute_ccsd_seeds(
            np.eye(2), np.zeros((2,) * 4), spec, 1, QCCAnsatz()
        )


def _h4_as_one_fragment(mean_field):
    """``(h_eff, g_frag)`` for H4's whole canonical-MO space as one fragment."""
    integrals = transform_integrals(
        AOIntegrals.of(mean_field.mol),
        np.asarray(mean_field.mo_coeff),
        n_core=0,
        n_act=4,
    )
    placeholder = FragmentState(
        spec=H4_WHOLE_SPACE, rdm1=np.zeros((4, 4)), rdm2=np.zeros((4, 4, 4, 4))
    )
    h_eff, _, g_frag = build_fragment_effective_integrals(integrals, [placeholder], 0)
    return h_eff, g_frag


def test_ccsd_seed_params_uses_amplitude_correspondence_for_uccsd(
    h4_chain_mean_field, default_test_simulator
):
    """The seed's exact-statevector energy must land near the fragment's own
    CCSD energy, and clearly beats a permutation of the same values.

    A fragment with only one double excitation (e.g. a minimal H2 fragment)
    cannot exercise ordering, sign, or magnitude errors: with a single value
    there is nothing to permute, no crossed-spin case, and no scale to get
    wrong. This uses a single 4-orbital fragment (8 singles, 18 doubles of
    differing sign) so a scrambled index map, a wrong spin pairing, or an
    un-doubled amplitude all produce a detectably worse energy.
    """
    spec = H4_WHOLE_SPACE
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    (seed,) = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, spec, 1, UCCSDAnsatz()
    )

    coupled_cluster = cc.CCSD(h4_chain_mean_field)
    coupled_cluster.kernel()
    ccsd_electronic_energy = (
        coupled_cluster.e_tot - h4_chain_mean_field.mol.energy_nuc()
    )

    seed_energy = ansatz_energy(default_test_simulator, seed, h_eff, g_frag, spec)
    permuted_energy = ansatz_energy(
        default_test_simulator,
        np.random.default_rng(0).permutation(seed),
        h_eff,
        g_frag,
        spec,
    )

    assert seed_energy == pytest.approx(ccsd_electronic_energy, abs=1e-3)
    assert seed_energy < permuted_energy - 0.05


def test_a_restricted_solution_converts_to_the_unrestricted_amplitudes(
    h4_chain_mean_field,
):
    """On a closed-shell fragment UCCSD and RCCSD amplitudes coincide, so a
    restricted solution stands in for an unrestricted one once put in UCCSD's
    spin-blocked layout."""
    spec = H4_WHOLE_SPACE
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    converted = _vqe_preparation._unrestricted_amplitudes(
        embedded_fragment_ccsd(h_eff, g_frag, spec)
    )
    solved = _vqe_preparation._unrestricted_ccsd(h_eff, g_frag, spec)

    for converted_block, solved_block in zip(
        (*converted[0], *converted[1]), (*solved.t1, *solved.t2)
    ):
        np.testing.assert_allclose(converted_block, solved_block, atol=1e-6)


def test_a_spin_polarised_uccsd_seed_recovers_correlation(
    h4_chain_mean_field, default_test_simulator
):
    """Three alpha and one beta electron in H4's four orbitals: the seed from
    unrestricted CCSD must recover most of the sector's correlation energy."""
    spec = FragmentSpec(orbitals=(0, 1, 2, 3), n_alpha=3, n_beta=1)
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)
    n_params = UCCSDAnsatz().n_params_per_layer(
        8, ElectronCounts(4, spec.n_alpha, spec.n_beta)
    )

    (seed,) = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, spec, 1, UCCSDAnsatz()
    )

    exact = fci.direct_spin1.kernel(h_eff, g_frag, 4, (3, 1))[0]
    reference, seeded = (
        ansatz_energy(default_test_simulator, params, h_eff, g_frag, spec)
        for params in (np.zeros(n_params), seed)
    )
    assert seeded > exact - 1e-8
    assert (reference - seeded) / (reference - exact) > 0.9


@pytest.mark.parametrize(
    "ansatz, min_recovered_fraction",
    [(UCCSDAnsatz(), 0.9), (LUCJAnsatz(), 0.8)],
    ids=["uccsd", "lucj"],
)
def test_seed_beats_the_reference_determinant_in_a_localized_basis(
    dummy_expval_backend, default_test_simulator, ansatz, min_recovered_fraction
):
    """The seed must recover correlation in the basis the fragments actually use.

    The canonical-MO test above cannot see this: there the fragment basis and
    the basis an SCF on the fragment's integrals converges to coincide. Real
    fragments are localized, and an SCF rotates within their occupied and
    virtual blocks, permuting which amplitude belongs to which orbital pair.
    Amplitudes read off that rotated solution seeded a state *above* the
    reference determinant.

    LUCJ's seed maps ffsim's factorisation through sign conventions -- the
    sandwiched block's conjugate transpose, the ``RZZ(-J / 2)`` pair term, the
    phases moved into the trailing rotation -- and getting one wrong leaves the
    seed at the reference. Its refit seed recovered 0.93 of the correlation
    when measured.
    """
    ensemble = h8_frontier_lassqd(dummy_expval_backend)
    state = ensemble.initial_state()

    for index, fragment in enumerate(state.fragments):
        spec = fragment.spec
        h_alpha, h_beta, g_frag = fragment_integrals(
            ensemble, state.mo_coeff, state.fragments, index
        )
        n_params = ansatz.n_params_per_layer(
            2 * spec.n_orbitals, ElectronCounts(spec.n_alpha + spec.n_beta)
        )
        exact = fci.direct_spin1.kernel(
            h_alpha, g_frag, spec.n_orbitals, (spec.n_alpha, spec.n_beta)
        )[0]
        seed = _vqe_preparation._compute_ccsd_seeds(
            0.5 * (h_alpha + h_beta), g_frag, spec, 1, ansatz
        )[0]

        reference, seeded = (
            ansatz_energy(default_test_simulator, params, h_alpha, g_frag, spec, ansatz)
            for params in (np.zeros(n_params), seed)
        )

        assert seeded > exact - 1e-8
        assert (reference - seeded) / (reference - exact) > min_recovered_fraction


def _compute_fragment_seed_gains(
    ansatz,
    h_alpha,
    h_beta,
    g_frag,
    spec,
    seed_integrals=None,
    permute=False,
):
    """``_compute_seed_energy_gain`` of each candidate seed on one fragment's
    integrals.

    ``seed_integrals`` builds the seeds from a *different* ``(h, g)`` than the
    Hamiltonian they are scored against, which is what a basis mismatch is.
    ``permute`` scores permutations of the seeds instead.
    """
    electron_counts = ElectronCounts(
        spec.n_alpha + spec.n_beta, spec.n_alpha, spec.n_beta
    )
    hamiltonian = _spo_from_integrals(
        h_alpha, g_frag, constant=0.0, one_body_beta=h_beta
    )
    h_seed, g_seed = seed_integrals or (0.5 * (h_alpha + h_beta), g_frag)
    seeds = _vqe_preparation._compute_ccsd_seeds(h_seed, g_seed, spec, 1, ansatz)
    if permute:
        seeds = [np.random.default_rng(0).permutation(seed) for seed in seeds]
    return [
        _vqe_preparation._compute_seed_energy_gain(
            seed, hamiltonian, ansatz, 2 * spec.n_orbitals, 1, electron_counts
        )
        for seed in seeds
    ]


def _compute_fragment_seed_gain(*args, **kwargs):
    """The best of :func:`_compute_fragment_seed_gains`, as
    ``build_fragment_vqe`` keeps it."""
    return max(_compute_fragment_seed_gains(*args, **kwargs))


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_seed_acceptance_rejects_amplitudes_on_the_wrong_excitations(dummy_simulator):
    """The failure class the check exists for, and the one a stationarity
    precondition provably cannot see.

    Running CCSD in a basis rotated within the occupied and virtual blocks --
    what an SCF canonicalization does -- leaves the reference determinant's
    energy identical while permuting which amplitude belongs to which orbital
    pair. ``F_ov`` transforms as ``U_o^T F_ov U_v``, so a stationarity check
    stays satisfied throughout. Permuting the seed vector is that same corruption
    applied directly, and the energy comparison catches it.
    """
    ensemble = h8_frontier_lassqd(dummy_simulator)
    state = ensemble.initial_state()
    spec = state.fragments[0].spec
    h_eff, _, g_frag = fragment_integrals(ensemble, state.mo_coeff, state.fragments, 0)

    def gain(permute):
        return _compute_fragment_seed_gain(
            UCCSDAnsatz(), h_eff, h_eff, g_frag, spec, permute=permute
        )

    assert gain(permute=False) > _vqe_preparation._SEED_ACCEPTANCE_MARGIN
    assert gain(permute=True) < _vqe_preparation._SEED_ACCEPTANCE_MARGIN


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_seed_acceptance_admits_a_polarized_non_stationary_fragment(dummy_simulator):
    """A spin-polarized fragment has no shared spatial basis making both spin
    channels Hartree-Fock stationary, so the old precondition refused it
    outright -- which is what left the diiron benchmark unseeded. The seed is
    worth keeping there; for LUCJ that is the plain seed, as the refit one lands
    above the reference (see the test below)."""
    ensemble = h8_frontier_lassqd(
        dummy_simulator, local_spins=[2, -2], fragment_atoms=H8_HALF_CHAINS
    )
    state = ensemble.initial_state()
    spec = state.fragments[0].spec
    assert spec.n_alpha != spec.n_beta
    h_alpha, h_beta, g_frag = fragment_integrals(
        ensemble, state.mo_coeff, state.fragments, 0
    )

    gain = _compute_fragment_seed_gain(
        LUCJAnsatz(trailing_rotation=True), h_alpha, h_beta, g_frag, spec
    )

    assert gain > _vqe_preparation._SEED_ACCEPTANCE_MARGIN


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_a_refit_lucj_seed_can_land_above_the_reference_where_the_plain_one_gains(
    dummy_simulator,
):
    """Why a refitting LUCJ also offers a plain seed: on this polarised
    fragment the refit one is worse than the reference determinant."""
    ensemble = h8_frontier_lassqd(
        dummy_simulator, local_spins=[2, -2], fragment_atoms=H8_HALF_CHAINS
    )
    state = ensemble.initial_state()
    spec = state.fragments[0].spec
    h_alpha, h_beta, g_frag = fragment_integrals(
        ensemble, state.mo_coeff, state.fragments, 0
    )

    refit_gain, plain_gain = _compute_fragment_seed_gains(
        LUCJAnsatz(trailing_rotation=True), h_alpha, h_beta, g_frag, spec
    )

    assert refit_gain < 0 < plain_gain


@pytest.mark.parametrize(
    "ansatz, n_seeds",
    [
        (LUCJAnsatz(), 2),
        (LUCJAnsatz(refit=False), 1),
        (UCCSDAnsatz(), 1),
    ],
    ids=["lucj-refit", "lucj-plain", "uccsd"],
)
def test_only_a_refitting_lucj_offers_a_plain_seed_too(
    h4_chain_mean_field, ansatz, n_seeds
):
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    seeds = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, H4_WHOLE_SPACE, 1, ansatz
    )

    assert len(seeds) == n_seeds


def test_the_plain_seed_is_the_refit_free_ansatzs_seed(h4_chain_mean_field):
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    _, plain = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, H4_WHOLE_SPACE, 1, LUCJAnsatz(regularization=0.1)
    )

    (expected,) = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, H4_WHOLE_SPACE, 1, LUCJAnsatz(refit=False)
    )
    np.testing.assert_array_equal(plain, expected)


@pytest.mark.parametrize("better", [0, 1], ids=["refit-better", "plain-better"])
def test_fragment_vqe_keeps_the_seed_that_gains_most(
    h4_chain_mean_field, dummy_expval_backend, mocker, better
):
    n_params = LUCJAnsatz().n_params_per_layer(8, ElectronCounts(4, 2, 2))
    candidates = [np.full(n_params, 0.1), np.full(n_params, 0.2)]
    mocker.patch.object(
        _vqe_preparation, "_compute_ccsd_seeds", return_value=candidates
    )
    gains = [0.01, 0.01]
    gains[better] = 0.02
    mocker.patch.object(
        _vqe_preparation, "_compute_seed_energy_gain", side_effect=gains
    )
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    program = _h4_fragment_vqe(
        dummy_expval_backend, h_eff, h_eff, g_frag, ansatz=LUCJAnsatz()
    )

    np.testing.assert_array_equal(program._seed_params, candidates[better])


def test_lucj_seed_gain_is_the_energy_drop_of_the_ansatz_state(
    dummy_simulator, default_test_simulator
):
    ensemble = h8_frontier_lassqd(dummy_simulator)
    state = ensemble.initial_state()
    spec = state.fragments[0].spec
    h_eff, _, g_frag = fragment_integrals(ensemble, state.mo_coeff, state.fragments, 0)
    ansatz = LUCJAnsatz(refit=False)
    n_params = ansatz.n_params_per_layer(
        2 * spec.n_orbitals, ElectronCounts(spec.n_alpha + spec.n_beta)
    )
    (seed,) = _vqe_preparation._compute_ccsd_seeds(h_eff, g_frag, spec, 1, ansatz)
    reference, seeded = (
        ansatz_energy(default_test_simulator, params, h_eff, g_frag, spec, ansatz)
        for params in (np.zeros(n_params), seed)
    )

    gain = _compute_fragment_seed_gain(ansatz, h_eff, h_eff, g_frag, spec)

    assert gain == pytest.approx(reference - seeded, abs=1e-9)


def test_seed_gain_is_infinite_for_a_fragment_too_wide_to_check():
    """Above the exact-check width the seed is accepted unchecked rather than
    discarded: refusing a good seed is the failure this replaced."""
    spec = FragmentSpec(orbitals=tuple(range(11)), n_alpha=2, n_beta=2)
    n_qubits = 2 * spec.n_orbitals
    assert n_qubits > _vqe_preparation._SEED_CHECK_MAX_QUBITS

    gain = _vqe_preparation._compute_seed_energy_gain(
        np.zeros(4), object(), LUCJAnsatz(), n_qubits, 1, ElectronCounts(4, 2, 2)
    )

    assert gain == math.inf


def test_seed_acceptance_checks_a_fragment_at_the_exact_check_width(mocker):
    ansatz = mocker.Mock(
        build=mocker.Mock(return_value=QuantumCircuit(1)),
        transform_observable=lambda observable: observable,
    )
    n_qubits = _vqe_preparation._SEED_CHECK_MAX_QUBITS

    gain = _vqe_preparation._compute_seed_energy_gain(
        np.ones(3), SparsePauliOp("Z"), ansatz, n_qubits, 1, ElectronCounts(1)
    )

    assert gain == 0.0
    assert [call.args[1] for call in ansatz.build.call_args_list] == [n_qubits] * 2


def test_the_seed_check_lowers_the_ansatz_before_simulating(mocker):
    """An unlowered evolution gate is simulated as a dense full-register matrix,
    64 GiB at 16 qubits."""
    submit = mocker.spy(MaestroSimulator, "submit_circuits")
    electron_counts = ElectronCounts(4, 2, 2)
    ansatz = UCCSDAnsatz()
    n_params = ansatz.n_params_per_layer(8, electron_counts)

    _vqe_preparation._compute_seed_energy_gain(
        np.full(n_params, 0.1), SparsePauliOp("Z" * 8), ansatz, 8, 1, electron_counts
    )

    circuits = [
        circuit for call in submit.call_args_list for circuit in call.args[1].values()
    ]
    assert len(circuits) == 2
    assert not any("PauliEvolution" in circuit.count_ops() for circuit in circuits)


def test_uccsd_seed_singles_match_the_ccsd_t1_amplitudes(h4_chain_mean_field):
    """The energy assertion above cannot cover the singles, so pin their values.

    That fragment's orbitals are canonical MOs, so ``t1`` is
    Brillouin-suppressed: measured ``max|t1|`` is 1.25e-03 against ``max|t2|``
    of 8.2e-02. Zeroing every single moves the seeded energy by 7.5e-06 and
    sign-flipping them by 2.4e-05 -- both far inside that test's 1e-3 tolerance,
    so the whole singles block could be scrambled or deleted unnoticed. The
    doubles are caught there with 40x margin.
    """
    spec = H4_WHOLE_SPACE
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    (seed,) = _vqe_preparation._compute_ccsd_seeds(
        h_eff, g_frag, spec, 1, UCCSDAnsatz()
    )

    embedded = embedded_fragment_ccsd(h_eff, g_frag, spec)
    t1_spin = cc_addons.spatial2spin(embedded.t1)

    n_spatial, n_occupied = spec.n_orbitals, spec.n_alpha
    singles_seen = 0
    for index, (occupied, unoccupied) in enumerate(
        uccsd_excitations(n_spatial, (n_occupied, n_occupied))
    ):
        if len(occupied) != 1:
            continue
        spin_o, spatial_o = divmod(occupied[0], n_spatial)
        spin_u, spatial_u = divmod(unoccupied[0], n_spatial)
        expected = -t1_spin[
            2 * spatial_o + spin_o, 2 * (spatial_u - n_occupied) + spin_u
        ]
        assert seed[index] == pytest.approx(expected, abs=1e-12)
        singles_seen += 1

    assert singles_seen == 8
    # Guards against the whole block being zero, which the loop above would
    # otherwise accept if t1 itself came back empty.
    assert np.abs(t1_spin).max() > 1e-6


_ONE_PAIR_SPEC = FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1)

_SEEDED_ANSATZES = [
    pytest.param(UCCSDAnsatz(), id="uccsd"),
    pytest.param(LUCJAnsatz(), id="lucj"),
]


@pytest.mark.parametrize("ansatz", _SEEDED_ANSATZES)
def test_an_unconverged_seed_calculation_warns_but_still_seeds(
    h4_chain_mean_field, mocker, ansatz
):
    mocker.patch.object(_preparation, "_CC_MAX_CYCLE", 1)
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)
    n_params = ansatz.n_params_per_layer(8, ElectronCounts(4, 2, 2))
    message = (
        "CCSD did not converge for fragment (0, 1, 2, 3) after 1 cycles; using "
        "its best available amplitudes."
    )

    with pytest.warns(UserWarning, match=exact_match(message)):
        seeds = _vqe_preparation._compute_ccsd_seeds(
            h_eff, g_frag, H4_WHOLE_SPACE, 1, ansatz
        )

    assert all(seed.shape == (n_params,) for seed in seeds)


@pytest.mark.parametrize("ansatz", _SEEDED_ANSATZES)
@pytest.mark.parametrize(
    "solver, spec",
    [("CCSD", _ONE_PAIR_SPEC), ("UCCSD", FragmentSpec((0, 1), n_alpha=1, n_beta=0))],
    ids=["restricted", "open-shell"],
)
def test_a_failed_seed_calculation_gives_no_seed(mocker, ansatz, solver, spec):
    mocker.patch.object(_vqe_preparation.cc, solver, side_effect=RuntimeError("boom"))

    with pytest.raises(
        _vqe_preparation._SeedUnavailable,
        match=exact_match("the coupled-cluster solve raised: boom."),
    ):
        _vqe_preparation._compute_ccsd_seeds(
            np.eye(2), np.zeros((2,) * 4), spec, 1, ansatz
        )


def _trailing_rotation_warning():
    """Exact pattern of the warning for an unrealizable trailing rotation."""
    return exact_match(
        "LUCJAnsatz could not realise a trailing rotation; seeding the rest and "
        "leaving it at the identity."
    )


def test_a_seed_the_ansatz_cannot_map_gives_no_seed(mocker):
    mocker.patch.object(
        _vqe_preparation,
        "_coupled_cluster",
        return_value=mocker.Mock(t1=np.full((1, 1), 0.0), t2=np.full((1,) * 4, 0.3)),
    )
    message = (
        "a spin sector's orbital rotation cannot be realised by the rotation network."
    )

    with pytest.raises(_vqe_preparation._SeedUnavailable, match=exact_match(message)):
        _vqe_preparation._compute_ccsd_seeds(
            np.eye(2),
            np.zeros((2,) * 4),
            _ONE_PAIR_SPEC,
            1,
            LUCJAnsatz(rotation_depth=0),
        )


_ONE_PAIR_REFERENCE = ElectronCounts(2, 1, 1)

_DECOMPOSITION = "divi.qprog.algorithms._ansatze.decompose_orbital_rotation"

_NEIGHBOURS = [(0, 1), (1, 2), (2, 3)]
_ON_SITE = [(p, p) for p in range(4)]
_ALL_SAME_SPIN = list(itertools.combinations(range(4), 2))
_ALL_OPPOSITE_SPIN = list(itertools.product(range(4), repeat=2))


def _h4_amplitudes(mean_field, open_shell):
    """Unrestricted-layout CCSD amplitudes of H4 and their ``(n_alpha, n_beta)``:
    the closed shell, or the ROHF triplet."""
    if not open_shell:
        return (
            *_vqe_preparation._unrestricted_amplitudes(cc.CCSD(mean_field).run()),
            (2, 2),
        )
    molecule = mean_field.mol.copy()
    molecule.spin = 2
    molecule.build()
    coupled_cluster = cc.UCCSD(scf.ROHF(molecule).run(verbose=0)).run(verbose=0)
    return coupled_cluster.t1, coupled_cluster.t2, (3, 1)


def _reference_state(simulator, nelec):
    """The Hartree-Fock determinant on H4's interleaved wires."""
    circuit = QuantumCircuit(8)
    circuit.x([2 * p for p in range(nelec[0])] + [2 * p + 1 for p in range(nelec[1])])
    return simulator.statevector(circuit)


def _ffsim_lucj_state(simulator, ansatz, pairs, t1, t2, nelec, n_layers):
    """State of ffsim's own CCSD-seeded LUCJ on ffsim-form ``(same, opposite)``
    pairs, with ``ansatz``'s seeding options."""
    same, opposite = pairs
    options = {
        "n_reps": n_layers,
        "optimize": ansatz.refit,
        "regularization": ansatz.regularization,
    }
    if ansatz.shared_spin_params:
        operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
            t2[1], t1=t1[0], interaction_pairs=(same, opposite), **options
        )
        gate = ffsim.qiskit.UCJOpSpinBalancedJW(operator)
    else:
        split = ansatz.alpha_beta_layers
        if split is not None:
            options["n_reps"] = (split, n_layers - split)
        operator = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
            t2, t1=t1, interaction_pairs=(same, opposite, same), **options
        )
        gate = ffsim.qiskit.UCJOpSpinUnbalancedJW(operator)
    circuit = QuantumCircuit(8)
    wires = [
        *(circuit.qubits[2 * p] for p in range(4)),
        *(circuit.qubits[2 * p + 1] for p in range(4)),
    ]
    circuit.append(ffsim.qiskit.PrepareHartreeFockJW(4, nelec), wires)
    circuit.append(gate, wires)
    return simulator.statevector(lower_to_basis_gates(circuit, ("x", "u", "cx")))


@pytest.mark.parametrize(
    "open_shell, options, pairs, n_layers",
    [
        pytest.param(False, {}, (_NEIGHBOURS, _ON_SITE), 1, id="default-pairs"),
        pytest.param(
            True,
            {
                "same_spin_pairs": _ALL_SAME_SPIN,
                "opposite_spin_pairs": _ALL_OPPOSITE_SPIN,
            },
            (_ALL_SAME_SPIN, _ALL_OPPOSITE_SPIN),
            2,
            id="open-shell-all-pairs",
        ),
        pytest.param(
            True,
            {"opposite_spin_pairs": _ALL_OPPOSITE_SPIN, "alpha_beta_layers": 1},
            (_NEIGHBOURS, _ALL_OPPOSITE_SPIN),
            2,
            id="open-shell-split",
        ),
        pytest.param(
            True,
            {"alpha_beta_layers": 0},
            (_NEIGHBOURS, _ON_SITE),
            1,
            id="open-shell-same-spin-only",
        ),
        pytest.param(True, {"refit": False}, (_NEIGHBOURS, _ON_SITE), 2, id="no-refit"),
        pytest.param(
            True,
            {"regularization": 0.1},
            (_NEIGHBOURS, _ON_SITE),
            1,
            id="regularised-refit",
        ),
        pytest.param(
            False,
            {"same_spin_pairs": [(2, 0), (0, 2)]},
            ([(0, 2)], _ON_SITE),
            1,
            id="reversed-repeated-same-spin-pair",
        ),
        pytest.param(
            False,
            {
                "shared_spin_params": True,
                "same_spin_pairs": _ALL_SAME_SPIN,
                "opposite_spin_pairs": _ALL_OPPOSITE_SPIN,
            },
            (
                _ALL_SAME_SPIN,
                list(itertools.combinations_with_replacement(range(4), 2)),
            ),
            2,
            id="shared-all-pairs",
        ),
    ],
)
def test_lucj_seed_prepares_ffsims_lucj_state(
    default_test_simulator, h4_chain_mean_field, open_shell, options, pairs, n_layers
):
    t1, t2, nelec = _h4_amplitudes(h4_chain_mean_field, open_shell)
    ansatz = LUCJAnsatz(trailing_rotation=True, **options)
    reference = ElectronCounts(sum(nelec), *nelec)

    seed = ansatz.params_from_amplitudes(t1, t2, 8, reference, n_layers)

    seeded = default_test_simulator.statevector(
        ansatz.build(seed, 8, n_layers, reference)
    )
    expected = _ffsim_lucj_state(
        default_test_simulator, ansatz, pairs, t1, t2, nelec, n_layers
    )
    assert abs(np.vdot(_reference_state(default_test_simulator, nelec), expected)) < (
        1 - 1e-5
    )
    assert abs(np.vdot(expected, seeded)) == pytest.approx(1.0, abs=1e-8)


def test_shared_spin_params_on_a_polarised_fragment_gives_no_seed():
    message = "shared_spin_params needs amplitudes that are the same for both spins."

    with pytest.raises(_vqe_preparation._SeedUnavailable, match=exact_match(message)):
        _vqe_preparation._compute_ccsd_seeds(
            np.diag([-1.0, 0.5]),
            np.full((2,) * 4, 0.1),
            FragmentSpec((0, 1), n_alpha=1, n_beta=0),
            1,
            LUCJAnsatz(shared_spin_params=True),
        )


def _trailing_rotation_seed(mocker, failing_calls):
    """A one-pair seed whose decompositions give up on ``failing_calls``
    (counting from 1: alpha and beta opening, then alpha and beta trailing),
    and the length of one trailing rotation."""
    decompose = decompose_orbital_rotation
    calls = itertools.count(1)
    mocker.patch(
        _DECOMPOSITION,
        side_effect=lambda target, *, depth=None: (
            None if next(calls) in failing_calls else decompose(target, depth=depth)
        ),
    )
    ansatz = LUCJAnsatz(trailing_rotation=True)
    with pytest.warns(UserWarning, match=_trailing_rotation_warning()):
        seed = ansatz.params_from_amplitudes(
            *one_pair_amplitudes(0.3, single=0.05), 4, _ONE_PAIR_REFERENCE
        )
    assert seed.shape == (ansatz.n_params_per_layer(4, _ONE_PAIR_REFERENCE),)
    return seed, n_rotation_params(2, orbital_phases=True)


def test_lucj_seed_keeps_the_rest_when_the_trailing_rotations_cannot_be_decomposed(
    mocker,
):
    seed, n_trailing = _trailing_rotation_seed(mocker, {3, 4})

    assert not seed[-2 * n_trailing :].any()
    assert seed[: -2 * n_trailing].any()


def test_lucj_seed_keeps_the_beta_trailing_rotation_when_only_alpha_fails(mocker):
    seed, n_trailing = _trailing_rotation_seed(mocker, {3})

    assert not seed[-2 * n_trailing : -n_trailing].any()
    assert seed[-n_trailing:].any()


def _h4_fragment_vqe(
    backend, h_alpha, h_beta, g_frag, optimizer=None, params=None, ansatz=None
):
    """``build_fragment_vqe`` for H4's whole space, a UCCSD fragment by default."""
    spec = H4_WHOLE_SPACE
    return _vqe_preparation.build_fragment_vqe(
        fragment_problem(h_alpha, h_beta, g_frag, spec),
        FragmentState(
            spec=spec, rdm1=np.zeros((4, 4)), rdm2=np.zeros((4,) * 4), params=params
        ),
        ansatz=UCCSDAnsatz() if ansatz is None else ansatz,
        optimizer=cobyla() if optimizer is None else optimizer,
        max_iterations=1,
        backend=backend,
        seed=0,
        options={},
    )


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
def test_seed_averages_an_asymmetric_embedding_and_warns(
    h4_chain_mean_field, dummy_expval_backend, mocker
):
    seed_params = mocker.spy(_vqe_preparation, "_compute_ccsd_seeds")
    h_alpha, g_frag = _h4_as_one_fragment(h4_chain_mean_field)
    h_beta = h_alpha + np.diag([0.0, 2e-3, 0.0, 0.0])
    message = (
        "CCSD seeding for fragment (0, 1, 2, 3) averages embedding-potential spin "
        "channels that differ by 2.000e-03 Hartree. The seed may sit in a "
        "different basin than the symmetry-broken solution; the optimised "
        "Hamiltonian keeps both channels."
    )

    with pytest.warns(UserWarning, match=exact_match(message)):
        _h4_fragment_vqe(dummy_expval_backend, h_alpha, h_beta, g_frag)

    np.testing.assert_allclose(seed_params.call_args.args[0], 0.5 * (h_alpha + h_beta))


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
@pytest.mark.filterwarnings("error:CCSD seeding for fragment .* averages")
def test_seed_from_a_spin_symmetric_embedding_does_not_warn(
    h4_chain_mean_field, dummy_expval_backend
):
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)

    program = _h4_fragment_vqe(dummy_expval_backend, h_eff, h_eff, g_frag)

    assert program._seed_params is not None


@pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")
@pytest.mark.parametrize(
    "patch, ansatz, reason",
    [
        (
            ("_compute_seed_energy_gain", {"return_value": -2e-3}),
            None,
            "the seed gains -2.000e-03 Hartree over the reference determinant, "
            "below the 0.0001 required.",
        ),
        (
            ("cc.CCSD", {"side_effect": RuntimeError("boom")}),
            None,
            "the coupled-cluster solve raised: boom.",
        ),
        (None, QCCAnsatz(), "no CCSD correspondence is defined for QCCAnsatz."),
    ],
    ids=["seed-above-reference", "failed-ccsd", "no-correspondence"],
)
def test_a_fragment_without_a_seed_warns_once_and_starts_by_default(
    h4_chain_mean_field, dummy_expval_backend, mocker, patch, ansatz, reason
):
    if patch is not None:
        target, kwargs = patch
        mocker.patch(f"{_vqe_preparation.__name__}.{target}", **kwargs)
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)
    message = f"CCSD seeding skipped for fragment (0, 1, 2, 3): {reason} {_FALLBACK}"

    with pytest.warns(UserWarning) as record:
        program = _h4_fragment_vqe(
            dummy_expval_backend, h_eff, h_eff, g_frag, ansatz=ansatz
        )

    assert program._seed_params is None
    assert [str(w.message) for w in record if "CCSD seeding" in str(w.message)] == [
        message
    ]


def test_each_fragment_vqe_gets_its_own_optimizer_state(
    h4_chain_mean_field, dummy_expval_backend
):
    h_eff, g_frag = _h4_as_one_fragment(h4_chain_mean_field)
    n_params = UCCSDAnsatz().n_params_per_layer(8, ElectronCounts(4))
    template = GridSearchOptimizer(param_grid=np.zeros((1, n_params)))

    program = _h4_fragment_vqe(
        dummy_expval_backend,
        h_eff,
        h_eff,
        g_frag,
        optimizer=template,
        params=np.zeros(n_params),
    )

    assert program.optimizer._param_grid is not template._param_grid
    np.testing.assert_array_equal(program.optimizer._param_grid, template._param_grid)
