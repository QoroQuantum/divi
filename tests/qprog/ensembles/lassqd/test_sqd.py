# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for SQD post-processing, checked against exact classical oracles."""

import functools
import itertools
from operator import attrgetter

import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
from pyscf import ao2mo, fci, scf
from pyscf.fci import cistring, direct_spin1, selected_ci

import divi.qprog.ensembles.lassqd._sqd as sqd_module
from divi.qprog.ensembles.lassqd._sqd import (
    SQDConfig,
    SQDResult,
    SQDSolver,
    SQDState,
    _bit_matrix,
    _correct_spin_part,
    _heaviest_strings,
    _modified_relu,
    _occupations_from_bit_matrix,
    _spatial_rdms_exact,
    apply_bit_flip_correction,
    ci_string_to_int,
    compute_carryover_weights,
    compute_spatial_rdm1,
    compute_spatial_rdms,
    deinterleave_spin_bitstring,
    enumerate_electron_changes,
    enumerate_spin_partners,
    enumerate_string_hops,
    filter_symmetry,
    interleave_spin_bitstring,
    map_carried_strings,
    project_onto_determinants,
    spatial_to_spin_integrals,
    spatial_to_spin_occupations,
    subspace_determinants,
    subtract_from_diagonal,
    to_sci_vector,
)
from tests._helpers import build_degenerate_orbital_integrals, exact_match
from tests.qprog.ensembles.lassqd._helpers import (  # noqa: F401
    UNBOUNDED_ADVICE,
    assert_roots_match,
    assert_states_agree,
    dense_fci_energy,
    enumerate_sector_strings,
    fci_roots_by_multiplicity,
    h2_molecule,
    h4_chain,
    mo_integrals,
    uniform_full_space_probs,
)


@functools.cache
def _mean_field(system):
    """RHF solved once per system; callers get fresh integral arrays each time."""
    molecule = {
        "h2": h2_molecule,
        "h2_631g": lambda: h2_molecule(basis="6-31g"),
        "h4": h4_chain,
    }[system]()
    return scf.RHF(molecule).run(verbose=0)


def _h2_integrals():
    return mo_integrals(_mean_field("h2"))


def _h2_631g_integrals():
    return mo_integrals(_mean_field("h2_631g"))


def _h4_integrals():
    return mo_integrals(_mean_field("h4"))


def _solver(n_orb, n_alpha, n_beta, *, rng=None, recovery=True, **config):
    """An ``SQDSolver`` on ``SQDConfig``'s defaults, seeded, and conventional SQD
    unless ``carryover_cutoff`` or ``extension`` is overridden."""
    return SQDSolver(
        n_orb,
        n_alpha,
        n_beta,
        SQDConfig(**({"carryover_cutoff": None, "extension": None} | config)),
        rng=np.random.default_rng(0) if rng is None else rng,
        recovery=recovery,
    )


@pytest.mark.parametrize(
    "max_dim, sectors", [(None, (None, None)), (4, (4, 4)), ((2, 3), (2, 3))]
)
def test_the_solver_takes_its_settings_from_the_config(max_dim, sectors):
    solver = _solver(
        3,
        1,
        1,
        n_batches=3,
        batch_size=5,
        n_recovery_iterations=4,
        lambda_penalty=0.7,
        carryover_cutoff=1e-3,
        max_carryover=7,
        max_dim=max_dim,
        include_reference=False,
        symmetrize_spin=True,
        recovery_energy_tol=1e-4,
        recovery_occupancies_tol=1e-3,
    )

    assert (
        solver.n_batches,
        solver.batch_size,
        solver.n_iterations,
        solver.lambda_penalty,
        solver.carryover_cutoff,
        solver.max_carryover,
        (solver.max_dim_alpha, solver.max_dim_beta),
        solver.include_reference,
        solver.symmetrize_spin,
        solver.energy_tol,
        solver.occupancies_tol,
    ) == (3, 5, 4, 0.7, 1e-3, 7, sectors, False, True, 1e-4, 1e-3)


def test_spin_symmetrisation_needs_equal_spin_counts():
    assert not _solver(3, 2, 1, symmetrize_spin=True).symmetrize_spin


def _sector_occupations(strings, n_orb):
    return _occupations_from_bit_matrix(_bit_matrix(strings, n_orb))


@pytest.mark.parametrize(
    "convert, name",
    [
        (deinterleave_spin_bitstring, "bitstring"),
        (interleave_spin_bitstring, "sqd_bitstring"),
    ],
)
def test_spin_bitstring_conversions_reject_the_wrong_width(convert, name):
    with pytest.raises(
        ValueError, match=exact_match(f"{name} width 3 does not match 2 * n_orb (4).")
    ):
        convert("101", 2)


def test_spatial_to_spin_occupations_uses_blocked_indexing():
    """Alpha keeps its spatial index; beta is offset by n_orb."""
    assert spatial_to_spin_occupations((0,), (1,), n_orb=2) == (0, 3)
    assert spatial_to_spin_occupations((0, 1), (0,), n_orb=2) == (0, 1, 2)
    # Distinguishes blocked ((1,) -> (1,)) from interleaved ((1,) -> (2,)).
    assert spatial_to_spin_occupations((1,), (), n_orb=2) == (1,)


@pytest.mark.parametrize("n_orb", [2, 70])
def test_sector_occupations_matches_per_string_decode(n_orb):
    """A sector's occupations equal decoding each string on its own.

    Determinants are the product of two sectors, so the per-string decode runs
    once per sector string here instead of once per determinant.
    """
    rng = np.random.default_rng(4)
    strings = ["".join(rng.choice(["0", "1"], n_orb)) for _ in range(6)]
    strings.append("0" * n_orb)
    strings.append("1" * n_orb)

    expected = [
        tuple(p for p, bit in enumerate(half) if bit == "1") for half in strings
    ]
    assert _sector_occupations(strings, n_orb) == expected


@pytest.mark.parametrize(
    ("consumer", "args", "offending_width"),
    [
        pytest.param(
            _sector_occupations,
            (["1010", "10", "101010"], 4),
            2,
            id="occupations",
        ),
        pytest.param(
            filter_symmetry,
            (["1010", "10100", "101"], 2, 1, 1),
            5,
            id="symmetry",
        ),
    ],
)
def test_ragged_strings_are_rejected_not_regrouped(consumer, args, offending_width):
    """Mixed widths summing to the expected total must raise.

    Reshaping alone would produce rows straddling two strings, silently
    filtering or occupying the wrong orbitals.
    """
    message = f"expected 4-character strings, got one of width {offending_width}"
    with pytest.raises(ValueError, match=exact_match(message)):
        consumer(*args)


def test_non_binary_sector_string_is_rejected():
    """Packed sector decoding must not treat arbitrary character bytes as bits."""
    with pytest.raises(
        ValueError, match=exact_match("strings contains a non-binary bitstring")
    ):
        _sector_occupations(["1200"], n_orb=4)


@pytest.mark.parametrize(
    "integrals_fn, n_alpha, n_beta",
    [
        pytest.param(_h2_integrals, 1, 1, id="h2-sto3g"),
        # Beyond two spatial orbitals a double-excitation sign error is no
        # longer an exact gauge transformation and must change the energy.
        pytest.param(_h2_631g_integrals, 1, 1, id="h2-631g"),
        pytest.param(_h4_integrals, 2, 2, id="h4"),
    ],
)
def test_full_subspace_diagonalization_reproduces_fci(integrals_fn, n_alpha, n_beta):
    """The strongest single check: the projected Hamiltonian over the COMPLETE
    determinant space is symmetric and gives exactly the FCI energy."""
    one_body, two_body, n_orb, constant = integrals_fn()
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)
    space = [
        (a, b)
        for a in itertools.combinations(range(n_orb), n_alpha)
        for b in itertools.combinations(range(n_orb), n_beta)
    ]
    dets_spin = [spatial_to_spin_occupations(a, b, n_orb) for a, b in space]
    hamiltonian = project_onto_determinants(space, dets_spin, h_spin, g_spin, n_orb)[
        0
    ].toarray()

    np.testing.assert_allclose(hamiltonian, hamiltonian.T, atol=1e-12)
    lowest = float(np.min(np.linalg.eigvalsh(hamiltonian))) + constant
    expected = dense_fci_energy(one_body, two_body, n_alpha, n_beta, constant)
    assert lowest == pytest.approx(expected, abs=1e-9)


def _scalar_spin_orbital_integrals(one_body, two_body, n_orb, one_body_beta=None):
    """The elementwise rule ``spatial_to_spin_integrals`` replaced with blocks."""
    if one_body_beta is None:
        one_body_beta = one_body
    n_spin = 2 * n_orb
    h_spin = np.zeros((n_spin, n_spin))
    h_spin[:n_orb, :n_orb] = one_body
    h_spin[n_orb:, n_orb:] = one_body_beta
    g_spin = np.zeros((n_spin,) * 4)
    for p, q, r, s in itertools.product(range(n_spin), repeat=4):
        p_sp, p_spin = p % n_orb, p // n_orb
        q_sp, q_spin = q % n_orb, q // n_orb
        r_sp, r_spin = r % n_orb, r // n_orb
        s_sp, s_spin = s % n_orb, s // n_orb
        coulomb = (
            two_body[p_sp, r_sp, q_sp, s_sp]
            if (p_spin == r_spin and q_spin == s_spin)
            else 0.0
        )
        exchange = (
            two_body[p_sp, s_sp, q_sp, r_sp]
            if (p_spin == s_spin and q_spin == r_spin)
            else 0.0
        )
        g_spin[p, q, r, s] = coulomb - exchange
    return h_spin, g_spin


@pytest.mark.parametrize("n_orb", [1, 2, 3])
@pytest.mark.parametrize("polarized", [True, False])
def test_spin_orbital_integrals_match_the_elementwise_definition(n_orb, polarized):
    """The block form must reproduce the elementwise spin selection exactly.

    Six block assignments stand in for the four-index loop, so a block written to
    the wrong spin sector -- or a transpose that permutes the wrong pair -- still
    produces a plausibly-shaped tensor. Integrals without the ``(pq|rs)``
    permutation symmetries are what separate the two: a physical ``two_body``
    makes several of the blocks coincide.
    """
    rng = np.random.default_rng(31)
    one_body = rng.normal(size=(n_orb, n_orb))
    one_body = 0.5 * (one_body + one_body.T)
    one_body_beta = rng.normal(size=(n_orb, n_orb)) if polarized else None
    two_body = rng.normal(size=(n_orb,) * 4)

    expected_h, expected_g = _scalar_spin_orbital_integrals(
        one_body, two_body, n_orb, one_body_beta
    )
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb, one_body_beta)

    np.testing.assert_array_equal(h_spin, expected_h)
    np.testing.assert_array_equal(g_spin, expected_g)


def _pyscf_matrix(contract, n_orb, nelec):
    """The dense matrix of PySCF's ``contract`` over every determinant of the
    ``nelec`` sector, in PySCF's address order."""
    strings = tuple(cistring.make_strings(range(n_orb), count) for count in nelec)
    shape = tuple(len(half) for half in strings)
    return np.column_stack(
        [
            contract(selected_ci._as_SCIvector(column.reshape(shape), strings)).ravel()
            for column in np.eye(shape[0] * shape[1])
        ]
    )


def _pyscf_projected_matrices(space, n_orb, nelec, seed):
    """``(H, S^2)`` over ``space`` from PySCF's FCI and selected-CI contractions,
    on the integrals ``_full_space_problem`` draws for ``seed``."""
    one_body, two_body = _random_integrals(n_orb, seed)
    absorbed = direct_spin1.absorb_h1e(
        one_body, ao2mo.restore(1, two_body, n_orb), n_orb, nelec, 0.5
    )
    hamiltonian = _pyscf_matrix(
        lambda civec: direct_spin1.contract_2e(absorbed, civec, n_orb, nelec),
        n_orb,
        nelec,
    )
    spin_square = _pyscf_matrix(
        lambda civec: selected_ci.contract_ss(civec, n_orb, nelec), n_orb, nelec
    )
    strings = [
        list(map(int, cistring.make_strings(range(n_orb), count))) for count in nelec
    ]
    addresses = [
        strings[0].index(sum(1 << p for p in alpha)) * len(strings[1])
        + strings[1].index(sum(1 << p for p in beta))
        for alpha, beta in space
    ]
    rows = np.ix_(addresses, addresses)
    return hamiltonian[rows], spin_square[rows]


def _random_integrals(n_orb, seed):
    """Random ``(one_body, two_body)`` with the 8-fold symmetry of physical
    integrals."""
    rng = np.random.default_rng(seed)
    one_body = rng.normal(size=(n_orb, n_orb))
    one_body = 0.5 * (one_body + one_body.T)
    two_body = rng.normal(size=(n_orb,) * 4)
    two_body = 0.25 * (
        two_body
        + two_body.transpose(1, 0, 2, 3)
        + two_body.transpose(0, 1, 3, 2)
        + two_body.transpose(1, 0, 3, 2)
    )
    return one_body, 0.5 * (two_body + two_body.transpose(2, 3, 0, 1))


def _random_spin_integrals(n_orb, polarised):
    """Spin-orbital integrals from ``_random_integrals``, with a distinct beta
    one-body potential when ``polarised``."""
    one_body, two_body = _random_integrals(n_orb, seed=5)
    beta_body = one_body + np.diag(np.linspace(0.1, 0.5, n_orb)) if polarised else None
    return spatial_to_spin_integrals(one_body, two_body, n_orb, beta_body)


def _full_space_problem(n_orb, n_alpha, n_beta, seed):
    """``(space, dets_spin, h_spin, g_spin)`` for random symmetric integrals over
    every determinant of the sector."""
    one_body, two_body = _random_integrals(n_orb, seed)
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)

    space = [
        (alpha, beta)
        for alpha in itertools.combinations(range(n_orb), n_alpha)
        for beta in itertools.combinations(range(n_orb), n_beta)
    ]
    dets_spin = [spatial_to_spin_occupations(a, b, n_orb) for a, b in space]
    return space, dets_spin, h_spin, g_spin


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta",
    [
        (2, 1, 1),
        (3, 2, 1),
        (4, 2, 2),
        (4, 3, 1),
        (5, 4, 2),
        (5, 2, 2),
        (6, 3, 3),
        # Fully polarized: no beta electrons, so S^2 sits at its maximum and the
        # spin-exchange branch has nothing to find.
        (4, 3, 0),
        (4, 0, 3),
        # One determinant, where only the diagonal branch runs.
        (1, 1, 1),
    ],
)
def test_projected_matrices_match_pyscf(n_orb, n_alpha, n_beta):
    """The vectorized build must agree element-wise with PySCF's FCI
    ``contract_2e`` and selected-CI ``contract_ss``.

    It gathers each excitation rank at once, which means it derives the
    fermionic signs from cumulative occupations. A sign convention off by one
    still yields a symmetric matrix with plausible eigenvalues, so compare
    against PySCF directly over a complete determinant space -- every rank, both
    spin sectors, and both matrices.
    """
    space, dets_spin, h_spin, g_spin = _full_space_problem(
        n_orb, n_alpha, n_beta, seed=2024
    )

    expected_h, expected_s2 = _pyscf_projected_matrices(
        space, n_orb, (n_alpha, n_beta), seed=2024
    )
    h_proj, s2_proj = project_onto_determinants(space, dets_spin, h_spin, g_spin, n_orb)

    np.testing.assert_allclose(h_proj.toarray(), expected_h, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(s2_proj.toarray(), expected_s2, rtol=1e-10, atol=1e-11)


def test_projected_matrices_store_only_connected_pairs():
    """The projected matrices are sparse, holding only the pairs Slater-Condon
    and ``S^2`` connect."""
    n_orb = 6
    space, dets_spin, h_spin, g_spin = _full_space_problem(n_orb, 3, 3, seed=3)

    h_proj, s2_proj = project_onto_determinants(space, dets_spin, h_spin, g_spin, n_orb)

    assert scipy.sparse.issparse(h_proj) and scipy.sparse.issparse(s2_proj)
    assert h_proj.nnz < 0.5 * len(space) ** 2
    assert s2_proj.nnz < 0.1 * len(space) ** 2


@pytest.mark.parametrize("block_rows", [1, 3, 7])
def test_projected_matrices_are_independent_of_the_row_block(monkeypatch, block_rows):
    """Rows are processed in blocks to bound peak memory, which must not change
    the result: a block boundary falling inside a rank class would drop the pairs
    that straddle it. Forced small so the boundary is crossed repeatedly."""
    n_orb = 4
    space, dets_spin, h_spin, g_spin = _full_space_problem(n_orb, 2, 2, seed=7)
    expected_h, expected_s2 = _pyscf_projected_matrices(space, n_orb, (2, 2), seed=7)

    monkeypatch.setattr(sqd_module, "_PAIR_BLOCK_ROWS", block_rows)
    h_proj, s2_proj = project_onto_determinants(space, dets_spin, h_spin, g_spin, n_orb)

    np.testing.assert_allclose(h_proj.toarray(), expected_h, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(s2_proj.toarray(), expected_s2, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_projected_matrices_match_pyscf_on_a_shuffled_partial_space(monkeypatch, seed):
    """Determinants need not form an alpha x beta product, nor come in order."""
    n_orb, nelec = 5, (3, 2)
    space, _, h_spin, g_spin = _full_space_problem(n_orb, *nelec, seed=seed)
    rng = np.random.default_rng(seed)
    space = [space[i] for i in rng.permutation(len(space))[: len(space) // 2]]
    dets_spin = [spatial_to_spin_occupations(a, b, n_orb) for a, b in space]
    expected_h, expected_s2 = _pyscf_projected_matrices(space, n_orb, nelec, seed)

    monkeypatch.setattr(sqd_module, "_PAIR_BLOCK_ROWS", 7)
    h_proj, s2_proj = project_onto_determinants(space, dets_spin, h_spin, g_spin, n_orb)

    np.testing.assert_allclose(h_proj.toarray(), expected_h, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(s2_proj.toarray(), expected_s2, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta, polarised",
    [
        (6, 3, 3, False),
        (6, 4, 2, True),
        # An empty sector, and a full one, leave one string per sector.
        (5, 0, 2, False),
        (5, 2, 5, True),
    ],
)
def test_matrix_free_operators_match_the_sparse_matrices(
    monkeypatch, n_orb, n_alpha, n_beta, polarised
):
    """On a partial product subspace the matrix-free ``H`` and ``S^2`` agree
    element-wise with :func:`project_onto_determinants`, as do the diagonals
    the root solver preconditions and bounds with."""
    h_spin, g_spin = _random_spin_integrals(n_orb, polarised)
    strings_alpha = enumerate_sector_strings(n_orb, n_alpha, seed=1)
    strings_beta = enumerate_sector_strings(n_orb, n_beta, seed=2)
    h_sparse, s2_sparse = project_onto_determinants(
        *subspace_determinants(strings_alpha, strings_beta, n_orb),
        h_spin,
        g_spin,
        n_orb,
    )

    monkeypatch.setattr(sqd_module, "_MATRIX_FREE_MIN", 1)
    h_free, s2_free = sqd_module.project_onto_subspace(
        strings_alpha, strings_beta, h_spin, g_spin, n_orb
    )

    identity = np.eye(h_sparse.shape[0])
    np.testing.assert_allclose(h_free @ identity, h_sparse.toarray(), atol=1e-11)
    np.testing.assert_allclose(s2_free @ identity, s2_sparse.toarray(), atol=1e-12)
    np.testing.assert_allclose(h_free.diagonal(), h_sparse.diagonal(), atol=1e-11)
    np.testing.assert_allclose(
        sqd_module._sum_row_squares(subtract_from_diagonal(s2_free, 0.75)),
        sqd_module._sum_row_squares(subtract_from_diagonal(s2_sparse, 0.75)),
        atol=1e-12,
    )


def test_string_links_cover_wide_fragments():
    """Strings past 64 orbitals are looked up by their packed bits, so every
    ``E_pq`` move between them is found with its fermionic sign."""
    n_orb = 70
    # Two electrons over orbitals either side of bit 64, beside a fixed one.
    strings = sorted(
        (
            "".join("1" if p in {30, *pair} else "0" for p in range(n_orb))
            for pair in itertools.combinations((0, 64, 66, 69), 2)
        ),
        key=ci_string_to_int,
    )
    index = {ci_string_to_int(string): i for i, string in enumerate(strings)}
    expected = set()
    for source, string in enumerate(strings):
        bits = ci_string_to_int(string)
        for q in (q for q in range(n_orb) if bits >> q & 1):
            for p in (p for p in range(n_orb) if not bits >> p & 1):
                moved = bits ^ (1 << q) ^ (1 << p)
                if moved in index:
                    sign = float(cistring.cre_des_sign(p, q, bits))
                    expected.add((index[moved], source, p * n_orb + q, sign))

    links = sqd_module._enumerate_string_links(_bit_matrix(strings, n_orb))

    assert set(zip(*(column.tolist() for column in links))) == expected


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta, states, polarised",
    [
        (4, 2, 2, None, False),
        (4, 2, 2, {1: 2, 3: 1}, False),
        (6, 3, 2, None, True),
        (6, 3, 2, {2: 2, 4: 1}, False),
        (6, 4, 2, None, True),
    ],
)
def test_the_matrix_free_path_reproduces_the_sparse_solve(
    monkeypatch, n_orb, n_alpha, n_beta, states, polarised
):
    """Above ``_MATRIX_FREE_MIN`` the solver applies ``H`` and ``S^2`` without
    determinant-pair matrices, and lands on the same states and occupancy."""
    h_spin, g_spin = _random_spin_integrals(n_orb, polarised)
    sectors = (
        enumerate_sector_strings(n_orb, n_alpha),
        enumerate_sector_strings(n_orb, n_beta),
    )
    solver = _solver(n_orb, n_alpha, n_beta, states=states)
    sparse, sparse_occupancy = solver._diagonalize(sectors, h_spin, g_spin, 0.0)

    monkeypatch.setattr(sqd_module, "_MATRIX_FREE_MIN", 1)
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    matrix_free, occupancy = solver._diagonalize(sectors, h_spin, g_spin, 0.0)

    assert_states_agree(
        matrix_free.states, sparse.states, attrgetter("penalised_energy")
    )
    np.testing.assert_allclose(
        [
            abs(np.vdot(free.amplitudes, stored.amplitudes))
            for free, stored in zip(matrix_free.states, sparse.states)
        ],
        1.0,
        atol=1e-7,
    )
    np.testing.assert_allclose(occupancy, sparse_occupancy, atol=1e-7)


@pytest.mark.parametrize("threshold, matrix_free", [(36, True), (37, False)])
def test_projection_turns_matrix_free_from_the_threshold(
    monkeypatch, threshold, matrix_free
):
    """A subspace of ``_MATRIX_FREE_MIN`` determinants or more gets operators;
    a smaller one keeps the sparse matrices the dense fallback needs."""
    h_spin, g_spin = _random_spin_integrals(4, polarised=False)
    strings = enumerate_sector_strings(4, 2)
    monkeypatch.setattr(sqd_module, "_MATRIX_FREE_MIN", threshold)

    h_proj, s2_proj = sqd_module.project_onto_subspace(
        strings, strings, h_spin, g_spin, 4
    )

    assert scipy.sparse.issparse(h_proj) != matrix_free
    assert scipy.sparse.issparse(s2_proj) != matrix_free


@pytest.mark.parametrize("matrix_free", [False, True])
def test_subtract_from_diagonal_shifts_only_the_diagonal(monkeypatch, matrix_free):
    """``subtract_from_diagonal`` gives ``A - c I`` in ``A``'s own form, with the
    diagonal and row sums of squares the root solver preconditions with."""
    if matrix_free:
        monkeypatch.setattr(sqd_module, "_MATRIX_FREE_MIN", 1)
    # Two alpha and two beta electrons target S = 0, so this is S^2 itself.
    _, s2_proj = _penalized_subspace()
    identity = np.eye(s2_proj.shape[0])

    shifted = subtract_from_diagonal(s2_proj, 0.75)

    dense = shifted @ identity
    assert scipy.sparse.issparse(shifted) != matrix_free
    np.testing.assert_allclose(dense, s2_proj @ identity - 0.75 * identity)
    np.testing.assert_allclose(shifted.diagonal(), s2_proj.diagonal() - 0.75)
    np.testing.assert_allclose(
        sqd_module._sum_row_squares(shifted), np.einsum("ij,ji->i", dense, dense)
    )


def _penalized_subspace(n_orb=4, n_alpha=2, n_beta=2, seed=17):
    """A projected Hamiltonian and its ``S^2`` deviation over a full space, from
    :func:`project_onto_subspace`, so matrix-free once ``_MATRIX_FREE_MIN`` is
    lowered below its size.

    The integrals are symmetrised so the projected Hamiltonian is symmetric.
    """
    one_body, two_body = _random_integrals(n_orb, seed)
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)
    h_proj, s2_proj = sqd_module.project_onto_subspace(
        enumerate_sector_strings(n_orb, n_alpha),
        enumerate_sector_strings(n_orb, n_beta),
        h_spin,
        g_spin,
        n_orb,
    )
    target_s = 0.5 * abs(n_alpha - n_beta)
    return h_proj, subtract_from_diagonal(s2_proj, target_s * (target_s + 1.0))


def _penalized_dense(h_proj, deviation, lambda_penalty):
    """The spin-penalised projected Hamiltonian as a dense matrix."""
    return (h_proj + lambda_penalty * (deviation @ deviation)).toarray()


@pytest.mark.parametrize("n_roots", [1, 3])
def test_lowest_roots_iterative_branch_matches_the_dense_solve(monkeypatch, n_roots):
    """The iterative solve lands on the dense solve's eigenpairs."""
    h_proj, deviation = _penalized_subspace()
    lambda_penalty = 0.2
    expected_values, expected_vectors = np.linalg.eigh(
        _penalized_dense(h_proj, deviation, lambda_penalty)
    )

    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    values, vectors = sqd_module.solve_lowest_roots(
        h_proj, deviation, lambda_penalty, n_roots
    )

    np.testing.assert_allclose(values, expected_values[:n_roots], atol=1e-10)
    # The sign of an eigenvector is arbitrary in either solver.
    np.testing.assert_allclose(
        np.abs(np.sum(vectors * expected_vectors[:, :n_roots], axis=0)),
        1.0,
        atol=1e-8,
    )


def test_lowest_roots_rejects_more_roots_than_determinants():
    h_proj, deviation = _penalized_subspace()
    dimension = h_proj.shape[0]
    message = (
        f"A {dimension}-determinant subspace is too small for {dimension + 1} "
        "roots. Raise batch_size, n_recovery_iterations or max_dim, or request "
        "fewer roots in SQDConfig.states."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        sqd_module.solve_lowest_roots(h_proj, deviation, 0.2, dimension + 1)


def test_lowest_roots_iterative_branch_lets_the_penalty_choose_the_root(
    mocker, monkeypatch
):
    """With the penalty applied as an operator, the iterative branch must still
    move the root: unpenalised the Sz=0 triplet component is lowest, penalised
    the singlet is. Neither solve may fall back to the dense form."""
    one_body, two_body, n_orb = build_degenerate_orbital_integrals(exchange=0.3)
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)
    space = [((a,), (b,)) for a in range(n_orb) for b in range(n_orb)]
    dets_spin = [spatial_to_spin_occupations(a, b, n_orb) for a, b in space]
    h_proj, deviation = project_onto_determinants(
        space, dets_spin, h_spin, g_spin, n_orb
    )

    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    davidson = mocker.spy(sqd_module, "_davidson_roots")

    (triplet,), _ = sqd_module.solve_lowest_roots(h_proj, deviation, 0.0)
    (singlet,), vectors = sqd_module.solve_lowest_roots(h_proj, deviation, 20.0)

    assert [root[0][0] for root in davidson.spy_return_list] == pytest.approx(
        [triplet, singlet], abs=1e-12
    )
    assert triplet == pytest.approx(-0.3, abs=1e-8)
    assert singlet == pytest.approx(0.3, abs=1e-8)
    vector = vectors[:, 0]
    assert float(vector @ (deviation @ vector)) == pytest.approx(0.0, abs=1e-8)


def test_lowest_roots_iterative_branch_skips_a_root_of_another_spin(
    mocker, monkeypatch
):
    """Without a penalty a triplet is the lowest root; a singlet target must
    widen the iterative solve past it, still without the dense fallback."""
    # The lowest root a triplet (<S^2> = 2), the rest alternating singlets first.
    spin_squares = np.r_[2.0, np.tile([0.0, 2.0], 29), 0.0]
    h_proj, deviation = _rotated_spectrum(np.arange(-1.0, 59.0), spin_squares)
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    davidson = mocker.spy(sqd_module, "_davidson_roots")

    (singlet,), vectors = sqd_module.solve_lowest_roots(
        h_proj, deviation, 0.0, spin=0.0
    )

    assert singlet in davidson.spy_return[0]
    assert singlet == pytest.approx(0.0, abs=1e-8)
    vector = vectors[:, 0]
    assert float(vector @ (deviation @ vector)) == pytest.approx(0.0, abs=1e-8)


def test_lowest_roots_iterative_branch_fills_in_when_no_root_has_the_spin(
    monkeypatch,
):
    """A subspace with no state of the target spin still returns the lowest
    roots, for the caller to report as off-spin."""
    h_proj, deviation = _rotated_spectrum(np.arange(60.0), np.full(60, 2.0))
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)

    values, _ = sqd_module.solve_lowest_roots(h_proj, deviation, 0.0, 2, spin=0.0)

    np.testing.assert_allclose(values, [0.0, 1.0], atol=1e-8)


#: ``lib.davidson1``'s result for a solve that ran out of cycles.
_UNCONVERGED_DAVIDSON = ([False], [0.0], [np.zeros(1)])


def test_lowest_roots_falls_back_when_the_iterative_root_is_not_the_lowest(
    mocker, monkeypatch
):
    """Davidson can converge on an interior root, which the dense solve cannot.

    The smallest diagonal entry bounds the true lowest eigenvalue from above, so
    a root above it is provably not the ground state and must be discarded
    rather than reported as the fragment's energy.
    """
    h_proj, deviation = _penalized_subspace()
    lambda_penalty = 0.2
    penalized = _penalized_dense(h_proj, deviation, lambda_penalty)
    expected = np.linalg.eigvalsh(penalized)[0]
    interior = float(np.diag(penalized).min()) + 1.0
    assert expected < interior

    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    mocker.patch.object(
        sqd_module.lib,
        "davidson1",
        return_value=([True], [interior], [np.eye(h_proj.shape[0])[0]]),
    )

    (energy,), _ = sqd_module.solve_lowest_roots(h_proj, deviation, lambda_penalty)

    assert energy == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("block", [False, True])
def test_lowest_roots_accepts_a_root_rounded_onto_the_diagonal_bound(
    mocker, monkeypatch, block
):
    """An isolated determinant is itself the lowest eigenvector, so either
    iterative solve meets the smallest diagonal entry up to rounding; a root
    rounding-level above it is the ground state, not an interior root."""
    h_proj, deviation = _penalized_subspace()
    lambda_penalty = 0.2
    diagonal = np.diag(_penalized_dense(h_proj, deviation, lambda_penalty))
    rounded = float(diagonal.min()) + 1e-13
    vector = np.eye(len(diagonal))[diagonal.argmin()]
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    mocker.patch.object(
        sqd_module,
        "_davidson_roots",
        return_value=(np.array([rounded]), vector[:, np.newaxis]),
    )
    dense = mocker.spy(sqd_module, "_densify")

    sqd_module.solve_lowest_roots(h_proj, deviation, lambda_penalty, block=block)

    dense.assert_not_called()


def test_lowest_roots_falls_back_when_the_iterative_solve_fails(mocker, monkeypatch):
    """Davidson can exhaust its budget on a subspace whose lowest roots are nearly
    degenerate, from the reference and from a random block alike; LOBPCG then
    takes over, before any dense fallback."""
    h_proj, deviation = _penalized_subspace()
    lambda_penalty = 0.2
    expected = np.linalg.eigvalsh(_penalized_dense(h_proj, deviation, lambda_penalty))[
        0
    ]

    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    failing = mocker.patch.object(
        sqd_module.lib, "davidson1", return_value=_UNCONVERGED_DAVIDSON
    )
    block = mocker.spy(sqd_module, "_block_roots")

    (energy,), vectors = sqd_module.solve_lowest_roots(
        h_proj, deviation, lambda_penalty
    )

    assert failing.call_count == 2
    assert block.spy_return is not None
    assert energy == pytest.approx(expected, abs=1e-9)
    assert vectors.shape == (h_proj.shape[0], 1)


def _weakly_coupled_reference(dimension, coupling):
    """A symmetric operator whose lowest diagonal entry, ``-149``, sits apart
    from a spread of others, each row weakly coupled to three random ones."""
    rng = np.random.default_rng(0)
    diagonal = np.sort(rng.uniform(-147.0, -100.0, dimension))
    diagonal[0] = -149.0
    rows, cols = rng.integers(0, dimension, (2, 3 * dimension))
    off_diagonal = scipy.sparse.coo_array(
        (coupling * rng.standard_normal(3 * dimension), (rows, cols)),
        shape=(dimension, dimension),
    ).tocsr()
    return scipy.sparse.csr_array(
        (off_diagonal + off_diagonal.T) / 2 + scipy.sparse.diags_array(diagonal)
    )


def test_davidson_start_noise_stays_below_a_wide_reference(mocker):
    """A reference determinant weakly coupled to a spread of others, as noisy
    hardware samples give, must converge iteratively to the lowest root however
    many determinants share the start vector's noise."""
    dimension = 250_000
    h_proj = _weakly_coupled_reference(dimension, coupling=0.1)
    expected = scipy.sparse.linalg.eigsh(h_proj, k=1, which="SA", tol=1e-12)[0][0]
    davidson = mocker.spy(sqd_module, "_davidson_roots")

    (energy,), _ = sqd_module.solve_lowest_roots(
        h_proj, scipy.sparse.csr_array((dimension, dimension)), 0.0
    )

    assert davidson.spy_return is not None
    assert energy == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_lowest_roots_refuses_a_dense_fallback_past_the_memory_cap(
    mocker, monkeypatch, matrix_free
):
    """A failed iterative solve on a large subspace would silently allocate
    gigabytes in the dense fallback; it must stop and name the cap instead,
    whichever form the subspace takes."""
    if matrix_free:
        monkeypatch.setattr(sqd_module, "_MATRIX_FREE_MIN", 1)
    h_proj, deviation = _penalized_subspace()
    dimension = h_proj.shape[0]
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    monkeypatch.setattr(sqd_module, "_DENSE_MAX_DIM", dimension - 1)
    mocker.patch.object(sqd_module.lib, "davidson1", return_value=_UNCONVERGED_DAVIDSON)
    mocker.patch.object(sqd_module, "_block_roots", return_value=None)

    message = (
        f"The iterative eigensolver failed on a {dimension}-determinant subspace, "
        "and a dense solve would need 0.0 GiB per matrix. Set SQDConfig.max_dim "
        "to bound the subspace."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        sqd_module.solve_lowest_roots(h_proj, deviation, 0.2)


def _rotated_spectrum(eigenvalues, spin_squares=None, seed=3):
    """A dense symmetric matrix with exactly ``eigenvalues``, as sparse, and the
    ``S^2`` deviation from a singlet that gives each eigenvector its entry of
    ``spin_squares`` (default: all singlets)."""
    dimension = len(eigenvalues)
    rotation, _ = np.linalg.qr(
        np.random.default_rng(seed).standard_normal((dimension, dimension))
    )

    def rotated(diagonal):
        matrix = rotation @ np.diag(diagonal) @ rotation.T
        return scipy.sparse.csr_array((matrix + matrix.T) / 2)

    if spin_squares is None:
        return rotated(eigenvalues), scipy.sparse.csr_array((dimension, dimension))
    return rotated(eigenvalues), rotated(spin_squares)


def test_the_block_solve_returns_every_copy_of_a_degenerate_root(monkeypatch):
    """A single-vector solve sees one vector per eigenspace, so it would
    skip the second copy of a degenerate root and return the next root instead."""
    h_proj, deviation = _rotated_spectrum(np.r_[0.0, 1.0, 1.0, np.arange(2.0, 49.0)])
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)

    values, _ = sqd_module.solve_lowest_roots(h_proj, deviation, 0.0, 3)

    np.testing.assert_allclose(values, [0.0, 1.0, 1.0], atol=1e-10)


def test_the_block_solve_leaves_the_lowest_determinants_sector(monkeypatch):
    """The lowest root can lie in a block of the operator that the
    lowest-diagonal determinant has no overlap with, as a spin target other than
    the reference's does; the block solve must still find it."""
    reference_block = scipy.sparse.diags_array(np.r_[-3.0, np.arange(1.0, 20.0)])
    other_block, _ = _rotated_spectrum(np.r_[-10.0, np.arange(0.0, 19.0)])
    h_proj = scipy.sparse.csr_array(
        scipy.sparse.block_diag([reference_block, other_block])
    )
    deviation = scipy.sparse.csr_array(h_proj.shape)
    assert int(np.argmin(h_proj.diagonal())) == 0
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)

    (block,), _ = sqd_module.solve_lowest_roots(h_proj, deviation, 0.0, block=True)

    assert block == pytest.approx(-10.0, abs=1e-8)


def test_an_unconverged_block_solve_falls_back_to_the_dense_one(mocker, monkeypatch):
    h_proj, deviation = _penalized_subspace()
    expected = np.linalg.eigvalsh(_penalized_dense(h_proj, deviation, 0.2))[:2]
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    dimension = h_proj.shape[0]
    mocker.patch.object(sqd_module, "_davidson_roots", return_value=None)
    mocker.patch.object(
        sqd_module.scipy.sparse.linalg,
        "lobpcg",
        return_value=(np.arange(6.0), np.eye(dimension, 6)),
    )
    dense = mocker.spy(sqd_module, "_densify")

    values, vectors = sqd_module.solve_lowest_roots(h_proj, deviation, 0.2, 2)

    dense.assert_called_once()
    np.testing.assert_allclose(values, expected, atol=1e-12)
    assert vectors.shape == (dimension, 2)


def test_a_block_too_wide_for_the_subspace_is_solved_densely(mocker, monkeypatch):
    """LOBPCG needs the subspace to exceed five times its block, so a request
    whose block does not fit goes straight to the dense solve."""
    h_proj, deviation = _penalized_subspace()
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    block = mocker.spy(sqd_module.scipy.sparse.linalg, "lobpcg")
    n_roots = h_proj.shape[0] // 5

    values, _ = sqd_module.solve_lowest_roots(h_proj, deviation, 0.2, n_roots)

    block.assert_not_called()
    assert values.shape == (n_roots,)


def test_lowest_roots_iterative_branch_repeats_bitwise(mocker, monkeypatch):
    """A repeated iterative solve returns the same eigenpair to the last bit."""
    h_proj, deviation = _penalized_subspace()
    monkeypatch.setattr(sqd_module, "_ITERATIVE_SUBSPACE_MIN", 1)
    dense = mocker.spy(sqd_module, "_densify")

    first_values, first_vectors = sqd_module.solve_lowest_roots(
        h_proj, deviation, 0.2, 2
    )
    second_values, second_vectors = sqd_module.solve_lowest_roots(
        h_proj, deviation, 0.2, 2
    )

    dense.assert_not_called()
    np.testing.assert_array_equal(first_values, second_values)
    np.testing.assert_array_equal(first_vectors, second_vectors)


def test_projected_matrices_handles_an_empty_subspace():
    one_body, two_body, n_orb, _ = _h2_integrals()
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)
    h_proj, s2_proj = project_onto_determinants([], [], h_spin, g_spin, n_orb)
    assert h_proj.shape == (0, 0)
    assert s2_proj.shape == (0, 0)


def _projected_s2(space, n_orb):
    return project_onto_determinants(
        space,
        [spatial_to_spin_occupations(a, b, n_orb) for a, b in space],
        np.zeros((2 * n_orb,) * 2),
        np.zeros((2 * n_orb,) * 4),
        n_orb,
    )[1].toarray()


def test_s2_eigenvalues_are_singlet_and_triplet():
    """Two electrons in two orbitals span one triplet (S^2 = 2) and singlets (0)."""
    space = [((a,), (b,)) for a in range(2) for b in range(2)]
    matrix = _projected_s2(space, 2)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    rounded = np.round(np.linalg.eigvalsh(matrix), 9)
    assert sorted(rounded) == pytest.approx([0.0, 0.0, 0.0, 2.0], abs=1e-8)


def test_s2_of_high_spin_determinant_is_maximal():
    """Both electrons alpha: S = 1, so S^2 = 2 exactly and diagonally."""
    np.testing.assert_allclose(_projected_s2([((0, 1), ())], 2), [[2.0]], atol=1e-9)


@pytest.mark.parametrize(
    "candidates, kept",
    [
        (["1010", "1100", "0110", "1110"], ["1010", "0110"]),
        (["1100"], []),
    ],
)
def test_filter_symmetry_keeps_only_correct_particle_numbers(candidates, kept):
    assert filter_symmetry(candidates, n_orb=2, n_alpha=1, n_beta=1) == kept


def test_bit_flip_correction_always_restores_particle_numbers():
    rng = np.random.default_rng(11)
    occupancy = np.full((2, 3), 0.5)
    for bits in ["111000", "000111", "110100", "000000", "111111"]:
        fixed = apply_bit_flip_correction(
            bits, n_orb=3, n_alpha=2, n_beta=1, occupancy=occupancy, rng=rng
        )
        assert set(fixed) <= {"0", "1"}
        assert len(fixed) == 6
        assert fixed[:3].count("1") == 2
        assert fixed[3:].count("1") == 1


@pytest.mark.parametrize(
    "n_alpha, n_beta, match",
    [(-1, 1, "n_alpha"), (3, 1, "n_alpha"), (1, -1, "n_beta"), (1, 3, "n_beta")],
)
def test_bit_flip_correction_rejects_impossible_sector_counts(n_alpha, n_beta, match):
    with pytest.raises(ValueError, match=f"{match} must be between 0 and n_orb"):
        apply_bit_flip_correction(
            "1010",
            n_orb=2,
            n_alpha=n_alpha,
            n_beta=n_beta,
            occupancy=np.full((2, 2), 0.5),
            rng=np.random.default_rng(0),
        )


@pytest.mark.parametrize(
    "bits, n_alpha, n_beta, expected",
    [("0000", 2, 0, "1100"), ("1000", 1, 2, "1011")],
)
def test_bit_flip_correction_accepts_a_full_sector(bits, n_alpha, n_beta, expected):
    """``n_orb`` electrons per sector is the bound itself, not past it."""
    fixed = apply_bit_flip_correction(
        bits,
        n_orb=2,
        n_alpha=n_alpha,
        n_beta=n_beta,
        occupancy=np.full((2, 2), 0.5),
        rng=np.random.default_rng(0),
    )
    assert fixed == expected


@pytest.mark.parametrize(
    "distance, threshold, expected",
    [(0.2, 0.5, 0.01), (0.5, 0.5, 0.01), (0.8, 0.5, 0.31)],
)
def test_modified_relu_is_the_published_flip_weight(distance, threshold, expected):
    """arXiv:2405.05068: ``delta`` up to the threshold, then linear above it."""
    assert _modified_relu(distance, threshold, 0.01) == pytest.approx(expected)


@pytest.mark.parametrize(
    "part, target, average, candidates, weights, flipped, corrected",
    [
        # Emptying: distance is how far each occupied bit sits from full.
        (
            [1, 1, 1],
            1,
            [1.0, 0.5, 0.2],
            [0, 1, 2],
            [0.01, 0.5 - 1 / 3 + 0.01, 0.8 - 1 / 3 + 0.01],
            [0, 1],
            [0, 0, 1],
        ),
        # Filling: distance is how far each empty bit sits from empty.
        (
            [0, 0, 1],
            2,
            [0.9, 0.1, 1.0],
            [0, 1],
            [0.9 - 2 / 3 + 0.01, 0.01],
            [0],
            [1, 0, 1],
        ),
    ],
)
def test_bit_flip_draws_follow_the_modified_relu_weights(
    mocker, part, target, average, candidates, weights, flipped, corrected
):
    """The draw's probabilities are the normalised flip weights, and exactly the
    surplus or deficit is flipped."""
    rng = mocker.Mock(spec=np.random.Generator)
    rng.choice.return_value = np.array(flipped)

    result = _correct_spin_part(list(part), target, np.array(average), 3, rng)

    rng.choice.assert_called_once()
    assert list(rng.choice.call_args.args[0]) == candidates
    call = rng.choice.call_args.kwargs
    assert call["size"] == len(flipped)
    assert call["replace"] is False
    np.testing.assert_allclose(call["p"], np.array(weights) / sum(weights))
    assert result == corrected


def test_bit_flip_correction_is_deterministic_under_a_seed():
    occupancy = np.full((2, 3), 0.5)
    kwargs = dict(n_orb=3, n_alpha=2, n_beta=1, occupancy=occupancy)
    first = apply_bit_flip_correction("111000", rng=np.random.default_rng(5), **kwargs)
    second = apply_bit_flip_correction("111000", rng=np.random.default_rng(5), **kwargs)
    assert first == second


def test_bit_flip_correction_prefers_flipping_uncertain_orbitals():
    """A confidently-occupied orbital is preferentially kept, not always kept.

    The modified-ReLU weighting puts a small floor on every candidate so no
    orbital is ever excluded from the draw, making retention statistical
    rather than absolute.
    """
    occupancy = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    rng = np.random.default_rng(3)
    trials = 200
    confident_survivals = 0
    uncertain_survivals = 0

    for _ in range(trials):
        fixed = apply_bit_flip_correction(
            "111100", n_orb=3, n_alpha=1, n_beta=1, occupancy=occupancy, rng=rng
        )
        assert fixed[:3].count("1") == 1
        assert fixed[3:].count("1") == 1
        confident_survivals += fixed[0] == "1"
        uncertain_survivals += fixed[1] == "1"

    assert confident_survivals > 0.9 * trials
    assert confident_survivals > uncertain_survivals


def test_bit_flip_correction_leaves_valid_bitstrings_untouched():
    occupancy = np.full((2, 2), 0.5)
    assert (
        apply_bit_flip_correction(
            "1010",
            n_orb=2,
            n_alpha=1,
            n_beta=1,
            occupancy=occupancy,
            rng=np.random.default_rng(0),
        )
        == "1010"
    )


@pytest.mark.parametrize("lambda_penalty", [0.0, 0.2, 20.0])
def test_the_singlet_solve_skips_a_lower_triplet(lambda_penalty):
    """The lowest projected root is the Sz=0 triplet component (S^2 = 2, energy
    -0.3). The singlet solve must return the singlet (energy 0.3) whatever the
    penalty, including one too small to lift the triplet above it."""
    one_body, two_body, n_orb = build_degenerate_orbital_integrals(exchange=0.3)
    solver = _solver(
        n_orb,
        1,
        1,
        n_batches=4,
        batch_size=256,
        n_recovery_iterations=1,
        lambda_penalty=lambda_penalty,
        rng=np.random.default_rng(0),
    )

    result = solver.solve(uniform_full_space_probs(n_orb, 1, 1), one_body, two_body)

    assert result.energy == pytest.approx(0.3, abs=1e-8)
    assert result.states[0].spin_square == pytest.approx(0.0, abs=1e-8)


def test_spin_penalty_targets_a_polarised_sector_s_squared():
    """A large penalty must still land on the sector's exact ground state, which
    it only does if the penalty's target spin is the sector's own ``S``."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    solver = _solver(
        n_orb,
        3,
        1,
        n_batches=1,
        batch_size=64,
        n_recovery_iterations=1,
        lambda_penalty=50.0,
    )

    result = solver.solve(uniform_full_space_probs(n_orb, 3, 1), one_body, two_body)

    assert result.energy == pytest.approx(
        dense_fci_energy(one_body, two_body, 3, 1), abs=1e-8
    )


def test_beta_one_body_applies_to_the_beta_channel():
    """``one_body_beta`` must reach the beta spin-orbitals, not the alpha ones.

    SQD blocks its spin-orbitals -- index ``p < n_orb`` is alpha -- which is the
    opposite of the circuits' interleaved order, so a mix-up here is plausible
    and silent: particle number and Sz are unchanged by swapping the channels.

    With no two-body term and diagonal one-body matrices, every determinant is
    an eigenstate, so the ``(2 alpha, 1 beta)`` sector energy is exact by hand:
    alpha must fill both orbitals (``-0.9 + 0.4``) and beta takes the lower of
    its own diagonal (``-0.6``), totalling ``-1.1``. Swapping the channels would
    give ``(-0.2 - 0.6) + (-0.9) = -1.7`` instead.
    """
    n_orb, n_alpha, n_beta = 2, 2, 1
    h_alpha = np.diag([-0.9, 0.4])
    h_beta = np.diag([-0.2, -0.6])
    two_body = np.zeros((n_orb,) * 4)
    probs = uniform_full_space_probs(n_orb, n_alpha, n_beta)

    solver = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_batches=1,
        batch_size=8,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )
    result = solver.solve(probs, h_alpha, two_body, one_body_beta=h_beta)

    assert result.energy == pytest.approx(-1.1, abs=1e-9)


@pytest.mark.parametrize(
    "batch_size,expected_subspace",
    [(1, 1), (2, 4), (8, 4)],
)
def test_batch_size_sets_the_number_of_samples_drawn(batch_size, expected_subspace):
    """``batch_size`` is the per-batch sample count, so the recovered subspace
    grows with it until it saturates the space.

    A two-orbital ``(1, 1)`` space spans four determinants. One draw can only
    ever yield one, while two or more saturate it. This discriminates the
    documented behavior from the ``n_samples = sqrt(batch_size) / 2`` scaling
    it replaced, under which ``batch_size=8`` drew a single sample and left the
    subspace at one determinant -- the mean-field answer, for any budget.

    ``include_reference=False`` so the subspace is exactly what was drawn: the
    reference determinant would otherwise contribute a half of its own and the
    single-draw case could no longer land on one determinant.
    """
    one_body, two_body, n_orb, constant = _h2_integrals()
    probs = uniform_full_space_probs(n_orb, 1, 1)

    solver = _solver(
        n_orb,
        1,
        1,
        n_batches=1,
        batch_size=batch_size,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        include_reference=False,
        rng=np.random.default_rng(0),
    )
    result = solver.solve(probs, one_body, two_body, constant=constant)

    assert len(set(result.subspace)) == expected_subspace


def test_solver_carries_the_best_energy_across_iterations():
    """The returned energy is the minimum found over all iterations, not just
    the last one: a single-iteration solve reproduces iteration 0 of a
    multi-iteration solve seeded identically, so the multi-iteration result
    can never be worse.

    Zero two-body integrals and well-separated one-body diagonal energies
    make every determinant's projected energy an exact sum of orbital
    energies, with no near-degenerate ties for the batch-selection argmin to
    trip on. ``recovery=False`` keeps the sampled candidate list identical
    across iterations, so the outcome depends only on the seeded RNG.

    ``batch_size=1`` is load-bearing: 2 or more saturates this 9-determinant
    space in one iteration, so both solves hit the exact ground state and the
    comparison stops discriminating. So is ``include_reference=False``: the
    reference determinant here *is* the ground state, so including it would hand
    both solves the answer on iteration zero.
    """
    n_orb, n_alpha, n_beta = 3, 1, 1
    one_body = np.diag([-10.0, -0.1, 0.2])
    two_body = np.zeros((n_orb,) * 4)
    probs = uniform_full_space_probs(n_orb, n_alpha, n_beta)
    kwargs = dict(
        n_batches=2,
        batch_size=1,
        lambda_penalty=0.0,
        recovery=False,
        include_reference=False,
    )

    single = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_recovery_iterations=1,
        rng=np.random.default_rng(0),
        **kwargs,
    )
    single_energy = single.solve(probs, one_body, two_body).energy

    multi = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_recovery_iterations=3,
        rng=np.random.default_rng(0),
        **kwargs,
    )
    multi_energy = multi.solve(probs, one_body, two_body).energy

    # One draw lands a single determinant (orbitals 0 and 1, -10.0 + -0.1);
    # three iterations reach the true ground state with both electrons in
    # orbital 0.
    assert single_energy == pytest.approx(-10.1, abs=1e-9)
    assert multi_energy == pytest.approx(-20.0, abs=1e-9)


def _spy_on_retained(monkeypatch):
    """Capture what ``_heaviest_strings`` decides to keep, per call."""
    kept = []
    real = sqd_module._heaviest_strings

    def spy(weights, limit):
        result = real(weights, limit)
        kept.append(list(result))
        return result

    monkeypatch.setattr(sqd_module, "_heaviest_strings", spy)
    return kept


def _spy_on_dimensions(monkeypatch):
    """Capture the subspace dimension of every projected diagonalization."""
    dimensions = []
    real = sqd_module.project_onto_determinants

    def spy(dets, dets_spin, *args, **kwargs):
        dimensions.append(len(dets))
        return real(dets, dets_spin, *args, **kwargs)

    monkeypatch.setattr(sqd_module, "project_onto_determinants", spy)
    return dimensions


def _h4_exact_energy():
    one_body, two_body, _, _ = _h4_integrals()
    return dense_fci_energy(one_body, two_body, 2, 2, 0.0)


def _solve_h4(batch_size, seed, **solver_kwargs):
    """Five-iteration H4 ``(2, 2)`` solve from uniform probabilities, without
    recovery or the reference, so the subspace is only what was drawn or carried."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    return _solver(
        n_orb,
        2,
        2,
        n_batches=1,
        batch_size=batch_size,
        n_recovery_iterations=5,
        lambda_penalty=0.0,
        recovery=False,
        include_reference=False,
        rng=np.random.default_rng(seed),
        **solver_kwargs,
    ).solve(uniform_full_space_probs(n_orb, 2, 2), one_body, two_body)


def test_carryover_grows_the_subspace_across_iterations(monkeypatch):
    """Retention must enlarge later subspaces and lower the energy."""
    dimensions = _spy_on_dimensions(monkeypatch)
    energy = _solve_h4(1, seed=3, carryover_cutoff=1e-2).energy
    monkeypatch.undo()

    assert len(dimensions) == 5
    assert max(dimensions) > dimensions[0]
    # Measured 87 mHa on this configuration. A bound of a millihartree or two
    # would also pass on an implementation that retained almost nothing.
    assert energy < _solve_h4(1, seed=3).energy - 0.05


def test_carryover_can_recover_the_full_determinant_space():
    """The sharpest statement of what retention buys: on H4 with a sampling
    budget that reaches a quarter of the space, accumulating across iterations
    completes it and the projected energy becomes exactly FCI.

    Runs at the default tolerances, which are zero: early stopping would end the
    run before the accumulation finishes, which is exactly why it is opt-in (see
    ``test_the_convergence_break_can_stop_carryover_short``).
    """
    exact = _h4_exact_energy()
    full_space = 36  # C(4,2) alpha strings x C(4,2) beta strings

    plain = _solve_h4(4, seed=0)
    carried = _solve_h4(4, seed=0, carryover_cutoff=1e-2)

    assert len(set(plain.subspace)) < full_space
    assert plain.energy > exact + 0.02
    assert len(set(carried.subspace)) == full_space
    assert carried.energy == pytest.approx(exact, abs=1e-9)


def test_carryover_keeps_what_it_would_without_the_extension():
    """Carrying the extended strings would seed every batch of the next solve
    with the whole extended subspace, which compounds round over round."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    plain, extended = (
        _solver(
            n_orb,
            2,
            2,
            n_batches=1,
            batch_size=2,
            n_recovery_iterations=3,
            carryover_cutoff=1e-2,
            recovery=False,
            include_reference=False,
            extension=extension,
        ).solve(uniform_full_space_probs(n_orb, 2, 2), one_body, two_body)
        for extension in (None, "singles")
    )

    assert plain.carried != ((), ())
    assert extended.carried == plain.carried
    assert len(set(extended.subspace)) > len(set(plain.subspace))


def test_the_convergence_break_can_stop_carryover_short():
    """Pins the cost of ending recovery early, which is why it is opt-in.

    Carryover improves the subspace non-monotonically, so the break stops 6
    determinants and 11.7 mHa short of the full space the same run reaches
    without it. Tolerances are passed explicitly since they default to zero.
    """
    stopped = _solve_h4(
        4,
        seed=0,
        carryover_cutoff=1e-2,
        recovery_energy_tol=1e-8,
        recovery_occupancies_tol=1e-5,
    )

    assert stopped.amplitudes.size == 30
    assert stopped.energy - _h4_exact_energy() == pytest.approx(1.16846068e-2, abs=1e-9)


def test_carried_strings_persist_through_an_iteration_that_does_not_resample_them(
    monkeypatch,
):
    """A carried string must still be there after an iteration whose own draw
    was something else, otherwise retention spans only that one iteration.

    Asserted on the retained strings rather than subspace sizes: a
    single-iteration lookback reaches the same sizes here, which is why a size
    assertion cannot tell the two apart.
    """
    kept = _spy_on_retained(monkeypatch)

    _solve_h4(1, seed=3, carryover_cutoff=1e-3)

    # Two calls per iteration (alpha then beta), skipping the first iteration
    # where nothing has been retained yet.
    alpha_rounds = [set(k) for k in kept[0::2]]
    assert len(alpha_rounds) >= 3
    # Something retained early is still retained at the end.
    assert alpha_rounds[0] & alpha_rounds[-1]


def test_carryover_weights_rank_the_halves_by_probability():
    """The cap keeps the heaviest strings, so the weights it ranks by must
    follow the eigenvector's probability rather than the order encountered."""
    strings_alpha = ("100", "010", "001")
    strings_beta = ("010", "001", "100")
    amplitudes = np.diag([0.9, 0.4, 0.1])

    alpha_weights, _ = compute_carryover_weights(
        strings_alpha, strings_beta, amplitudes, cutoff=1e-8
    )
    assert alpha_weights["100"] > alpha_weights["010"] > alpha_weights["001"]
    assert alpha_weights["100"] == pytest.approx(0.81)


def test_carryover_weights_rank_by_the_full_marginal_not_the_eligible_part():
    """A string's rank must come from its weight across the whole subspace, not
    only from the determinants that cleared the cutoff: summing eligible ones
    alone ranks ``01`` first and loses the heavier ``10``."""
    strings_alpha = ("10", "01")
    strings_beta = ("10", "01")
    amplitudes = np.array([[0.3, 0.9], [0.4, 0.0]])

    alpha_weights, _ = compute_carryover_weights(
        strings_alpha, strings_beta, amplitudes, cutoff=0.4
    )

    # 0.9 is the largest, so the cutoff sits at 0.36: only 0.4 and 0.9 clear it.
    assert set(alpha_weights) == {"10", "01"}
    assert alpha_weights["10"] == pytest.approx(0.3**2 + 0.9**2)
    assert alpha_weights["01"] == pytest.approx(0.4**2)
    assert alpha_weights["10"] > alpha_weights["01"]


_NUDGED = 1.0 - 2.0**-52


@pytest.mark.parametrize(
    "weights, limit, expected",
    [
        # Ranking is by weight, not lexicographic: a lexicographic cap passes
        # every test that only inspects subspace sizes.
        ({"001": 0.9, "010": 0.05, "100": 0.05}, 1, ("001",)),
        ({"001": 0.05, "010": 0.05, "100": 0.9}, 1, ("100",)),
        ({"001": 0.05, "010": 0.05, "100": 0.9}, 2, ("100", "001")),
        # Weights differing at the last bit resolve the same way every time:
        # threaded BLAS and set order perturb eigenvector components there.
        ({"010": 1.0, "001": _NUDGED}, 1, ("001",)),
        ({"010": _NUDGED, "001": 1.0}, 1, ("001",)),
        # Rounding to twelve places absorbs only float noise.
        ({"001": 0.5, "010": 0.5 + 1e-10}, 1, ("010",)),
        ({"001": 0.5, "010": 0.5 + 1e-14}, 1, ("001",)),
        ({"001": 0.1, "010": 0.3, "100": 0.2}, None, ("010", "100", "001")),
    ],
)
def test_the_cap_keeps_the_heaviest_strings(weights, limit, expected):
    assert _heaviest_strings(weights, limit) == expected


def test_carryover_cutoff_prunes_relative_to_the_largest_coefficient():
    """The cutoff must drop light determinants, and must mean the same thing at
    any subspace size: a normalized eigenvector's components fall as
    1/sqrt(m), so an absolute threshold would prune almost nothing at large m.
    Scaling the whole vector therefore must not change what is retained."""
    strings_alpha = ("10", "01")
    strings_beta = ("10", "01")
    # Determinants "1010" (0.8), "0101" (0.5) and "1001" (0.05); "0110" is absent.
    amplitudes = np.array([[0.8, 0.05], [0.0, 0.5]])

    kept = compute_carryover_weights(
        strings_alpha, strings_beta, amplitudes, cutoff=0.1
    )[1]
    scaled = compute_carryover_weights(
        strings_alpha, strings_beta, amplitudes / 100.0, cutoff=0.1
    )[1]

    # 0.05 is below a tenth of 0.8, and it is the only determinant placing beta
    # "01" alongside alpha "10", so beta "01" survives only through "0101".
    assert set(kept) == {"10", "01"}
    assert set(kept) == set(scaled)

    # Raising the cutoff past 0.5 leaves only the "1010" determinant eligible.
    pruned = compute_carryover_weights(
        strings_alpha, strings_beta, amplitudes, cutoff=0.7
    )[1]
    assert set(pruned) == {"10"}


def test_a_determinant_at_the_cutoff_is_not_retained():
    """Retention needs a coefficient that exceeds the cutoff, not one equal to
    it: half of 0.8 is exactly 0.4, so beta ``01`` is dropped."""
    _, beta_weights = compute_carryover_weights(
        ("10",), ("10", "01"), np.array([[0.8, 0.4]]), cutoff=0.5
    )

    assert set(beta_weights) == {"10"}


@pytest.mark.parametrize("cap", [1, 2])
def test_max_carryover_bounds_the_subspace(monkeypatch, cap):
    """The cap must actually bind, holding the subspace below what uncapped
    carryover reaches -- that is the whole point of offering it."""

    def run(max_carryover):
        dimensions = _spy_on_dimensions(monkeypatch)
        _solve_h4(1, seed=3, carryover_cutoff=1e-8, max_carryover=max_carryover)
        monkeypatch.undo()
        return dimensions

    capped = run(cap)
    uncapped = run(None)

    # A batch's subspace is the product of the two pools, each holding at most
    # the cap plus this batch's own single draw.
    assert max(capped) <= (cap + 1) ** 2
    assert max(capped) < max(uncapped)


@pytest.mark.parametrize("mapping", ["assignment", "argmax"])
def test_carried_strings_follow_a_permuted_basis(mapping):
    """New orbital ``p`` is old orbital ``source[p]`` up to sign, so each new
    string reads its occupations from those old positions."""
    source = [2, 0, 3, 1]
    overlap = np.zeros((4, 4))
    overlap[np.arange(4), source] = [1.0, -1.0, 1.0, -1.0]

    mapped = map_carried_strings(("1100", "1010"), overlap, mapping)

    assert mapped == ("0101", "1100")


def test_assignment_keeps_electron_counts_where_argmax_does_not():
    """Two new orbitals overlap old orbital 0 most, so argmax copies its
    occupation twice; the one-to-one assignment cannot."""
    overlap = np.array(
        [
            [0.70, 0.60, 0.39],
            [0.71, -0.60, -0.37],
            [0.00, 0.53, -0.85],
        ]
    )

    assert map_carried_strings(("100",), overlap, "argmax") == ("110",)
    (assigned,) = map_carried_strings(("100",), overlap, "assignment")
    assert assigned.count("1") == 1


def test_mapped_strings_keep_their_order_without_duplicates():
    """The order is carryover's weight ranking, which a cap later truncates."""
    overlap = np.array([[1.0, 0.0], [1.0, 0.1]])

    assert map_carried_strings(("10", "01", "11"), overlap, "argmax") == ("11", "00")


def test_strings_carried_into_a_solve_join_its_first_iteration():
    """A string nothing sampled must still be in the subspace when carried in."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    solver = _solver(
        n_orb,
        2,
        2,
        n_batches=1,
        n_recovery_iterations=1,
        recovery=False,
        include_reference=False,
    )

    result = solver.solve(
        {"11001100": 1.0}, one_body, two_body, carried=(("0011",), ("0101",))
    )

    assert set(result.strings_alpha) == {"1100", "0011"}
    assert set(result.strings_beta) == {"1100", "0101"}


def test_nothing_is_carried_out_of_a_solve_without_carryover():
    one_body, two_body, n_orb, _ = _h4_integrals()
    solver = _solver(n_orb, 2, 2, n_recovery_iterations=1)
    result = solver.solve(uniform_full_space_probs(n_orb, 2, 2), one_body, two_body)

    assert solver.carried_strings(result) == ((), ())


def test_recovery_accumulates_probability_onto_collapsed_bitstrings(monkeypatch):
    """Correction is many-to-one, and the collapsed multiplicity must survive it.

    The correction is pinned to a fixed mapping so the expected distribution is
    exact: deduplicating with a ``set`` and looking each survivor up in the
    original distribution would give ``1010`` nothing, and a uniform rebuild
    would give every survivor a third.
    """
    corrections = {"1111": "1010", "1100": "1010", "0011": "0101", "1001": "1001"}
    monkeypatch.setattr(
        sqd_module, "apply_bit_flip_correction", lambda bits, *_args: corrections[bits]
    )
    solver = _solver(2, 1, 1)
    probs = {"1111": 0.4, "1100": 0.2, "0011": 0.3, "1001": 0.1}

    recovered = solver._recovered_distribution(probs, iteration=1)

    assert recovered == {
        "1010": pytest.approx(0.6),
        "0101": pytest.approx(0.3),
        "1001": pytest.approx(0.1),
    }


def test_recovery_corrects_an_out_of_sector_sample_into_a_distribution():
    """With the real correction, a sample holding both electrons in alpha comes
    back as one in-sector determinant carrying all the probability."""
    recovered = _solver(2, 1, 1)._recovered_distribution({"1100": 1.0}, iteration=1)

    assert len(recovered) == 1
    assert filter_symmetry(recovered, n_orb=2, n_alpha=1, n_beta=1) == list(recovered)
    assert sum(recovered.values()) == pytest.approx(1.0)


def test_a_zero_weight_distribution_is_recovered_as_uniform():
    """Survivors that carry no probability at all still form a distribution."""
    solver = _solver(2, 1, 1)
    probs = {"1010": 0.0, "0101": 0.0, "1100": 0.0}

    assert solver._recovered_distribution(probs, iteration=0) == {
        "1010": 0.5,
        "0101": 0.5,
    }


def test_recovery_leaves_the_first_iteration_on_the_sampled_probabilities():
    """Iteration zero postselects rather than corrects, so survivors keep their
    sampled weights renormalized."""
    solver = _solver(2, 1, 1, rng=np.random.default_rng(0))
    probs = {"1010": 0.6, "0101": 0.2, "1100": 0.2}

    recovered = solver._recovered_distribution(probs, iteration=0)

    # "1100" holds both electrons in the alpha sector, so postselection drops it.
    assert recovered == {"1010": pytest.approx(0.75), "0101": pytest.approx(0.25)}


def test_a_batch_draws_distinct_configurations():
    """A batch of size k contributes k distinct configurations. With replacement,
    4 draws from 4 equally likely candidates reach all of them ~9% of the time."""
    solver = _solver(
        2,
        1,
        1,
        n_batches=1,
        batch_size=4,
        include_reference=False,
        rng=np.random.default_rng(0),
    )
    candidates = dict.fromkeys(["1010", "1001", "0110", "0101"], 0.25)

    for _ in range(20):
        ((strings_alpha, strings_beta),) = solver._draw_batches(candidates, [], [])
        # All four determinants means both halves appeared in both sectors.
        assert set(strings_alpha) == {"10", "01"}
        assert set(strings_beta) == {"10", "01"}


def test_a_batch_cannot_ask_for_more_than_the_positive_probability_pool():
    """An oversized batch_size must clamp to the positive-probability pool rather
    than raise."""
    solver = _solver(
        2,
        1,
        1,
        n_batches=1,
        batch_size=100,
        include_reference=False,
        rng=np.random.default_rng(0),
    )
    candidates = {"1010": 0.5, "0101": 0.5, "1001": 0.0}

    ((strings_alpha, strings_beta),) = solver._draw_batches(candidates, [], [])

    assert set(strings_alpha) | set(strings_beta) == {"10", "01"}


def test_sector_strings_are_ordered_for_pyscf_addressing():
    """PySCF addresses determinants by ascending CI-string integer, which is not
    the strings' lexicographic order since bit ``p`` is character ``p``."""
    solver = _solver(3, 1, 1, rng=np.random.default_rng(0))
    counts = {"100": 1, "010": 1, "001": 1}

    strings = solver._sector_strings(counts, [], "100", target=1, max_dim=None)

    assert [ci_string_to_int(half) for half in strings] == [1, 2, 4]
    assert strings == ("100", "010", "001")
    # Lexicographic ordering would have put "001" first.
    assert strings != tuple(sorted(strings))


def test_the_reference_determinant_is_always_available():
    """The aufbau determinant must be in the subspace even when sampling never
    produced it, bounding the fragment's energy by its reference."""
    n_orb = 3
    one_body = np.diag([-10.0, -0.1, 0.2])
    two_body = np.zeros((n_orb,) * 4)
    # Only a doubly-excited determinant is ever sampled.
    probs = {"001001": 1.0}
    kwargs = dict(
        n_batches=1,
        batch_size=1,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )

    without = _solver(n_orb, 1, 1, include_reference=False, **kwargs).solve(
        probs, one_body, two_body
    )
    with_reference = _solver(n_orb, 1, 1, include_reference=True, **kwargs).solve(
        probs, one_body, two_body
    )

    assert without.strings_alpha == ("001",)
    assert without.energy == pytest.approx(0.4, abs=1e-9)
    # The reference "100100" puts both electrons in orbital 0.
    assert "100" in with_reference.strings_alpha
    assert with_reference.energy == pytest.approx(-20.0, abs=1e-9)


@pytest.mark.parametrize("max_dim", [1, 2, (1, 3), (3, 1)])
def test_max_dim_caps_each_spin_sector(max_dim):
    """The cap binds per sector, so the subspace never exceeds their product."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    probs = uniform_full_space_probs(n_orb, 2, 2)
    cap_alpha, cap_beta = max_dim if isinstance(max_dim, tuple) else (max_dim, max_dim)

    result = _solver(
        n_orb,
        2,
        2,
        n_batches=2,
        batch_size=6,
        n_recovery_iterations=4,
        lambda_penalty=0.0,
        carryover_cutoff=1e-8,
        max_dim=max_dim,
        rng=np.random.default_rng(0),
    ).solve(probs, one_body, two_body)

    assert len(result.strings_alpha) <= cap_alpha
    assert len(result.strings_beta) <= cap_beta
    assert result.amplitudes.shape == (
        len(result.strings_alpha),
        len(result.strings_beta),
    )


def test_max_dim_keeps_the_reference_when_the_cap_binds():
    """At ``max_dim=1`` the one surviving string per sector must be the reference,
    whatever was sampled."""
    n_orb = 3
    one_body = np.diag([-10.0, -0.1, 0.2])
    two_body = np.zeros((n_orb,) * 4)
    probs = uniform_full_space_probs(n_orb, 1, 1)

    result = _solver(
        n_orb,
        1,
        1,
        n_batches=1,
        batch_size=8,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        max_dim=1,
        rng=np.random.default_rng(0),
    ).solve(probs, one_body, two_body)

    assert result.strings_alpha == ("100",)
    assert result.strings_beta == ("100",)


@pytest.mark.parametrize(
    "include_reference, carried, counts, max_dim, expected",
    [
        # Sampled strings rank by how often they were drawn.
        (False, [], {"100": 1, "010": 3, "001": 2}, 2, ("010", "001")),
        # Equal counts fall back to the string itself.
        (False, [], {"010": 2, "001": 2}, 1, ("001",)),
        # Reference first, then carried, then sampled, whatever the counts.
        (True, ["001"], {"010": 5}, 2, ("100", "001")),
        (True, ["001"], {"010": 5}, 1, ("100",)),
    ],
)
def test_max_dim_keeps_strings_in_priority_order(
    include_reference, carried, counts, max_dim, expected
):
    solver = _solver(3, 1, 1, include_reference=include_reference)

    kept = solver._sector_strings(counts, carried, "100", target=1, max_dim=max_dim)

    assert kept == expected


@pytest.mark.parametrize(
    "symmetrize_spin, candidates",
    [
        # Alpha "100" drawn twice against "010" once; beta "100" against "001".
        (False, ["100100", "100001", "010100"]),
        # Pooled, "100" is drawn three times, "001" twice and "010" once.
        (True, ["100100", "100001", "010001"]),
    ],
)
def test_max_dim_keeps_the_most_sampled_halves(symmetrize_spin, candidates):
    """Every candidate is drawn, so the counts are exact, and the half drawn
    most often survives a binding cap even though it is not lexically first."""
    solver = _solver(
        3,
        1,
        1,
        n_batches=1,
        batch_size=len(candidates),
        include_reference=False,
        max_dim=1,
        symmetrize_spin=symmetrize_spin,
    )

    batches = solver._draw_batches(dict.fromkeys(candidates, 1.0 / 3), [], [])

    assert batches == [(("100",), ("100",))]


@pytest.mark.parametrize(
    "candidates",
    [
        ("010001", "010100", "100001"),
        ("001010", "001100", "010100"),
    ],
)
def test_spin_symmetrisation_ranks_halves_by_their_combined_counts(candidates):
    solver = _solver(
        3,
        1,
        1,
        n_batches=1,
        batch_size=3,
        include_reference=False,
        max_dim=1,
        symmetrize_spin=True,
    )

    batches = solver._draw_batches(dict.fromkeys(candidates, 1.0 / 3), [], [])

    assert batches == [(("001",), ("001",))]


def test_symmetrize_spin_pools_the_sectors_together():
    """Sampling only "1001" offers alpha "10" and beta "01" separately; the merged
    pool offers both to both, spanning the singlet and triplet."""
    n_orb = 2
    one_body = np.diag([-1.0, -0.5])
    two_body = np.zeros((n_orb,) * 4)
    probs = {"1001": 1.0}
    kwargs = dict(
        n_batches=1,
        batch_size=4,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        include_reference=False,
        rng=np.random.default_rng(0),
    )

    separate = _solver(n_orb, 1, 1, symmetrize_spin=False, **kwargs).solve(
        probs, one_body, two_body
    )
    merged = _solver(n_orb, 1, 1, symmetrize_spin=True, **kwargs).solve(
        probs, one_body, two_body
    )

    assert set(separate.subspace) == {"1001"}
    assert set(merged.subspace) == {"1001", "1010", "0101", "0110"}


def test_bare_energy_leaves_out_the_spin_penalty():
    """The lone open-shell determinant "1001" is half singlet, half triplet
    (``<S^2> = 1``), so the singlet penalty adds ``lambda`` on top of its
    ``<H> = -1.5``; the bare energy is ``<H>`` alone."""
    n_orb = 2
    result = _solver(
        n_orb,
        1,
        1,
        n_batches=1,
        batch_size=4,
        n_recovery_iterations=1,
        lambda_penalty=0.5,
        include_reference=False,
        symmetrize_spin=False,
    ).solve({"1001": 1.0}, np.diag([-1.0, -0.5]), np.zeros((n_orb,) * 4))

    (state,) = result.states
    assert state.spin_square == pytest.approx(1.0)
    assert state.bare_energy == pytest.approx(-1.5)
    assert state.penalised_energy == pytest.approx(-1.0)


def test_symmetrize_spin_is_inactive_on_a_polarized_fragment():
    """Exchanging the sectors is not a symmetry at unequal electron counts, so the
    flag must be ignored rather than merge pools."""
    assert _solver(3, 2, 1, symmetrize_spin=True).symmetrize_spin is False
    assert _solver(3, 2, 2, symmetrize_spin=True).symmetrize_spin is True


@pytest.mark.parametrize(
    "alpha, beta, n_alpha, expected",
    [
        ("110", "110", 2, [("110", "110")]),
        ("110", "011", 2, [("110", "011"), ("011", "110")]),
        ("110", "001", 2, [("110", "001"), ("101", "010"), ("011", "100")]),
        ("110", "001", 1, [("100", "011"), ("010", "101"), ("001", "110")]),
        ("110", "001", 4, []),
    ],
)
def test_spin_partners_share_the_spatial_occupation(alpha, beta, n_alpha, expected):
    partners = enumerate_spin_partners(
        ci_string_to_int(alpha), ci_string_to_int(beta), n_alpha
    )

    assert partners == [(ci_string_to_int(a), ci_string_to_int(b)) for a, b in expected]


@pytest.mark.parametrize(
    "remove, expected", [(True, ("010", "100")), (False, ("111",))]
)
def test_electron_changes_add_or_remove_one_electron(remove, expected):
    assert enumerate_electron_changes({"110": 1.0}, remove=remove) == expected


@pytest.mark.parametrize(
    "max_open_shells, alpha, beta",
    [
        (3, ("110", "101", "011"), ("100", "010", "001")),
        (2, ("110",), ("001",)),
    ],
)
def test_spin_closure_adds_the_partners_of_significant_determinants(
    monkeypatch, max_open_shells, alpha, beta
):
    """One sampled determinant with three open shells; closure adds its two
    partners unless they exceed the open-shell cap."""
    monkeypatch.setattr(sqd_module, "_MAX_OPEN_SHELLS", max_open_shells)
    solver = _solver(
        3,
        2,
        1,
        n_batches=1,
        batch_size=1,
        n_recovery_iterations=1,
        include_reference=False,
        spin_closure=True,
    )

    result = solver.solve(
        {"110001": 1.0}, np.diag([-1.0, -0.5, -0.25]), np.zeros((3,) * 4)
    )

    assert result.strings_alpha == tuple(sorted(alpha, key=ci_string_to_int))
    assert result.strings_beta == tuple(sorted(beta, key=ci_string_to_int))


def test_spin_closure_pools_the_sectors_under_symmetrize_spin():
    """Four open shells give six partners, listed in opposite orders per sector,
    so a binding ``max_dim`` keeps different strings unless they are pooled."""
    n_orb = 4
    solver = _solver(
        n_orb,
        2,
        2,
        max_dim=2,
        include_reference=False,
        symmetrize_spin=True,
        spin_closure=True,
    )
    result = SQDResult(
        states=(SQDState(1, 0, 0.0, 0.0, 0.0, np.ones((1, 1))),),
        strings_alpha=("1100",),
        strings_beta=("0011",),
    )
    h_spin, g_spin = spatial_to_spin_integrals(
        np.zeros((n_orb, n_orb)), np.zeros((n_orb,) * 4), n_orb
    )

    closed = solver._close_spin(result, h_spin, g_spin, 0.0)

    assert closed.strings_alpha == closed.strings_beta == ("1100", "0011")


def _count_settled_diagonalizations(mocker, **solver_kwargs):
    """Diagonalizations in a two-orbital solve whose iterations all reproduce the
    first: zero two-body terms and one saturating batch per iteration."""
    n_orb = 2
    spy = mocker.spy(sqd_module, "project_onto_determinants")
    _solver(
        n_orb,
        1,
        1,
        n_batches=1,
        batch_size=16,
        lambda_penalty=0.0,
        recovery=False,
        rng=np.random.default_rng(0),
        **solver_kwargs,
    ).solve(
        uniform_full_space_probs(n_orb, 1, 1),
        np.diag([-1.0, -0.5]),
        np.zeros((n_orb,) * 4),
    )
    return spy.call_count


def test_recovery_stops_once_energy_and_occupancy_settle(mocker):
    """Both criteria are met at iteration one, so the rest are skipped."""
    count = _count_settled_diagonalizations(
        mocker,
        n_recovery_iterations=8,
        recovery_energy_tol=1e-8,
        recovery_occupancies_tol=1e-5,
    )

    # Iterations 0 and 1 to establish that nothing moved, then the break.
    assert count == 2


def test_recovery_runs_every_iteration_at_the_default_tolerances(mocker):
    """The default tolerances are zero, so no iteration can qualify to stop."""
    assert _count_settled_diagonalizations(mocker, n_recovery_iterations=5) == 5
    assert SQDConfig().recovery_energy_tol == 0.0
    assert SQDConfig().recovery_occupancies_tol == 0.0


@pytest.mark.parametrize("energy_tol, occupancies_tol", [(0.0, 1.0), (1.0, 0.0)])
def test_a_zero_tolerance_keeps_recovery_running(mocker, energy_tol, occupancies_tol):
    """Both changes must fall strictly below their tolerance, so a zero on
    either side disables stopping however generous the other is."""
    count = _count_settled_diagonalizations(
        mocker,
        n_recovery_iterations=5,
        recovery_energy_tol=energy_tol,
        recovery_occupancies_tol=occupancies_tol,
    )

    assert count == 5


def test_solver_is_reproducible_under_a_seed():
    one_body, two_body, n_orb, constant = _h2_integrals()
    probs = uniform_full_space_probs(n_orb, 1, 1)

    def run():
        solver = _solver(
            n_orb,
            1,
            1,
            n_batches=3,
            batch_size=8,
            n_recovery_iterations=2,
            rng=np.random.default_rng(42),
        )
        return solver.solve(probs, one_body, two_body, constant=constant).energy

    assert run() == pytest.approx(run(), abs=0.0)


def test_solver_raises_when_no_configuration_has_valid_symmetry():
    one_body, two_body, n_orb, _ = _h2_integrals()
    solver = _solver(n_orb, 1, 1, n_recovery_iterations=1, rng=np.random.default_rng(0))
    with pytest.raises(
        ValueError,
        match=exact_match(
            "No sampled bitstring matches the particle symmetry. Increase the "
            "backend shot count or n_recovery_iterations."
        ),
    ):
        solver.solve({"1100": 1.0}, one_body, two_body)


def test_occupancy_is_refreshed_from_batch_results():
    """A fresh solver starts at all-zero occupancy. After each solve() call,
    occupancy holds a valid per-spin electron distribution -- row 0 (alpha)
    summing to n_alpha and row 1 (beta) to n_beta -- refreshed from that
    call's own batch results. n_alpha != n_beta so a transposed or swapped
    row assignment would fail this check.
    """
    n_orb, n_alpha, n_beta = 4, 1, 3
    one_body = np.diag([-1.0, -0.5, 0.2, 0.7])
    two_body = np.zeros((n_orb,) * 4)
    probs = uniform_full_space_probs(n_orb, n_alpha, n_beta)

    solver = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_batches=2,
        batch_size=8,
        n_recovery_iterations=2,
        recovery=True,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )
    assert np.array_equal(solver.occupancy, np.zeros((2, n_orb)))

    solver.solve(probs, one_body, two_body)
    assert not np.array_equal(solver.occupancy, np.zeros((2, n_orb)))
    np.testing.assert_allclose(
        solver.occupancy.sum(axis=1), [n_alpha, n_beta], atol=1e-12
    )

    solver.solve(probs, one_body, two_body)
    np.testing.assert_allclose(
        solver.occupancy.sum(axis=1), [n_alpha, n_beta], atol=1e-12
    )


def test_batch_occupancy_is_the_eigenvector_weighted_occupation():
    """A batch's occupancy is ``sum_k |c_k|^2 n_k`` over its determinants, which
    the solver reads off the sector marginals instead of the determinants."""
    one_body, two_body, n_orb, _ = _h4_integrals()
    h_spin, g_spin = spatial_to_spin_integrals(one_body, two_body, n_orb)
    sectors = (("1110", "1101", "1011"), ("1000", "0100", "0001"))

    result, occupancy = _solver(n_orb, 3, 1)._diagonalize(
        sectors, h_spin, g_spin, constant=0.0
    )

    weights = result.eigenvector**2
    assert np.count_nonzero(weights > 1e-6) > 1
    bits = _bit_matrix(result.subspace, 2 * n_orb)
    expected = np.stack([weights @ bits[:, :n_orb], weights @ bits[:, n_orb:]])
    np.testing.assert_allclose(occupancy, expected, atol=1e-12)


@pytest.mark.parametrize("energy", ["penalised_energy", "bare_energy"])
@pytest.mark.parametrize(
    "n_alpha, n_beta, states",
    [
        pytest.param(2, 2, {1: 2, 3: 2, 5: 1}, id="closed-shell"),
        pytest.param(3, 1, {3: 2, 5: 1}, id="open-shell"),
    ],
)
def test_requested_states_reproduce_fci_per_multiplicity_on_a_complete_subspace(
    n_alpha, n_beta, states, energy
):
    """With every determinant in the subspace, each multiplicity's roots are the
    exact FCI roots of that spin, in one solve over one subspace; their spin is
    exact, so the penalty vanishes and both energies match FCI."""
    one_body, two_body, n_orb, constant = _h4_integrals()
    expected = fci_roots_by_multiplicity(one_body, two_body, n_alpha, n_beta, constant)

    result = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_batches=1,
        batch_size=64,
        n_recovery_iterations=1,
        states=states,
        lambda_penalty=1.0,
    ).solve(
        uniform_full_space_probs(n_orb, n_alpha, n_beta),
        one_body,
        two_body,
        constant=constant,
    )

    assert_roots_match(result.states, expected, states, energy=attrgetter(energy))


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta, config, message",
    [
        (
            4,
            2,
            2,
            {"states": {2: 1}},
            "SQDConfig.states asks for multiplicity 2, which 4 electrons cannot "
            "reach: a multiplicity and its electron count have opposite parity.",
        ),
        (
            4,
            3,
            1,
            {"states": {1: 1}},
            "SQDConfig.states asks for multiplicity 1, below this fragment's "
            "lowest, 3: S cannot be below |Sz| with n_alpha=3, n_beta=1.",
        ),
        (
            3,
            2,
            2,
            {"states": {5: 1}},
            "SQDConfig.states asks for 1 of multiplicity 5, but 4 electrons in 3 "
            "orbitals have only 0 of that multiplicity.",
        ),
        (
            2,
            1,
            1,
            {"states": {1: 4}},
            "SQDConfig.states asks for 4 of multiplicity 1, but 2 electrons in 2 "
            "orbitals have only 3 of that multiplicity.",
        ),
        (
            4,
            2,
            2,
            {"states": {1: 2}, "lambda_penalty": 0.0},
            "SQDConfig.states asks for more than the lowest state, which needs "
            "lambda_penalty > 0 to target each multiplicity.",
        ),
        (
            10,
            5,
            5,
            {"extension": "singles"},
            "SQDConfig.extension='singles' can grow this fragment's subspace to "
            f"its full 63504 determinants, {UNBOUNDED_ADVICE}",
        ),
        (
            10,
            5,
            5,
            {"extension": "auto"},
            "SQDConfig.extension='auto' can grow this fragment's subspace to its "
            f"full 63504 determinants, {UNBOUNDED_ADVICE}",
        ),
    ],
    ids=[
        "parity",
        "below-sz",
        "above-maximum",
        "too-many-roots",
        "excited-without-penalty",
        "unbounded-extension",
        "unbounded-default-extension",
    ],
)
def test_the_solver_rejects_settings_the_fragment_cannot_hold(
    n_orb, n_alpha, n_beta, config, message
):
    with pytest.raises(ValueError, match=exact_match(message)):
        _solver(n_orb, n_alpha, n_beta, **config)


def test_a_capped_extension_is_accepted_on_a_large_fragment():
    assert _solver(10, 5, 5, extension="singles", max_dim=50).extension == "singles"


def test_the_lowest_state_alone_needs_no_penalty():
    assert _solver(4, 2, 2, states={1: 1}, lambda_penalty=0.0).states == {1: 1}


@pytest.mark.parametrize(
    "n_alpha, n_beta, states, symmetrized",
    [(2, 2, {1: 2}, True), (2, 2, None, False), (3, 1, {3: 2}, False)],
    ids=["closed-shell-states", "ground-state-default", "open-shell"],
)
def test_requesting_states_symmetrises_spin(n_alpha, n_beta, states, symmetrized):
    assert _solver(4, n_alpha, n_beta, states=states).symmetrize_spin is symmetrized


@pytest.mark.parametrize(
    "states, extension, resolved",
    [
        (None, "auto", "singles"),
        ({1: 2}, "auto", "singles"),
        ({1: 2}, None, None),
        (None, "doubles", "doubles"),
    ],
)
def test_auto_extension_means_singles(states, extension, resolved):
    assert _solver(4, 2, 2, states=states, extension=extension).extension == resolved


def test_carryover_weights_pool_eligibility_and_sum_weight_over_states():
    """A string any state needs is kept, and its weight adds over the states, so
    an excited state's determinants survive beside the ground state's."""
    ground = np.array([[1.0, 0.0], [0.0, 0.0]])
    excited = np.array([[0.0, 0.0], [0.0, 1.0]])

    alpha_weights, beta_weights = compute_carryover_weights(
        ("10", "01"), ("10", "01"), np.stack([ground, excited]), cutoff=0.5
    )

    assert alpha_weights == {"10": 1.0, "01": 1.0}
    assert beta_weights == {"10": 1.0, "01": 1.0}


@pytest.mark.parametrize(
    "rank, expected",
    [
        (1, ["0110", "0101", "1010", "1001"]),
        (2, ["0110", "0101", "1010", "1001", "0011"]),
    ],
)
def test_string_hops_move_up_to_rank_electrons(rank, expected):
    assert enumerate_string_hops("1100", rank) == expected


def _hartree_fock_only_solver(extension, **config):
    """H4 sampled on its reference determinant alone, closed-shell, solving the
    two lowest singlets and the lowest triplet."""
    return _solver(
        4,
        2,
        2,
        n_batches=1,
        n_recovery_iterations=1,
        states={1: 2, 3: 1},
        lambda_penalty=1.0,
        extension=extension,
        **config,
    )


def test_double_hops_from_one_determinant_recover_every_fci_root():
    """Sampling only the reference leaves one determinant; moving up to two
    electrons in each sector reaches all six strings, so the extended subspace is
    the whole space and every requested root is exact."""
    one_body, two_body, n_orb, constant = _h4_integrals()
    states = {1: 2, 3: 1}
    expected = fci_roots_by_multiplicity(one_body, two_body, 2, 2, constant)

    result = _hartree_fock_only_solver("doubles").solve(
        {"11001100": 1.0}, one_body, two_body, constant=constant
    )

    assert result.amplitudes.size == 36
    assert_roots_match(
        result.states, expected, states, energy=attrgetter("penalised_energy")
    )


def test_a_subspace_smaller_than_the_requested_roots_returns_those_it_holds():
    """A sampled subspace that shrinks below the root count mid-run reports what
    it holds rather than aborting the run."""
    one_body, two_body, _, constant = _h4_integrals()

    result = _hartree_fock_only_solver(None).solve(
        {"11001100": 1.0}, one_body, two_body, constant=constant
    )

    assert result.amplitudes.size == 1
    assert {state.multiplicity for state in result.states} == {1, 3}
    assert all(state.index == 0 for state in result.states)


def test_single_hops_extend_less_than_double_hops():
    one_body, two_body, _, constant = _h4_integrals()

    result = _hartree_fock_only_solver("singles").solve(
        {"11001100": 1.0}, one_body, two_body, constant=constant
    )

    assert (len(result.strings_alpha), len(result.strings_beta)) == (5, 5)


def test_the_extension_keeps_max_dim_as_a_hard_cap():
    one_body, two_body, _, constant = _h4_integrals()

    result = _hartree_fock_only_solver("doubles", max_dim=3).solve(
        {"11001100": 1.0}, one_body, two_body, constant=constant
    )

    assert result.amplitudes.shape == (3, 3)
    assert "1100" in result.strings_alpha


def test_the_extension_never_raises_an_energy():
    """The recovered strings stay in the extended subspace, so no state can rise."""
    one_body, two_body, n_orb, constant = _h4_integrals()
    probs = uniform_full_space_probs(n_orb, 2, 2)

    def solve(extension):
        return _hartree_fock_only_solver(extension, batch_size=4).solve(
            probs, one_body, two_body, constant=constant
        )

    raw, extended = solve(None), solve("singles")

    assert set(raw.strings_alpha) <= set(extended.strings_alpha)
    for before, after in zip(raw.states, extended.states):
        assert after.penalised_energy <= before.penalised_energy + 1e-12


def test_carryover_weights_treat_one_stacked_state_as_that_state():
    amplitudes = np.array([[0.8, 0.0], [0.0, 0.6]])
    strings = (("10", "01"), ("10", "01"))

    assert compute_carryover_weights(
        *strings, amplitudes[np.newaxis], cutoff=0.5
    ) == compute_carryover_weights(*strings, amplitudes, cutoff=0.5)
    assert compute_carryover_weights(*strings, np.zeros((2, 2, 2)), cutoff=0.5) == (
        {},
        {},
    )


def test_batches_are_ranked_on_the_sum_over_states(mocker):
    """A batch with the lowest ground state but a poor excited state loses to one
    better for both together, so every state comes from one subspace."""
    solver = _solver(2, 1, 1, n_recovery_iterations=1, states={1: 2}, extension=None)

    def result(energies):
        return (
            SQDResult(
                states=tuple(
                    SQDState(1, index, energy, energy, 0.0, np.array([[1.0]]))
                    for index, energy in enumerate(energies)
                ),
                strings_alpha=("10",),
                strings_beta=("10",),
            ),
            np.zeros((2, 2)),
        )

    ground_only, balanced = result((-2.0, 3.0)), result((-1.0, 0.0))
    mocker.patch.object(solver, "_draw_batches", return_value=[(), ()])
    mocker.patch.object(solver, "_diagonalize", side_effect=[ground_only, balanced])

    best = solver.solve({"1010": 1.0}, np.zeros((2, 2)), np.zeros((2, 2, 2, 2)))

    assert [state.penalised_energy for state in best.states] == [-1.0, 0.0]


def _rdms_from(result, n_orb):
    """Both RDM paths off one solve, asserted to agree so every assertion below
    constrains the PySCF layout as well as the definitions."""
    fast = compute_spatial_rdms(
        result.strings_alpha, result.strings_beta, result.amplitudes, n_orb
    )
    exact = _spatial_rdms_exact(
        result.strings_alpha, result.strings_beta, result.amplitudes, n_orb
    )
    for from_pyscf, from_definition in zip(fast, exact):
        np.testing.assert_allclose(from_pyscf, from_definition, atol=1e-10)
    return fast


def test_solver_reproduces_fci_energy_and_rdm1_when_subspace_is_complete():
    one_body, two_body, n_orb, constant = _h2_integrals()
    solver = _solver(
        n_orb,
        1,
        1,
        n_batches=4,
        batch_size=256,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )
    result = solver.solve(
        uniform_full_space_probs(n_orb, 1, 1), one_body, two_body, constant=constant
    )
    rdm1, _, _, _ = _rdms_from(result, n_orb)

    _, civec = fci.direct_spin1.kernel(one_body, two_body, n_orb, (1, 1))
    expected = fci.direct_spin1.make_rdm1(civec, n_orb, (1, 1))

    assert result.energy == pytest.approx(
        dense_fci_energy(one_body, two_body, 1, 1, constant), abs=1e-8
    )
    assert np.trace(rdm1) == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(rdm1, expected, atol=1e-9)


def test_spatial_rdm12_and_energy_match_pyscf_fci_beyond_two_orbitals():
    """Both RDMs, and the energy they reconstruct, on a 4-orbital active
    space. A sign error in the two-body contraction corrupts rdm2 and the
    reconstructed energy even where it happens to leave rdm1 alone, and a
    2-orbital case cannot exercise that path at all.

    Also pins rdm2's ``rspq`` and ``qpsr`` invariances, which
    ``build_rotation_energy_gradient_fn`` needs to collapse the two-electron
    derivative into one Fock matrix. The last assertion keeps them non-vacuous.
    """
    one_body, two_body, n_orb, constant = _h4_integrals()
    n_alpha = n_beta = 2
    solver = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_batches=8,
        batch_size=4096,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )
    result = solver.solve(
        uniform_full_space_probs(n_orb, n_alpha, n_beta),
        one_body,
        two_body,
        constant=constant,
    )
    rdm1, rdm2, _, _ = _rdms_from(result, n_orb)

    _, civec = fci.direct_spin1.kernel(one_body, two_body, n_orb, (n_alpha, n_beta))
    expected_rdm1, expected_rdm2 = fci.direct_spin1.make_rdm12(
        civec, n_orb, (n_alpha, n_beta)
    )

    np.testing.assert_allclose(rdm1, expected_rdm1, atol=1e-9)
    np.testing.assert_allclose(rdm2, expected_rdm2, atol=1e-9)
    np.testing.assert_allclose(rdm1, rdm1.T, atol=1e-10)

    np.testing.assert_allclose(rdm2, rdm2.transpose(2, 3, 0, 1), atol=1e-12)
    np.testing.assert_allclose(rdm2, rdm2.transpose(1, 0, 3, 2), atol=1e-12)
    assert not np.allclose(rdm2, rdm2.transpose(1, 0, 2, 3), atol=1e-8)

    energy_from_rdms = (
        np.sum(one_body * rdm1)
        + 0.5 * np.einsum("pqrs,pqrs->", two_body, rdm2)
        + constant
    )
    assert energy_from_rdms == pytest.approx(result.energy, abs=1e-8)


def test_spatial_spin_rdm1s_match_pyscf_for_a_polarized_sector():
    """The per-spin halves are why this returns a 4-tuple, and a balanced sector
    cannot test them: there ``alpha == beta == rdm1 / 2``, so a swapped or
    spin-traced return would pass. Use a polarized sector, where PySCF's
    ``make_rdm1s`` gives two different matrices."""
    one_body, two_body, n_orb, constant = _h4_integrals()
    n_alpha, n_beta = 3, 1
    solver = _solver(
        n_orb,
        n_alpha,
        n_beta,
        n_batches=8,
        batch_size=4096,
        n_recovery_iterations=1,
        lambda_penalty=0.0,
        rng=np.random.default_rng(0),
    )
    result = solver.solve(
        uniform_full_space_probs(n_orb, n_alpha, n_beta),
        one_body,
        two_body,
        constant=constant,
    )
    rdm1, _, rdm1_alpha, rdm1_beta = _rdms_from(result, n_orb)

    _, civec = fci.direct_spin1.kernel(one_body, two_body, n_orb, (n_alpha, n_beta))
    expected_alpha, expected_beta = fci.direct_spin1.make_rdm1s(
        civec, n_orb, (n_alpha, n_beta)
    )

    assert not np.allclose(expected_alpha, expected_beta), "sector must be polarized"
    np.testing.assert_allclose(rdm1_alpha, expected_alpha, atol=1e-9)
    np.testing.assert_allclose(rdm1_beta, expected_beta, atol=1e-9)
    np.testing.assert_allclose(rdm1_alpha + rdm1_beta, rdm1, atol=1e-12)
    # The traces are electron counts, exact to machine precision.
    assert np.trace(rdm1_alpha) == pytest.approx(n_alpha, abs=1e-12)
    assert np.trace(rdm1_beta) == pytest.approx(n_beta, abs=1e-12)


def _pyscf_rdms(strings_alpha, strings_beta, amplitudes, n_orb):
    """``(rdm1, rdm2, rdm1_alpha, rdm1_beta)`` from PySCF's separate 1- and
    2-RDM passes."""
    nelec = (strings_alpha[0].count("1"), strings_beta[0].count("1"))
    civec = to_sci_vector(strings_alpha, strings_beta, amplitudes)
    rdm1_alpha, rdm1_beta = selected_ci.make_rdm1s(civec, n_orb, nelec)
    rdm2 = selected_ci.make_rdm2(civec, n_orb, nelec)
    return rdm1_alpha + rdm1_beta, rdm2, rdm1_alpha, rdm1_beta


def _random_sector_state(n_orb, n_alpha, n_beta, seed):
    """A random state over a strict subset of each sector's strings, ordered for
    PySCF addressing, so the pair search sees every excitation rank and misses."""
    rng = np.random.default_rng(seed)

    def sector(n_electrons):
        strings = list(enumerate_sector_strings(n_orb, n_electrons))
        if len(strings) > 2:
            strings = list(rng.choice(strings, len(strings) - 1, replace=False))
        return tuple(sorted(strings, key=ci_string_to_int))

    strings_alpha, strings_beta = sector(n_alpha), sector(n_beta)
    amplitudes = rng.normal(size=(len(strings_alpha), len(strings_beta)))
    return strings_alpha, strings_beta, amplitudes / np.linalg.norm(amplitudes)


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta",
    [(2, 1, 1), (4, 2, 2), (4, 3, 1), (5, 2, 3), (4, 3, 0), (3, 0, 2)],
)
def test_spatial_rdms_exact_matches_pyscf(n_orb, n_alpha, n_beta):
    """Accumulating straight into the spatial blocks must reproduce PySCF's
    contractions to rounding."""
    state = _random_sector_state(n_orb, n_alpha, n_beta, seed=n_orb + 7 * n_alpha)

    for got, want in zip(
        _spatial_rdms_exact(*state, n_orb), _pyscf_rdms(*state, n_orb)
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "n_orb, n_alpha, n_beta",
    [(2, 1, 1), (4, 2, 2), (4, 3, 1), (5, 2, 3), (4, 3, 0), (3, 0, 2)],
)
def test_one_pyscf_pass_gives_the_separate_1_and_2_rdm_passes(n_orb, n_alpha, n_beta):
    state = _random_sector_state(n_orb, n_alpha, n_beta, seed=n_orb + 7 * n_alpha)

    for got, want in zip(
        compute_spatial_rdms(*state, n_orb), _pyscf_rdms(*state, n_orb)
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)


@pytest.mark.parametrize("wide", [False, True])
def test_spatial_rdm1_is_the_full_reconstructions_without_the_2_rdm(
    mocker, monkeypatch, wide
):
    state = _random_sector_state(5, 3, 2, seed=2)
    expected = _pyscf_rdms(*state, 5)[0]
    if wide:
        monkeypatch.setattr(sqd_module, "_MAX_PYSCF_ORBITALS", 1)
    pair_pass = mocker.spy(sqd_module.selected_ci, "make_rdm2s")

    np.testing.assert_allclose(
        compute_spatial_rdm1(*state, 5), expected, rtol=0, atol=1e-12
    )
    pair_pass.assert_not_called()


@pytest.mark.parametrize("block_rows", [1, 5])
def test_spatial_rdms_exact_is_independent_of_the_row_block(monkeypatch, block_rows):
    """The pair search runs in row blocks, which must not drop the pairs that
    straddle a block boundary."""
    state = _random_sector_state(4, 2, 2, seed=3)
    expected = _spatial_rdms_exact(*state, 4)

    monkeypatch.setattr(sqd_module, "_PAIR_BLOCK_ROWS", block_rows)

    for got, want in zip(_spatial_rdms_exact(*state, 4), expected):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("terms_per_pass", [1, 7])
def test_spatial_rdms_exact_is_independent_of_the_term_budget(
    monkeypatch, terms_per_pass
):
    """Spectator terms accumulate in passes, which must not drop or repeat any."""
    state = _random_sector_state(5, 3, 2, seed=5)
    expected = _spatial_rdms_exact(*state, 5)

    monkeypatch.setattr(sqd_module, "_RDM_TERMS_PER_PASS", terms_per_pass)

    for got, want in zip(_spatial_rdms_exact(*state, 5), expected):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_wide_fragments_reconstruct_rdms_off_the_exact_path(mocker, monkeypatch):
    """Past PySCF's 64-bit CI strings the reconstruction must switch kernels and
    still give PySCF's answer."""
    state = _random_sector_state(4, 3, 1, seed=11)
    expected = compute_spatial_rdms(*state, 4)

    monkeypatch.setattr(sqd_module, "_MAX_PYSCF_ORBITALS", 1)
    exact = mocker.spy(sqd_module, "_spatial_rdms_exact")
    pyscf_rdm2 = mocker.spy(sqd_module.selected_ci, "make_rdm2s")
    wide = compute_spatial_rdms(*state, 4)

    exact.assert_called_once()
    pyscf_rdm2.assert_not_called()
    for got, want in zip(wide, expected):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
