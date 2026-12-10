# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Excited-state bookkeeping of a LASSQD run: the final subspace, state
tracking, the warnings about unresolved states and the state exports."""

import itertools
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import replace
from warnings import warn

import numpy as np

from divi._warnings import find_outside_divi_stacklevel

from ._config import StateAveragedOrbitalUpdate, rekey_weights_by_root
from ._integrals import AOIntegrals
from ._orbital_solvers import OrbitalSolution
from ._sqd import (
    SQDConfig,
    SQDResult,
    _validate_states,
    compute_carryover_weights,
    default_states,
    enumerate_electron_changes,
    full_space_size,
    select_sector_strings,
    spin_square_of,
)
from ._state import (
    ElectronicState,
    FragmentSpec,
    StateTransition,
    StateWavefunction,
    _core_orbital_count,
    _OrbitalRound,
    _SampledSubspace,
)
from ._subspace import (
    compute_state_transitions,
    compute_subspace_nevpt2,
    iterate_subspace_roots,
    solve_subspace_states_at,
    solve_subspace_wavefunctions,
    track_states,
)

#: ``<S^2>`` deviation from a state's target above which it is reported unresolved.
_SPIN_SQUARE_TOL = 1e-3

#: Energy gap (Ha) between same-multiplicity roots reported as near-degenerate.
_DEGENERACY_TOL = 1e-6

#: Gap (Ha) under which an unrequested root counts as degenerate with the last
#: requested one, above the split the starting-orbital nudge can give a pair.
_SPLIT_SET_TOL = 1e-4

#: Charge-transfer weight of the lowest state above which a second electron
#: hop between two fragments is suggested.
_HOP_HINT_WEIGHT = 1e-3


def _is_off_spin(multiplicity: int, spin_square: float) -> bool:
    return abs(spin_square - spin_square_of(multiplicity)) > _SPIN_SQUARE_TOL


def _state_warnings(
    states: Sequence[ElectronicState], track_order: bool = True
) -> Iterator[tuple[Hashable, str]]:
    """``(key, message)`` for each state the subspace leaves off-spin and,
    when labels follow states across rounds, each near-degenerate pair."""
    for state in states:
        if _is_off_spin(state.multiplicity, state.spin_square):
            yield (
                ("off-spin", state.multiplicity, state.index),
                f"State ({state.multiplicity}, {state.index}) has <S^2> = "
                f"{state.spin_square:.4f}, not "
                f"{spin_square_of(state.multiplicity):.4f}, so the subspace does "
                "not resolve it as that spin. Raise lambda_penalty or the "
                "sampling budget (batch_size, n_recovery_iterations).",
            )
    if not track_order:
        return
    for lower, upper in itertools.pairwise(
        sorted(states, key=lambda state: (state.multiplicity, state.energy))
    ):
        gap = abs(upper.energy - lower.energy)
        if lower.multiplicity == upper.multiplicity and gap < _DEGENERACY_TOL:
            first, second = sorted((lower.index, upper.index))
            yield (
                ("degenerate", lower.multiplicity, first, second),
                f"States ({lower.multiplicity}, {first}) and "
                f"({lower.multiplicity}, {second}) lie within {gap:.1e} Ha "
                "of each other, so their order can swap between rounds.",
            )


def _in_energy_order(
    states: Sequence[ElectronicState],
) -> tuple[ElectronicState, ...]:
    """Ascending in energy; states within ``_DEGENERACY_TOL`` of each other keep
    root order, so float noise cannot reorder them."""
    groups: list[list[ElectronicState]] = []
    for state in sorted(states, key=lambda state: state.energy):
        if groups and state.energy - groups[-1][0].energy < _DEGENERACY_TOL:
            groups[-1].append(state)
        else:
            groups.append([state])
    return tuple(state for group in groups for state in sorted(group))


class _ExcitedStates:
    """The requested states' subspace and everything derived from it.

    ``final_subspace`` is the last completed round's SQD subspace at its final
    orbitals, ``None`` until a round with ``SQDConfig.states`` completes.
    """

    def __init__(
        self,
        mol,
        sqd: SQDConfig,
        spin: int,
        ao_integrals: Callable[[], AOIntegrals],
        warn_once: Callable[[Hashable, str], None],
        rounds_completed: Callable[[], bool],
    ):
        self._mol = mol
        self._sqd = sqd
        self._spin = spin
        self._ao_integrals = ao_integrals
        self._warn_once = warn_once
        self._rounds_completed = rounds_completed
        self.final_subspace: _SampledSubspace | None = None
        self.across_fragments = False

    def reset(self) -> None:
        self.final_subspace = None

    def record_interaction(
        self,
        states: Sequence[ElectronicState],
        requested: Mapping[int, int],
        kept: int | None,
        incomplete: Mapping[int, tuple[int, int]],
    ) -> tuple[ElectronicState, ...]:
        """Take the round's states from the state interaction over two
        fragments, and return them in energy order.

        ``requested`` is ``SQDConfig.states``; ``kept`` is the multiplets kept
        per electron count when that leaves any out; ``incomplete`` the
        ``(held, full)`` determinant counts of each fragment whose model space
        misses some.
        """
        self.final_subspace = None
        for index, (held, full) in incomplete.items():
            hint = (
                ", or set SQDConfig.extension to add the determinants it misses"
                if self._sqd.extension is None
                else ""
            )
            self._warn_once(
                ("incomplete subspace", f"fragment_{index}"),
                f"fragment_{index}'s states for the interaction span {held} of "
                f"{full} determinants. They grow from its ground-state samples, "
                "so the states can come out too high, the lowest included. Raise "
                f"the sampling budget (the backend's shots, batch_size){hint}.",
            )
        if kept is not None:
            reason = (
                f"SQDConfig.fragment_roots={kept} leaves out each fragment's "
                "higher multiplets"
                if self._sqd.fragment_roots is not None
                else "To stay within its product-state budget, the state "
                f"interaction keeps each fragment's {kept} lowest multiplets per "
                "electron count"
            )
            self._warn_once(
                "fewer fragment multiplets",
                f"{reason}, which can raise the states, the lowest included. "
                "Raise SQDConfig.fragment_roots to keep more.",
            )
        lowest = min(states, key=lambda state: state.energy, default=None)
        if (
            lowest is not None
            and self._sqd.fragment_hops == 1
            and (lowest.charge_transfer or 0.0) > _HOP_HINT_WEIGHT
        ):
            self._warn_once(
                "two hops",
                f"State ({lowest.multiplicity}, {lowest.index}) has a "
                f"charge-transfer weight of {lowest.charge_transfer:.3f}, so "
                "moving two electrons between the fragments may matter, which "
                "one hop leaves out. Try SQDConfig.fragment_hops=2.",
            )
        resolved = Counter(state.multiplicity for state in states)
        for multiplicity, n_roots in requested.items():
            if resolved[multiplicity] < n_roots:
                self._warn_once(
                    ("unresolved", "state interaction", multiplicity),
                    f"The state interaction resolves {resolved[multiplicity]} of "
                    f"the {n_roots} requested states of multiplicity "
                    f"{multiplicity}. Raise SQDConfig.fragment_roots or the "
                    "sampling budget.",
                )
        for key, message in _state_warnings(states, track_order=False):
            self._warn_once(key, message)
        return _in_energy_order(states)

    def record_round(
        self,
        ao: AOIntegrals,
        n_core: int,
        states: Mapping[int, int],
        result: SQDResult,
        spec: FragmentSpec,
        solution: OrbitalSolution,
        relaxed_states: Sequence[ElectronicState] | None,
        in_sampled_basis: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[ElectronicState, ...]:
        """Make the round's subspace the final one, following each state's
        label from the previous round's, and return its states in energy
        order."""
        # A state-averaged solve returns its orbitals in the sampled basis.
        final_subspace = _SampledSubspace(
            (
                in_sampled_basis(solution.mo_coeff)
                if relaxed_states is None
                else solution.mo_coeff
            ),
            (result.strings_alpha, result.strings_beta),
            states,
            self._sqd.lambda_penalty,
        )
        if self.final_subspace is not None:
            final_subspace = replace(
                final_subspace,
                labels=track_states(ao, self.final_subspace, final_subspace, n_core),
            )
        labels = final_subspace.labels
        if relaxed_states is None:
            relaxed_states = solve_subspace_states_at(ao, final_subspace, n_core)
        else:
            relaxed_states = tuple(
                replace(
                    state,
                    index=labels.get((state.multiplicity, state.index), state.index),
                )
                for state in relaxed_states
            )
        self.final_subspace = final_subspace
        return self._resolved_states("fragment_0", result, spec, relaxed_states, states)

    def follow_swapped_states(
        self,
        orbital_update: StateAveragedOrbitalUpdate,
        orbital_round: _OrbitalRound,
        solution: OrbitalSolution,
        relaxed_states: tuple[ElectronicState, ...] | None,
        round_number: int,
    ) -> tuple[OrbitalSolution, tuple[ElectronicState, ...] | None]:
        """Re-solve once if the tracked states swapped during the
        state-averaged solve, so the rank-based weights follow them.

        Warns:
            UserWarning: If they swap again in the re-solve.
        """
        subspace = orbital_round.subspace
        if subspace is None or self.final_subspace is None:
            return solution, relaxed_states
        weights = orbital_update._weights_for(subspace.states)
        used = subspace.labels
        for attempt in range(2):
            landed = track_states(
                orbital_round.ao,
                self.final_subspace,
                replace(subspace, mo_coeff=solution.mo_coeff),
                orbital_round.n_core,
            )
            if rekey_weights_by_root(weights, landed) == rekey_weights_by_root(
                weights, used
            ):
                return solution, relaxed_states
            if attempt:
                self._warn_once(
                    ("weights not followed", round_number),
                    f"Round {round_number}'s requested states swapped order "
                    "during the state-averaged solve, twice, so its weights may "
                    "sit on the other states.",
                )
                return solution, relaxed_states
            used = landed
            solution, relaxed_states = orbital_update._solve(
                replace(
                    orbital_round,
                    subspace=replace(
                        subspace, mo_coeff=solution.mo_coeff, labels=landed
                    ),
                )
            )
        return solution, relaxed_states

    def _resolved_states(
        self,
        program_id: str,
        result: SQDResult,
        spec: FragmentSpec,
        states: Sequence[ElectronicState],
        requested: Mapping[int, int],
    ) -> tuple[ElectronicState, ...]:
        """``states``, the subspace's eigenstates at the round's orbitals, in
        energy order, warning about any of the ``requested`` roots per
        multiplicity the subspace does not resolve."""
        excited = requested != default_states(spec.n_alpha, spec.n_beta)
        full_size = full_space_size(spec.n_orbitals, spec.n_alpha, spec.n_beta)
        if excited and result.amplitudes.size < full_size:
            hint = (
                " Set SQDConfig.extension to add the determinants it misses."
                if self._sqd.extension is None
                else ""
            )
            self._warn_once(
                ("incomplete subspace", program_id),
                f"{program_id}'s subspace holds {result.amplitudes.size} of "
                f"{full_size} determinants. The circuit samples the ground "
                "state, so excited states can come out too high in an "
                f"incomplete subspace.{hint}",
            )

        resolved = Counter(state.multiplicity for state in states)
        for multiplicity, n_roots in requested.items():
            if resolved[multiplicity] < n_roots:
                self._warn_once(
                    ("unresolved", program_id, multiplicity),
                    f"{program_id}'s subspace resolves {resolved[multiplicity]} of "
                    f"the {n_roots} requested states of multiplicity "
                    f"{multiplicity}. Raise the sampling budget (batch_size, "
                    "n_recovery_iterations) or set SQDConfig.extension.",
                )
        for key, message in _state_warnings(states):
            self._warn_once(key, message)
        return _in_energy_order(states)

    def warn_if_a_degenerate_set_is_split(
        self,
        ao: AOIntegrals,
        mo_coeff: np.ndarray,
        n_core: int,
        result: SQDResult,
        requested: Mapping[int, int],
    ) -> None:
        """Warn for each multiplicity whose last requested root is degenerate
        with the next, unrequested one, solved at ``mo_coeff``."""
        probe = {
            multiplicity: n_roots + 1
            for multiplicity, n_roots in requested.items()
            if n_roots < result.amplitudes.size
        }
        solved = solve_subspace_states_at(
            ao,
            _SampledSubspace(
                mo_coeff,
                (result.strings_alpha, result.strings_beta),
                probe,
                self._sqd.lambda_penalty,
            ),
            n_core,
        )
        for multiplicity, n_roots in requested.items():
            roots = [state for state in solved if state.multiplicity == multiplicity]
            if len(roots) <= n_roots:
                continue
            last, unrequested = roots[n_roots - 1], roots[n_roots]
            gap = unrequested.energy - last.energy
            if (
                not _is_off_spin(multiplicity, unrequested.spin_square)
                and gap < _SPLIT_SET_TOL
            ):
                warn(
                    f"State ({multiplicity}, {n_roots - 1}) lies within "
                    f"{abs(gap):.1e} Ha of ({multiplicity}, {n_roots}), which "
                    "SQDConfig.states does not request, so it may split a "
                    "near-degenerate set: the state reported can be any member, "
                    "and state averaging over part of the set can break its "
                    f"symmetry. Request {multiplicity}: {n_roots + 1} or more.",
                    UserWarning,
                    stacklevel=find_outside_divi_stacklevel(),
                )

    def state_wavefunctions(self) -> dict[tuple[int, int], StateWavefunction]:
        """Each requested state's wave function, keyed ``(multiplicity,
        index)`` in energy order."""
        return {
            (wavefunction.state.multiplicity, wavefunction.state.index): wavefunction
            for wavefunction in self.wavefunctions_in_energy_order(
                "state_wavefunctions"
            )
        }

    def wavefunctions_in_energy_order(self, name: str) -> tuple[StateWavefunction, ...]:
        """The final wave functions for the method ``name``, ordered as
        ``LASSQD.electronic_states``."""
        wavefunctions = self._final_wavefunctions(name)
        by_state = {wavefunction.state: wavefunction for wavefunction in wavefunctions}
        return tuple(
            by_state[state]
            for state in _in_energy_order(
                [wavefunction.state for wavefunction in wavefunctions]
            )
        )

    def transition_properties(
        self,
    ) -> dict[tuple[tuple[int, int], tuple[int, int]], StateTransition]:
        """The one-electron transition between every pair of requested states
        of one multiplicity, keyed ``(initial, final)`` labels."""
        return {
            (
                (transition.initial.multiplicity, transition.initial.index),
                (transition.final.multiplicity, transition.final.index),
            ): transition
            for transition in compute_state_transitions(
                self._mol,
                list(self.wavefunctions_in_energy_order("transition_properties")),
            )
        }

    def nevpt2(self) -> dict[tuple[int, int], float]:
        """Each requested state's NEVPT2 correction, keyed ``(multiplicity,
        index)`` in uncorrected energy order."""
        subspace, n_core = self._final_subspace_and_core("nevpt2")
        corrections = dict(
            compute_subspace_nevpt2(self._ao_integrals(), subspace, n_core)
        )
        return {
            (state.multiplicity, state.index): corrections[state]
            for state in _in_energy_order(list(corrections))
        }

    def spin_flip_states(
        self, states: Mapping[int, int]
    ) -> dict[tuple[int, int], ElectronicState]:
        """``states`` in the sector one alpha electron lower, by flipped strings."""
        subspace, n_core = self._final_subspace_and_core("spin_flip_states")
        strings_alpha, strings_beta = subspace.strings
        n_orb = len(strings_alpha[0])
        n_alpha = strings_alpha[0].count("1") - 1
        n_beta = strings_beta[0].count("1") + 1
        if n_alpha < 0 or n_beta > n_orb:
            raise ValueError(
                "spin_flip_states needs an alpha electron to move to an empty "
                "beta orbital."
            )
        _validate_states(states, n_orb, n_alpha, n_beta, self._sqd.lambda_penalty)
        alpha_weights, beta_weights = compute_carryover_weights(
            strings_alpha,
            strings_beta,
            np.stack(
                [
                    amplitudes
                    for _, amplitudes in iterate_subspace_roots(
                        self._ao_integrals(), subspace, n_core
                    )
                ]
            ),
            self._sqd.resolved_extension_cutoff,
        )
        flipped_alpha = enumerate_electron_changes(alpha_weights, remove=True)
        flipped_beta = enumerate_electron_changes(beta_weights, remove=False)
        if n_alpha == n_beta:
            flipped_alpha = flipped_beta = (*flipped_alpha, *flipped_beta)
        max_alpha, max_beta = self._sqd.resolved_max_dim
        flipped = _SampledSubspace(
            subspace.mo_coeff,
            (
                select_sector_strings(flipped_alpha, n_alpha, max_alpha),
                select_sector_strings(flipped_beta, n_beta, max_beta),
            ),
            dict(states),
            self._sqd.lambda_penalty,
        )
        solved = solve_subspace_states_at(self._ao_integrals(), flipped, n_core)
        return {
            (state.multiplicity, state.index): state
            for state in _in_energy_order(solved)
        }

    def _final_subspace_and_core(self, name: str) -> tuple[_SampledSubspace, int]:
        """The last completed round's subspace and frozen-core count, for the
        method ``name``."""
        if self.across_fragments:
            raise RuntimeError(
                f"{name} needs the states of a single fragment; states across two "
                "fragments give only their energies, in electronic_states."
            )
        subspace = self.final_subspace
        if subspace is None:
            example = f"SQDConfig(states={{{self._spin + 1}: 2}})"
            remedy = (
                f"; this run requested none. Set them, e.g. {example}, and run again."
                if self._rounds_completed()
                else f". Request the states, e.g. {example}, and call run() first."
            )
            raise RuntimeError(
                f"{name} needs a completed LASSQD round with SQDConfig.states "
                f"set{remedy}"
            )
        strings_alpha, strings_beta = subspace.strings
        n_core = _core_orbital_count(
            self._mol.nelectron,
            strings_alpha[0].count("1") + strings_beta[0].count("1"),
        )
        return subspace, n_core

    def _final_wavefunctions(self, name: str) -> tuple[StateWavefunction, ...]:
        """The last completed round's requested states at its final orbitals,
        for the method ``name``."""
        subspace, n_core = self._final_subspace_and_core(name)
        return solve_subspace_wavefunctions(self._ao_integrals(), subspace, n_core)
