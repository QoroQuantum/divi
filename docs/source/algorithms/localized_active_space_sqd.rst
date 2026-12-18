Localised Active-Space SQD (LASSQD)
====================================

:class:`~divi.qprog.ensembles.lassqd.LASSQD` estimates the ground-state energy, and
optionally low-lying excited states (:ref:`lassqd-excited-states`), of a
molecule whose active space is too large for one circuit. It first partitions
the active space. Each macro-cycle then:

1. prepares each fragment's LUCJ circuit classically from CCSD, without
   optimisation by default
   (:class:`~divi.qprog.ensembles.lassqd.LinearMethodPreparation` optionally refines
   it);
2. samples each final circuit once on a quantum backend;
3. recovers fragment states with sample-based quantum diagonalisation (SQD);
4. reassembles the fragment reduced density matrices (RDMs); and
5. re-optimises the molecular orbitals against the active-space RDM.

The cycle repeats until the total energy converges.

LASSQD requires the ``chem`` extra: ``pip install qoro-divi[chem]``. Build its
input with :meth:`~divi.qprog.problems.MolecularProblem.from_molecule`, passed
a PySCF ``gto.Mole`` or restricted mean-field object. Unlike
:class:`~divi.qprog.algorithms.VQE`, LASSQD also takes open-shell molecules.

:class:`~divi.qprog.ensembles.lassqd.LASSQD` subclasses
:class:`~divi.qprog.ensembles.ProgramEnsemble`; multi-round execution, progress
reporting and circuit batching are in
:doc:`../execution_workflows/program_ensembles`.

A Single Fragment
-----------------

With the whole active space in one fragment, the reassembled RDM is the
fragment's own. The calculation is then selected configuration interaction in
the sampled subspace of the active space, with the orbitals re-optimised as in
CASSCF;
:class:`~divi.qprog.ensembles.lassqd.FixedOrbitals` keeps the orbitals fixed, as
in CASCI.

.. dashboard-example: lassqd-ground-state

.. code-block:: python

   from pyscf import gto
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles.lassqd import LASSQD
   from divi.qprog.ensembles.lassqd import FragmentationConfig, FragmentSpec, SQDConfig
   from divi.qprog.problems import MolecularProblem

   mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)

   ensemble = LASSQD(
       MolecularProblem.from_molecule(mol),
       fragmentation=FragmentationConfig(
           active_spaces=[FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1)],
       ),
       sqd=SQDConfig(n_batches=4, batch_size=128, n_recovery_iterations=1),
       seed=0,
       backend=MaestroSimulator(shots=500),
   )
   print(type(ensemble.preparation).__name__)  # the default, CCSDPreparation
   ensemble.run(max_rounds=2)
   print(f"Energy: {ensemble.energy:.6f} Ha")

The examples on this page use smaller
:class:`~divi.qprog.ensembles.lassqd.SQDConfig` budgets than its defaults, so
each round diagonalises fewer and smaller subspaces.

LUCJ, CCSD and VQE Preparation
--------------------------------

:class:`~divi.qprog.ensembles.lassqd.CCSDPreparation`, the default, seeds a
LUCJ operator from each fragment's CCSD amplitudes and samples it as it is.
:class:`~divi.qprog.ensembles.lassqd.LinearMethodPreparation` first refines it
with ffsim's linear method, which needs the fragment's exact statevector and so
suits only small fragments.

:class:`~divi.qprog.ensembles.lassqd.VQEPreparation` instead runs a Divi ansatz
in a quantum optimisation loop. ``backend`` runs the loop and
``sampling_backend`` can run the separate final SQD sample:

.. skip: next

.. code-block:: python

   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import UCCSDAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.ensembles.lassqd import VQEPreparation

   ensemble = LASSQD(
       ...,
       preparation=VQEPreparation(
           ScipyOptimizer(ScipyMethod.COBYLA), ansatz=UCCSDAnsatz()
       ),
       backend=MaestroSimulator(shots=500),
       sampling_backend=MaestroSimulator(force_sampling=True, shots=4000),
   )
   ensemble.run(max_rounds=2)

Without ``sampling_backend``, both use ``backend``.

Explicit Fragment Specification
--------------------------------

A :class:`~divi.qprog.ensembles.lassqd.FragmentSpec` names one fragment: its
molecular orbitals, occupied first, and its alpha and beta electron counts. Pass
known splits through ``active_spaces``. For the four-orbital H4 tutorial:

.. code-block:: python

   from divi.qprog.ensembles.lassqd import FragmentationConfig, FragmentSpec

   fragmentation = FragmentationConfig(
       active_spaces=[
           FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1),
           FragmentSpec(orbitals=(2, 3), n_alpha=1, n_beta=1),
       ],
   )

Automatic Fragmentation
------------------------

:class:`~divi.qprog.ensembles.lassqd.FragmentationConfig` can instead choose
the active orbitals (``n_active_orbitals`` around the HOMO-LUMO gap, or explicit
``active_orbitals``), localise them and split them into fragments by orbital
coupling or by atom (``fragment_atoms``). ``local_spins`` sets each atom-defined
fragment's spin but cannot move an electron between fragments; for a
broken-symmetry open-shell singlet, or to choose which fragment carries a
charge, use explicit :class:`~divi.qprog.ensembles.lassqd.FragmentSpec` entries.

.. code-block:: python

   from divi.qprog.ensembles.lassqd import FragmentationConfig

   fragmentation = FragmentationConfig(
       n_active_orbitals=4,
       max_orbitals_per_fragment=2,
   )

Open-Shell Molecules
--------------------

Radicals, ions and high-spin ground states take a closed-shell core: every
singly occupied orbital must be in the active space. Build the molecule with
``spin`` set; unrestricted mean fields are not supported. For a mostly singly
occupied active space, name it with ``active_orbitals``, since
``n_active_orbitals`` takes as many occupied orbitals as virtual ones.

A run samples the molecule's own ``S_z``.
:meth:`~divi.qprog.ensembles.lassqd.LASSQD.spin_flip_states` reaches the states
one alpha electron lower, so the singlets of triplet O2 come from the same
subspace as its ``M_S = 0`` triplet component:

.. skip: next

.. code-block:: python

   states = ensemble.spin_flip_states({1: 2, 3: 1})
   gap = states[(1, 0)].energy - states[(3, 0)].energy

``SQDConfig(spin_closure=True)`` completes open-shell spin states in the
subspace.

.. code-block:: python

   from pyscf import gto
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles.lassqd import LASSQD
   from divi.qprog.ensembles.lassqd import FragmentationConfig, FragmentSpec
   from divi.qprog.problems import MolecularProblem

   # NH2, a doublet: orbitals 0-3 doubly occupied, 4 singly occupied in ROHF.
   mol = gto.M(
       atom="N 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6", basis="sto-3g", spin=1, verbose=0
   )
   ensemble = LASSQD(
       MolecularProblem.from_molecule(mol),
       fragmentation=FragmentationConfig(
           active_spaces=[FragmentSpec(orbitals=(3, 4, 5), n_alpha=2, n_beta=1)],
       ),
       seed=0,
       backend=MaestroSimulator(shots=2000),
   )
   ensemble.run(max_rounds=3)
   print(ensemble.energy)

.. _lassqd-rounds-and-results:

Rounds Are Macro-Cycles
-------------------------

One round prepares and samples every fragment, runs SQD recovery, reassembles
the RDM and optimises the orbitals. ``run(max_rounds=N)`` caps macro-cycles;
``None`` runs until the energy and the orbital solve converge, at the
``energy_tol`` set on :class:`~divi.qprog.ensembles.lassqd.LASSQD`.

Read results from ``ensemble.energy`` (the latest total energy),
``ensemble.best_energy`` (the lowest over all rounds, since a later round can be
higher), ``ensemble.energy_history`` and ``ensemble.round_reports``, whose
``report.summary()`` renders one line per round. A ``stop_reason`` of
``COMPLETE`` means the energy stopped *changing*, not that it is accurate.
Lifecycle and cancellation are in
:doc:`../execution_workflows/program_ensembles`.

.. _lassqd-orbital-update:

Orbital Update
----------------

Each macro-cycle ends by re-optimising the orbitals against the reassembled
active-space RDM. ``orbital_update`` selects how:

- :class:`~divi.qprog.ensembles.lassqd.SecondOrderOrbitalUpdate` (default) uses
  PySCF's second-order CIAH solver.
- :class:`~divi.qprog.ensembles.lassqd.LBFGSOrbitalUpdate` uses SciPy's
  L-BFGS-B.
- :class:`~divi.qprog.ensembles.lassqd.FixedOrbitals` keeps the orbitals as they
  are, as in CASCI.
- :class:`~divi.qprog.ensembles.lassqd.StateAveragedOrbitalUpdate` relaxes the
  orbitals for a weighted average of the states ``SQDConfig.states`` requests,
  as state-averaged CASSCF does (:ref:`lassqd-excited-states`).

A solve that hits its iteration cap reports the round as not converged, which
blocks completion.

.. _lassqd-excited-states:

Excited States
----------------

``SQDConfig(states=...)`` solves for several eigenstates at once, keyed by spin
multiplicity ``2S + 1``. On one fragment all come from one subspace on the same
orbitals. A singlet–triplet gap:

.. dashboard-example: lassqd-excited-states

.. code-block:: python

   from pyscf import gto
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles.lassqd import LASSQD
   from divi.qprog.ensembles.lassqd import (
       FragmentationConfig,
       FragmentSpec,
       SQDConfig,
       StateAveragedOrbitalUpdate,
   )
   from divi.qprog.problems import MolecularProblem

   mol = gto.M(atom="H 0 0 0; H 0 0 1.5", basis="sto-3g", verbose=0)

   ensemble = LASSQD(
       MolecularProblem.from_molecule(mol),
       fragmentation=FragmentationConfig(
           active_spaces=[FragmentSpec(orbitals=(0, 1), n_alpha=1, n_beta=1)],
       ),
       sqd=SQDConfig(states={1: 2, 3: 1}),
       orbital_update=StateAveragedOrbitalUpdate(),
       seed=0,
       backend=MaestroSimulator(shots=2000),
   )
   ensemble.run(max_rounds=3)
   states = ensemble.electronic_states
   gap = states[(3, 0)].energy - states[(1, 0)].energy
   print(f"T1 - S0: {gap * 27.2114:.3f} eV")

- **Labels.** ``electronic_states`` maps ``(multiplicity, index)`` to an
  :class:`~divi.qprog.ensembles.lassqd.ElectronicState`, ordered by energy:
  S0 is ``(1, 0)``, S1 ``(1, 1)``, T1 ``(3, 0)``.
- **Orbitals.** Use
  :class:`~divi.qprog.ensembles.lassqd.StateAveragedOrbitalUpdate`, as above, or
  :class:`~divi.qprog.ensembles.lassqd.FixedOrbitals` to compare with CASCI. The
  other updates relax for the lowest state only and warn.
- **Coverage.** The circuit samples the ground state, so excited states rely on
  the default extension, ``"auto"`` (singles).
- **Fragments.** One fragment supports everything above. Two fragments are
  covered in :ref:`lassqd-states-across-fragments`; more are rejected.

.. _lassqd-states-across-fragments:

States Across Two Fragments
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A product of fragment states cannot describe an excitation that moves an
electron between fragments, or one shared by both. With two fragments,
``SQDConfig(states=...)`` instead mixes products, as LAS state interaction
(LASSI) does. Each fragment's SQD solve targets its lowest state. Each
fragment's spin multiplets are then found at its own electron count and one
electron more and fewer, in a determinant space grown from its samples. Finally
the products of the two fragments' multiplets are mixed by the whole
active-space Hamiltonian on the round's orbitals:

.. code-block:: python

   from pyscf import gto
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles.lassqd import LASSQD
   from divi.qprog.ensembles.lassqd import (
       FixedOrbitals,
       FragmentationConfig,
       SQDConfig,
   )
   from divi.qprog.problems import MolecularProblem

   # Two H2 molecules 3 Angstrom apart, one per fragment.
   mol = gto.M(
       atom="H 0 0 0; H 0 0 0.74; H 3 0 0; H 3 0 0.74", basis="sto-3g", verbose=0
   )

   dimer = LASSQD(
       MolecularProblem.from_molecule(mol),
       fragmentation=FragmentationConfig(
           n_active_orbitals=4, fragment_atoms=[(0, 1), (2, 3)]
       ),
       sqd=SQDConfig(states={1: 2, 3: 1}),
       orbital_update=FixedOrbitals(),
       seed=0,
       backend=MaestroSimulator(shots=2000),
   )
   dimer.run(max_rounds=1)
   for label, state in dimer.electronic_states.items():
       print(label, f"{state.energy:.6f}", f"CT {state.charge_transfer:.3f}")

- **Accuracy.** The states are variational within the products kept, and the
  workflow warns when a limit could raise them. ``SQDConfig.fragment_hops=2``
  also moves two electrons, which close contact can need, and
  ``SQDConfig.fragment_roots`` limits the multiplets kept per fragment.
- **Charge transfer.** Each state's ``charge_transfer`` is its weight on
  products with an electron moved between fragments.
- **Orbitals.** ``StateAveragedOrbitalUpdate`` is not supported, so excited
  states miss their orbital relaxation.
- **Results.** ``state_wavefunctions``, ``transition_properties`` and ``nevpt2``
  need a single fragment.
- **Cost.** The products are mixed densely, so fragments past 16384
  determinants are rejected.

Wave Functions and Transitions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each state's wave function, and the transitions between states, come from the
last completed round:

.. code-block:: python

   for label, wavefunction in ensemble.state_wavefunctions().items():
       print(label, wavefunction.leading_determinants(2))

   transition = ensemble.transition_properties()[((1, 0), (1, 1))]
   print(f"S0 -> S1: f = {transition.oscillator_strength:.3f}")

- **States.** :meth:`~divi.qprog.ensembles.lassqd.LASSQD.state_wavefunctions`
  returns a :class:`~divi.qprog.ensembles.lassqd.StateWavefunction` per state,
  with its CI amplitudes and RDMs.
- **Transitions.** :meth:`~divi.qprog.ensembles.lassqd.LASSQD.transition_properties`
  returns a :class:`~divi.qprog.ensembles.lassqd.StateTransition` for each pair
  of states of one multiplicity, with the transition dipole, oscillator strength
  and natural transition orbitals.

Dynamic Correlation
~~~~~~~~~~~~~~~~~~~

:meth:`~divi.qprog.ensembles.lassqd.LASSQD.nevpt2` adds dynamic correlation to
second order, with PySCF's strongly contracted NEVPT2 on each state:

.. code-block:: python

   corrections = ensemble.nevpt2()
   corrected = {
       label: state.energy + corrections[label]
       for label, state in ensemble.electronic_states.items()
   }

Each state is corrected on its own, so states close in energy that mix under
the correction are not captured, and each component of an exactly degenerate
set depends on an arbitrary mixture. PySCF needs each state's CI vector over the
whole active space, so memory limits it as in classical CASCI.

Wave functions, transitions and NEVPT2 also work after
:meth:`~divi.qprog.ensembles.ProgramEnsemble.restore_state`.

Solvent
~~~~~~~

``solvent`` places the molecule in a PySCF continuum model built on the same
molecule:

.. code-block:: python

   from pyscf import gto, solvent
   from divi.backends import MaestroSimulator
   from divi.qprog.ensembles.lassqd import LASSQD
   from divi.qprog.ensembles.lassqd import (
       FixedOrbitals,
       FragmentationConfig,
       FragmentSpec,
       SQDConfig,
   )
   from divi.qprog.problems import MolecularProblem

   mol = gto.M(
       atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g", verbose=0
   )
   water = solvent.ddCOSMO(mol)
   water.eps = 78.36

   ensemble = LASSQD(
       MolecularProblem.from_molecule(mol),
       fragmentation=FragmentationConfig(
           active_spaces=[FragmentSpec(orbitals=(3, 4, 5, 6), n_alpha=2, n_beta=2)],
       ),
       sqd=SQDConfig(states={1: 2}, extension="doubles"),
       orbital_update=FixedOrbitals(),
       solvent=water,
       seed=0,
       backend=MaestroSimulator(shots=2000),
   )
   ensemble.run(max_rounds=10)
   corrections = ensemble.nonequilibrium_corrections()
   vertical = {
       label: state.energy + corrections[label]
       for label, state in ensemble.electronic_states.items()
   }

- **Equilibrium field.** Each round adds the reaction field of the previous
  round's lowest-state density, so field, orbitals and CI converge together, as
  self-consistent solvated CASSCF does. The first round has no field, so the
  first ``energy_history`` entry is the gas-phase energy.
- **Vertical excitations.** Excited states sit in the lowest state's
  equilibrium field.
  :meth:`~divi.qprog.ensembles.lassqd.LASSQD.nonequilibrium_corrections` adds
  the solvent's fast, electronic response to each state's density change.
- **What the model covers.** ddCOSMO and PCM are electrostatics only; SMD adds
  its cavitation and dispersion term.
- **Comparing with PySCF.** PySCF's solvated CASSCF builds its field from
  intermediate densities, so its energy can differ.
- **Checkpoints** keep the field, so a resumed run continues from it.

.. _lassqd-accuracy-characteristics:

Accuracy Characteristics
--------------------------

**The energy is a variational upper bound.** ``energy`` is a genuine
expectation value of a product of fragment states, so it cannot fall below the
exact CASSCF minimum for the same active space, or FCI in the full basis. It can
fall below CASCI on the original fixed orbitals, because LASSQD re-optimises the
orbitals. In a ``solvent`` the energy adds a solvation energy and is no bound.

**What fragmenting costs is inter-fragment correlation.** A product of fragment
states cannot describe correlation *between* fragments.

.. _lassqd-carryover:

Carrying Configurations Between Iterations and Rounds
-------------------------------------------------------

Without retention, each recovery iteration diagonalises only the configurations
it just sampled, so a determinant found early is lost when sampling moves on.
``carryover_cutoff`` keeps the significant determinants of the winning batch
and extends later iterations' subspaces with them (arXiv:2512.14936); ``None``
gives conventional SQD:

.. code-block:: python

   from divi.qprog.ensembles.lassqd import SQDConfig

   sqd = SQDConfig(
       n_batches=2,
       batch_size=4,
       n_recovery_iterations=4,
       carryover_cutoff=1e-2,
       max_carryover=64,
   )

Alpha and beta halves are retained separately and the subspace is rebuilt as
their product, which reintroduces determinant *combinations* never sampled
together. ``max_carryover`` and ``max_dim`` cap the retained strings per spin
sector:

.. code-block:: python

   # At most 12 alpha x 12 beta = 144 determinants per batch, whatever the budget.
   config = SQDConfig(carryover_cutoff=1e-2, max_dim=12)

.. warning::

   With both caps unset, nothing bounds the retained strings, and the subspace,
   their alpha × beta product, grows with the square of their number. Past 16384
   determinants a failed eigenvalue solve has no dense fallback.

Retention also crosses macro-cycles: a fragment's best retained strings seed its
next round, mapped into the new orbitals. ``carryover_mapping`` chooses the
pairing of old and new orbitals:

.. code-block:: python

   sqd = SQDConfig(carryover_cutoff=1e-3, carryover_mapping="argmax")

.. _lassqd-subspace-floor:

Guaranteeing a Floor, and Stopping Early
------------------------------------------

Each batch holds at most ``batch_size**2`` determinants, and the ``n_batches``
subspaces compete rather than pool. Further
:class:`~divi.qprog.ensembles.lassqd.SQDConfig` options extend the subspace, fix
which determinants it keeps, and end recovery early:

- ``extension`` adds determinants the circuit under-samples, by default the
  one-electron moves of each significant string (Ext-SQD, arXiv:2411.00468);
  ``None`` gives plain SQD.
- ``include_reference`` keeps the fragment's reference determinant in every
  batch, so its SQD energy cannot land above its own reference.
- ``symmetrize_spin`` pools the alpha and beta halves, so a sampled ``|1001>``
  also offers ``|0110>``.
- ``recovery_energy_tol`` and ``recovery_occupancies_tol`` end a fragment's
  recovery early once its energy and orbital occupancies stop moving.

Next Steps
------------

- The full tutorial in
  `tutorials/chemistry/lassqd_h4.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/chemistry/lassqd_h4.py>`_
  splits an H4 chain into fragments two ways, automatically and by orbital
  occupancy, runs each for a capped number of rounds, and compares their lowest
  energy and recovered correlation against CASCI.
- `tutorials/chemistry/lassqd_ethylene_uvvis.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/chemistry/lassqd_ethylene_uvvis.py>`_
  computes ethylene's π→π* excitation, oscillator strength and NEVPT2 correction
  on one fragment.
- :doc:`ground_state_energy_estimation_vqe` for single-fragment-sized active
  spaces that don't need fragmentation at all.
