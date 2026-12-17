Ground-State Energy Estimation with VQE
=======================================

The Variational Quantum Eigensolver (VQE) estimates a ground-state energy by
optimising a parameterised state against a Hamiltonian. :class:`~divi.qprog.algorithms.VQE`
takes its problem wrapped in a :class:`~divi.qprog.problems.HamiltonianProblem`.
The problem is built with one of these constructors:

- **A qubit Hamiltonian** — wrap it in
  ``HamiltonianProblem(hamiltonian)`` (:class:`~divi.qprog.problems.HamiltonianProblem`).
  Add ``n_electrons`` only if you plan to use a chemistry ansatz such as
  :class:`~divi.qprog.algorithms.HartreeFockAnsatz` or
  :class:`~divi.qprog.algorithms.UCCSDAnsatz`, which need it to build a
  reference determinant.
- **A closed-shell molecule** (PySCF or PennyLane) — call
  :meth:`~divi.qprog.problems.MolecularProblem.from_molecule`. Divi runs
  Hartree-Fock and supplies both the qubit Hamiltonian and the electron
  counts. For an open-shell molecule use ``from_casci`` (below).
- **An active space of a PySCF mean field** — call
  :meth:`~divi.qprog.problems.MolecularProblem.from_casci` with the number of
  active orbitals and electrons. The core is folded into the integrals, as in
  PySCF's ``mcscf.CASCI``; pass ``mo_coeff`` to take the active space from
  your own orbitals, such as those AVAS selects.
- **Your own one-/two-electron integrals** — construct
  ``MolecularProblem(one_body, two_body, n_alpha=..., n_beta=..., constant=...)``
  (:class:`~divi.qprog.problems.MolecularProblem`) directly. ``constant`` is the
  energy offset, such as nuclear repulsion (PySCF's ``mol.energy_nuc()``) plus any
  frozen-core energy; leave it out and the energy omits it.

:class:`~divi.qprog.problems.MolecularProblem` subclasses
:class:`~divi.qprog.problems.HamiltonianProblem`, so the wrapper always carries
electron counts alongside the Hamiltonian — the piece chemistry ansätze need
that a bare Hamiltonian does not supply on its own. Divi accepts the problem in
the ecosystem where it already lives:

.. list-table:: Problem construction
   :header-rows: 1
   :widths: 32 38 30

   * - Constructor
     - Input
     - Extra
   * - ``MolecularProblem.from_molecule(molecule)``
     - PennyLane ``qchem.Molecule``
     - ``pennylane``
   * - ``MolecularProblem.from_molecule(molecule)``
     - Closed-shell PySCF ``gto.Mole`` or restricted closed-shell mean field
     - ``chem``
   * - ``MolecularProblem.from_casci(mean_field, n_orbitals, n_electrons)``
     - Converged PySCF mean field, optionally with ``mo_coeff``
     - ``chem``
   * - ``MolecularProblem(one_body, two_body, n_alpha=.., n_beta=.., constant=..)``
     - Raw one-/two-electron integrals, chemist order ``(pq|rs)``
     - ``chem`` (building the Hamiltonian uses OpenFermion)
   * - ``HamiltonianProblem(hamiltonian)``
     - PennyLane operator
     - ``pennylane``
   * - ``HamiltonianProblem(hamiltonian)``
     - Qiskit ``SparsePauliOp`` or a Pauli-string dictionary
     - Default install
   * - ``HamiltonianProblem(hamiltonian)``
     - OpenFermion ``QubitOperator``
     - ``chem``

Both classes live in ``divi.qprog.problems``. Install PennyLane
integrations with ``pip install "qoro-divi[pennylane]"`` or PySCF/OpenFermion
integrations with ``pip install "qoro-divi[chem]"``.

This page covers single-instance ground-state energy estimation with
:class:`~divi.qprog.algorithms.VQE`, ansätze grown by
:class:`~divi.qprog.algorithms.AdaptVQE`, and large-scale sweeps with
:class:`~divi.qprog.ensembles.VQEHyperparameterSweep`.

Basic :class:`~divi.qprog.algorithms.VQE` Usage
-----------------------------------------------

Here's how to set up a basic :class:`~divi.qprog.algorithms.VQE` calculation for the H2 molecule:

.. dashboard-example: vqe-basic

.. code-block:: python

   from pyscf import gto
   from divi.qprog.algorithms import VQE, HartreeFockAnsatz
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import MolecularProblem
   from divi.backends import MaestroSimulator

   # Create H2 molecule
   mol = gto.M(atom="H 0 0 -0.6614; H 0 0 0.6614", basis="sto-3g", unit="Bohr")
   problem = MolecularProblem.from_molecule(mol)

   # Create VQE program
   vqe_problem = VQE(
       problem,
       ansatz=HartreeFockAnsatz(),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   # Run optimization
   vqe_problem.run()

   # Get results
   print(f"Ground state energy: {vqe_problem.best_loss:.6f} Ha")
   print(f"Total circuits executed: {vqe_problem.total_circuit_count}")

   # Most probable determinants of the optimised state
   top_determinants = vqe_problem.get_top_solutions(n=5)
   print("\nTop 5 determinants by probability:")
   for i, sol in enumerate(top_determinants, 1):
       print(f"{i}. {sol.bitstring}: {sol.prob:.2%}")

Each bitstring is a computational-basis determinant, not an energy eigenstate.
The register holds ``2 * n_orbitals`` qubits: qubit ``2p`` is the alpha
spin-orbital of spatial orbital ``p`` and qubit ``2p + 1`` its beta partner, so
the Hartree-Fock state of H2 reads ``1100``.

``best_loss`` is the expectation value of the problem's qubit Hamiltonian,
constant term included. For a molecule it is the total energy: nuclear repulsion
plus, for :meth:`~divi.qprog.problems.MolecularProblem.from_casci`, the
energy of the frozen core. On a sampling backend it is the lowest of many noisy
estimates, so it can sit below the true energy at ``best_params``; see
:ref:`analytic-vs-sampling`.

PySCF and OpenFermion Inputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Divi does not require converting between PennyLane, PySCF and OpenFermion
inputs before building a problem for :class:`~divi.qprog.algorithms.VQE`.

Pass a closed-shell PySCF ``gto.Mole`` or restricted closed-shell mean field to
:meth:`~divi.qprog.problems.MolecularProblem.from_molecule`. RHF (or the given
mean field) and the Jordan-Wigner Hamiltonian are computed on first access,
which :class:`~divi.qprog.algorithms.VQE` triggers when it reads
``problem.hamiltonian`` at construction. This requires the ``chem`` extra.
Open-shell molecules go through
:meth:`~divi.qprog.problems.MolecularProblem.from_casci` (below), or through
:doc:`localized_active_space_sqd`, whose constructor accepts them directly.

OpenFermion ``QubitOperator`` inputs also require ``chem``. OpenFermion qubit
``q`` maps to Divi circuit qubit ``q``. Convert explicitly and wrap the result
in a :class:`~divi.qprog.problems.HamiltonianProblem`:

.. skip: next

.. code-block:: python

   from openfermion import QubitOperator
   from divi.hamiltonians import qubit_operator_to_spo
   from divi.qprog.problems import HamiltonianProblem
   qop = QubitOperator("Z0 Z1", 1.0) + QubitOperator("X0", 0.5)
   ham = qubit_operator_to_spo(qop, n_qubits=4)
   problem = HamiltonianProblem(ham)

Open-Shell Molecules
^^^^^^^^^^^^^^^^^^^^

For an open-shell molecule, pass a PySCF ROHF mean field to
:meth:`~divi.qprog.problems.MolecularProblem.from_casci`:

.. code-block:: python

   from pyscf import gto, scf
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import UCCSDAnsatz, VQE
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import MolecularProblem

   h3 = gto.M(
       atom="H 0 0 0; H 0 0 0.8; H 0 0 1.6", basis="sto-3g", spin=1, verbose=0
   )
   problem = MolecularProblem.from_casci(scf.ROHF(h3).run(), 3, 3)
   vqe = VQE(
       problem,
       ansatz=UCCSDAnsatz(),
       optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
       max_iterations=20,
       backend=MaestroSimulator(),
   )
   vqe.run()
   print(f"Alpha, beta electrons: {problem.n_alpha}, {problem.n_beta}")

``HartreeFockAnsatz`` and ``UpCCDAnsatz`` are closed-shell only.

Hamiltonian Input
^^^^^^^^^^^^^^^^^

Wrap a PennyLane or Qiskit Hamiltonian in
:class:`~divi.qprog.problems.HamiltonianProblem`. VQE's default ansatz is
:class:`~divi.qprog.algorithms.HartreeFockAnsatz`, which needs electron counts
to build its reference determinant — a Hamiltonian with no chemistry meaning
therefore needs either an explicit non-chemistry ansatz, such as
:class:`~divi.qprog.algorithms.GenericLayerAnsatz`, or ``n_electrons``. The
default ansatz is closed-shell only and raises ``ValueError`` for unequal
``n_alpha`` and ``n_beta``; for an open-shell reference give ``n_alpha`` and
``n_beta`` together and use :class:`~divi.qprog.algorithms.UCCSDAnsatz` or
:class:`~divi.qprog.algorithms.LUCJAnsatz`:

.. code-block:: python

   from qiskit.circuit.library import RYGate, RZGate
   from qiskit.quantum_info import SparsePauliOp
   from divi.qprog.algorithms import GenericLayerAnsatz, VQE
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import HamiltonianProblem
   from divi.backends import MaestroSimulator

   hamiltonian = SparsePauliOp.from_sparse_list(
       [("Z", [0], -1.0), ("ZZ", [0, 1], 0.5)], num_qubits=2
   )
   vqe = VQE(
       HamiltonianProblem(hamiltonian),
       ansatz=GenericLayerAnsatz([RYGate, RZGate]),
       n_layers=2,
       optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   vqe.run()

Initial Parameters
^^^^^^^^^^^^^^^^^^

Without ``initial_params``, an ansatz whose ``starts_at_reference_state``
attribute is ``True`` starts with every parameter at zero, which prepares
exactly its reference state, so the energy starts at the Hartree-Fock energy;
the other sets of a population start near it. Check the attribute on an ansatz
instance, for example ``HartreeFockAnsatz().starts_at_reference_state``. Every
other ansatz starts from random parameters across each parameter's period.

Pass ``initial_params`` to ``run()`` to warm-start; see
:doc:`../execution_workflows/core_concepts`.

Initial State
^^^^^^^^^^^^^

By default VQE prepares the ``|0...0>`` reference (``ZerosState()``).  Pass a
different :class:`~divi.qprog.initial_states.InitialState` via the ``initial_state``
constructor argument — e.g. ``ZerosState()``, ``OnesState()``,
``SuperpositionState()``, ``WState()``, or ``CustomPerQubitState(...)``.  The
chemistry ansätze (Hartree-Fock, UCCSD, QCC) embed their own reference-state
preparation, so combining them with a non-``ZerosState`` initial state prepends
extra operators and emits a :class:`UserWarning` (it can produce unphysical
circuits).

Reduced Density Matrices
^^^^^^^^^^^^^^^^^^^^^^^^

For a :class:`~divi.qprog.problems.MolecularProblem`,
:meth:`~divi.qprog.algorithms.VQE.measure_rdms` measures the spin-resolved one-
and two-body reduced density matrices of the trained state (or of an explicit
``params`` vector). Every symmetry-unique element is measured as an observable
on the program's backend, so the RDMs are exact on a backend that computes
expectation values and shot-noisy on a sampling one. Continuing from the basic
example above:

.. code-block:: python

   from divi.hamiltonians import sum_spin_rdms

   rdms = vqe_problem.measure_rdms()
   (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = rdms
   print(f"Electrons: {dm1a.trace() + dm1b.trace():.6f}")
   dm1, dm2 = sum_spin_rdms(rdms)

The result uses PySCF's ``make_rdm12s`` layout, so it can be passed to PySCF
routines that consume spin RDMs; :func:`~divi.hamiltonians.sum_spin_rdms` takes
that whole result as one argument and returns the spin-summed ``make_rdm12``
pair. Only real parts are measured, so the RDMs
are exact for real wave functions. Measuring them requires the ``chem`` extra.

PySCF Active-Space Solver
^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~divi.qprog.algorithms.VQEFCISolver` lets PySCF's ``mcscf.CASCI`` and
``mcscf.CASSCF`` solve their active space with VQE. Assign it as the
``fcisolver``:

.. code-block:: python

   from pyscf import gto, mcscf, scf
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import UCCSDAnsatz, VQEFCISolver
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

   molecule = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
   casscf = mcscf.CASSCF(scf.RHF(molecule).run(), 2, 2)
   casscf.fcisolver = VQEFCISolver(
       backend=MaestroSimulator(),
       optimizer=ScipyOptimizer(method=ScipyMethod.L_BFGS_B),
       ansatz=UCCSDAnsatz(),
       max_iterations=50,
   )
   casscf.kernel()
   print(f"CASSCF energy: {casscf.e_tot:.6f} Ha")

Each time PySCF calls the solver, it trains a new VQE on the active-space
integrals, starting from the previous call's parameters, and measures the
RDMs PySCF needs with :meth:`~divi.qprog.algorithms.VQE.measure_rdms`. The
trained VQE takes the place of PySCF's CI vector, so ``casscf.ci`` is that
program. A CASCI's ``converged`` reports whether the VQE's optimizer
converged, so it is ``False`` for a VQE that spent its iterations without
passing a convergence test.

Natural orbitals (``natorb = True``) are supported: PySCF reruns the solver in
the rotated orbitals. The solver finds one state (``nroots = 1``), needs
restricted integrals, and cannot serve methods that read the CI vector
directly, such as NEVPT2; single-fragment :doc:`localized_active_space_sqd`
provides NEVPT2. The solver requires the ``chem`` extra.

Custom Ansätze
--------------

A custom :class:`~divi.qprog.algorithms.Ansatz` implements
``n_params_per_layer`` and ``build``, which returns a Qiskit ``QuantumCircuit``
holding every layer. The built-in ansätze in
:doc:`/api_reference/qprog/algorithms` serve as examples.

An ansatz whose circuit prepares its state in a different frame from the
problem's encoding overrides
:meth:`~divi.qprog.algorithms.Ansatz.transform_observable` to map an observable
into that frame; Divi applies it to every observable it measures on the
ansatz's state. :class:`~divi.qprog.algorithms.LUCJAnsatz` does this: its
circuit leaves out the Jordan-Wigner sign operator, and its
``transform_observable`` moves that operator onto the observable instead.
Code that builds an ansatz circuit directly and measures it should pass its
observables through ``transform_observable`` too.

.. important::

   Unless adjoint differentiation applies (see
   :doc:`/execution_workflows/optimizers`), gradient-based optimizers use a
   parameter-shift rule built from each parameter's frequencies, which Divi
   derives from one layer's gates, or from the submitted circuits when error
   mitigation such as ZNE folds them. Override
   :meth:`~divi.qprog.algorithms.Ansatz.parameter_frequencies` where the gates
   overstate them: too many cost extra evaluations, too few give a wrong
   gradient.

Growing the Ansatz with ADAPT-VQE
---------------------------------

:class:`~divi.qprog.algorithms.AdaptVQE` builds its ansatz instead of taking
one. It starts from the reference determinant and, each step, measures the
energy gradient of every operator in a pool at the current state, appends the
operator whose gradient is largest, and optimises again from the previous
parameters with the new one at zero. The gradients of a step are measured in a
single batched evaluation alongside the energy.

.. code-block:: python

   from pyscf import gto, scf
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import AdaptVQE
   from divi.qprog.algorithms.adapt import CEOPool
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import MolecularProblem

   mean_field = scf.RHF(
       gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
   ).run()
   adapt = AdaptVQE(
       MolecularProblem.from_casci(mean_field, 2, 2),
       pool=CEOPool(),
       growth="tetris",
       optimizer=ScipyOptimizer(ScipyMethod.BFGS),
       backend=MaestroSimulator(),
   )
   adapt.run()
   print(f"Energy: {adapt.best_loss:.6f} Ha, operators: {len(adapt.operators)}")

The problem needs electron counts, as a
:class:`~divi.qprog.problems.MolecularProblem` supplies.

- **Pools** — :class:`~divi.qprog.algorithms.adapt.QubitExcitationPool` (the
  default) holds spin-conserving single and double qubit excitations;
  :class:`~divi.qprog.algorithms.adapt.PauliPool` holds each of their Pauli words as
  its own rotation; :class:`~divi.qprog.algorithms.adapt.CEOPool` couples the
  excitations that share four qubits, under one parameter or, when more than
  one of them has a gradient, one parameter each. Each pool takes its
  excitations from occupied to virtual orbitals of the reference, or between
  any orbitals with ``generalised=True``. A custom pool subclasses
  :class:`~divi.qprog.algorithms.adapt.OperatorPool`.
- **Growth** — ``growth="single"`` appends one operator per step;
  ``growth="tetris"`` also appends, in order of gradient, further operators on
  qubits not yet used that step, so a step can add several.
- **Re-optimisation** — ``reoptimize="all"`` (the default) optimises every
  parameter each step; ``reoptimize="new"`` holds the earlier ones fixed,
  optimises only those just added, and stops the run when its choices begin to
  repeat.
- **Hessian recycling** — with
  ``ScipyOptimizer(ScipyMethod.BFGS)`` under ``reoptimize="all"``, each step
  starts BFGS from the previous step's inverse Hessian, padded for the new
  parameters.

On a backend that computes expectation values, the run stops when no
candidate's gradient magnitude reaches ``gradient_threshold`` or after
``max_steps`` steps; it warns when it reaches ``max_steps`` first. A small
largest gradient does not bound the energy error, so set the thresholds from
the accuracy a study needs. ``admission_threshold``
separately sets the gradient an operator needs to join a TETRIS step or to
take its own parameter in a coupled exchange. An
:class:`~divi.qprog.EarlyStopping` passed as ``early_stopping`` applies across
growth steps rather than within each step's optimisation, and
``adapt.stop_reason`` gives the :class:`~divi.qprog.StopReason` that ended the
run.

On a sampling backend
^^^^^^^^^^^^^^^^^^^^^

Measured gradients carry shot noise, so fixed thresholds stop meaning
anything: noise alone can exceed ``gradient_threshold`` and an operator chosen
by the largest measured gradient may be noise. On a backend that samples,
``AdaptVQE`` therefore works with the uncertainty of every estimate, taken
from the measurement counts and carried through any error mitigation:

- **Significance** — a gradient counts only when it clears a test that keeps
  the chance of any false detection in a step below ``significance``, across
  every candidate and every shot doubling.
- **Shot doubling** — when no gradient is significant, the step measures again
  with twice the shots, up to ``max_shot_scale`` times the backend's shots per
  measurement group. Every later evaluation of the run, the optimiser's
  included, uses the scale reached; the energy after each step and the final
  energy are measured at ``max_shot_scale``. Gradient screening and landscape
  measurements split their shots across measurement groups by weight, with a
  floor per group, whatever ``shot_distribution`` says.
- **Landscapes** — for the ``shortlist_size`` largest significant candidates,
  the energy as a function of the new operator's angles is measured as a short
  trigonometric series. The candidate predicted to lower the energy most is
  appended at the angles that achieve it, and the optimiser starts from there.
  A :class:`~divi.qprog.algorithms.adapt.CEOPool` operator takes
  one parameter per excitation only when that lowers the energy significantly
  further.
- **Stopping** — the run stops when no gradient is significant at the largest
  shot scale (``StopReason.RESOLUTION_LIMITED``) or after ``max_steps``, which
  is therefore the run's budget. Under ``reoptimize="new"``, it also stops
  when its choices begin to repeat. An ``early_stopping`` passed explicitly
  ends the run when the measured energy stops improving across steps, but it
  can halt a run whose progress per step is smaller than the measurement
  noise.

Optimisation methods that use each parameter's frequencies, such as
:class:`~divi.qprog.optimizers.RotosolveOptimizer`, fit the energy along each
parameter from a few evaluations and need no gradient estimate.
``shot_distribution="weighted_random"`` and shadow grouping are rejected on a
sampling backend, since each draws random shot counts.

After a run, ``adapt.step_history`` records what each step appended and the
energy it
reached, and ``adapt.operators`` lists the grown circuit's operators. Those
operators make a fixed :class:`~divi.qprog.algorithms.AdaptAnsatz`, which an
ordinary :class:`~divi.qprog.algorithms.VQE` can train, for example at a
nearby geometry starting from ``adapt.best_params``. ADAPT-VQE does not
support checkpointing.

VQE Hyperparameter Sweep
------------------------

Use :class:`~divi.qprog.ensembles.VQEHyperparameterSweep` when the same VQE
study spans several molecular geometries, ansatzes, or optimizer settings. It
builds the Cartesian product of those choices, runs each configuration, and
aggregates the results for comparison.

Configuring the Molecular Transformations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Divi uses `Z-matrices <https://en.wikipedia.org/wiki/Z-matrix_(chemistry)>`_ to modify molecules. :class:`~divi.qprog.ensembles.MoleculeTransformer` takes the base molecule and these arguments:

- **atom_connectivity**: Tuples of atom indices that share a bond. Defaults to a chain, ``[(0, 1), (1, 2), ...]``.
- **bonds_to_transform**: The subset of ``atom_connectivity`` to modify. Defaults to all bonds.
- **bond_modifiers**: The changes to apply to the chosen bonds, one variant per value. If every value is strictly positive, the mode is ``scale`` and each value is a dimensionless multiplier of the original bond length. Otherwise the mode is ``delta`` and each value is added to the bond length in the unit the base molecule was defined in, Bohr or Angstrom. Include the base molecule by providing ``1`` in ``scale`` mode or ``0`` in ``delta`` mode.
- **alignment_atoms**: Indices of reference atoms, such as an alkane's carbon chain. Each modified variant is rotated and translated onto the base molecule's pose with the `Kabsch algorithm <https://en.wikipedia.org/wiki/Kabsch_algorithm>`_ over these atoms, so variants share the base orientation. Energies do not depend on orientation. Without it, variants keep the orientation the Z-matrix rebuild gives them.

.. dashboard-example: chemistry

.. code-block:: python

   from divi.qprog.ensembles import VQEHyperparameterSweep, MoleculeTransformer
   from divi.qprog.optimizers import MonteCarloOptimizer
   from pyscf import gto
   from divi.qprog.algorithms import HartreeFockAnsatz, UCCSDAnsatz
   from divi.backends import MaestroSimulator

   # H2 near its equilibrium bond length of about 1.4 Bohr
   mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="sto-3g", unit="Bohr")
   # Create molecule transformer for bond length variations
   transformer = MoleculeTransformer(
       base_molecule=mol,
       bond_modifiers=[-0.4, -0.25, 0, 0.25, 0.4]
   )

   # Set up Monte Carlo optimizer
   mc_optimizer = MonteCarloOptimizer(population_size=10, n_best_sets=3)

   # Create hyperparameter sweep
   vqe_sweep = VQEHyperparameterSweep(
       molecule_transformer=transformer,
       ansatze=[HartreeFockAnsatz(), UCCSDAnsatz()],
       optimizer=mc_optimizer,
       max_iterations=10,
       backend=MaestroSimulator(),
   )

   # Execute sweep
   vqe_sweep.run()
   vqe_sweep.aggregate_results()

   # Visualize results
   vqe_sweep.visualize_results()

   print(f"Total circuits executed: {vqe_sweep.total_circuit_count}")

- **Bond modifiers** — with the values above the sweep contracts all bonds by
  -0.4 and -0.25 Bohr, stretches them by 0.25 and 0.4 Bohr, and also runs the
  base molecule unchanged (the ``0`` entry). Deltas use the base molecule's
  unit, here Bohr.
- **Ansatz comparison** — passing two ansätze runs every bond-modifier point
  under both :class:`~divi.qprog.algorithms.HartreeFockAnsatz` and
  :class:`~divi.qprog.algorithms.UCCSDAnsatz`.
- **Execution model** — ``run()`` dispatches all VQE programs, potentially in
  parallel, and blocks the script until every one of them finishes before
  returning.
- **Results** — ``aggregate_results()`` returns only the lowest-energy
  ``(ansatz_name, bond_modifier)`` key and its energy. Every geometry's energy
  is in ``vqe_sweep.programs``, keyed the same way:

.. code-block:: python

   for (ansatz_name, modifier), program in vqe_sweep.programs.items():
       print(f"{ansatz_name} {modifier}: {program.best_loss:.6f} Ha")

``program.problem.molecule`` is each variant's molecule:

.. code-block:: python

   for (ansatz_name, modifier), program in vqe_sweep.programs.items():
       print(modifier, program.problem.molecule.atom_coords())

Sweeping Over Arbitrary Problems
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``problems`` instead of ``molecule_transformer`` to sweep over a set of
:class:`~divi.qprog.problems.HamiltonianProblem` instances that are not
related bond-length variants of one molecule — for example, several distinct
molecules or Hamiltonians. A ``Mapping`` keys each resulting program by its own
label instead of by position:

.. code-block:: python

   from divi.qprog.algorithms import HartreeFockAnsatz
   from divi.qprog.ensembles import VQEHyperparameterSweep
   from divi.qprog.optimizers import MonteCarloOptimizer
   from divi.qprog.problems import MolecularProblem
   from pyscf import gto
   from divi.backends import MaestroSimulator

   problems = {
       "H2": MolecularProblem.from_molecule(
           gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g")
       ),
       "LiH": MolecularProblem.from_molecule(
           gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g")
       ),
   }

   sweep = VQEHyperparameterSweep(
       problems=problems,
       ansatze=[HartreeFockAnsatz()],
       optimizer=MonteCarloOptimizer(population_size=10, n_best_sets=3),
       max_iterations=10,
       backend=MaestroSimulator(),
   )
   sweep.run()

``molecule_transformer`` and ``problems`` are mutually exclusive.
:meth:`~divi.qprog.ensembles.VQEHyperparameterSweep.visualize_results` plots
against the bond-modifier axis, so it only supports ``molecule_transformer``
sweeps; a ``problems`` sweep reads its results from ``sweep.programs`` instead.

.. tip::

   On a sampling backend, ``grouping_strategy`` controls how a multi-term
   Hamiltonian is measured: grouped into compatible circuits (``"qwc"``, the
   default), or estimated from random classical shadows (``"shadows"``).  See
   :ref:`measuring-observables` for every option.

   By default each measurement group only measures the qubits it acts on
   non-trivially — identity positions carry no information for the expectation
   value, so dropping them shrinks the shot histogram and the data returned by
   the backend.  Pass ``measure_all_qubits=True`` to measure the full register
   instead.

Spending Shots Where They Matter
--------------------------------

Continuing from the sweep setup above, ``shot_distribution="weighted"``
allocates the total budget by group weight:

.. code-block:: python

   from divi.qprog.algorithms import VQE
   from divi.qprog.problems import MolecularProblem
   from divi.backends import MaestroSimulator

   problem = MolecularProblem.from_molecule(mol)
   vqe = VQE(
       problem,
       ansatz=UCCSDAnsatz(),
       optimizer=mc_optimizer,
       backend=MaestroSimulator(force_sampling=True, shots=2000),
       grouping_strategy="qwc",
       shot_distribution="weighted",  # allocate shots by group weight
   )

The ``"weighted"`` strategy allocates shots proportional to each group's
coefficient L1 norm. ``shot_distribution`` only takes effect on a sampling
backend, which is why the example sets ``force_sampling=True``; see
:ref:`analytic-vs-sampling`. :ref:`adaptive-shot-allocation` lists
every strategy.

Next Steps
----------

- Runnable tutorials are in the `tutorials/ <https://github.com/QoroQuantum/divi/tree/main/tutorials>`_ directory;
  `tutorials/chemistry/ <https://github.com/QoroQuantum/divi/tree/main/tutorials/chemistry>`_
  runs ``VQEFCISolver`` inside PySCF (``vqe_fcisolver_n2.py``,
  ``vqe_fcisolver_casscf_h2o.py``), compares ansätze (``vqe_upccd_lih.py``,
  ``vqe_qcc_entanglers_h2.py``) and grows one with ADAPT-VQE
  (``adapt_vqe_lih.py``); the QSCI tutorials ``qsci_lih.py`` and
  ``qsci_fcisolver_n2.py`` are covered in :doc:`quantum_selected_ci`
- Browse the :doc:`../api_reference/qprog/optimizers` for the available optimisation strategies, and
  :doc:`../execution_workflows/optimizers` for gradient sources and early stopping
- Explore :doc:`improving_results_qem` for error mitigation
- Save and resume long runs with :doc:`../execution_workflows/resuming_long_runs`
- Visualise the loss landscape with :doc:`../execution_workflows/visualization`
