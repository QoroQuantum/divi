Ground-State Energy Estimation with VQE
=======================================

The Variational Quantum Eigensolver (VQE) estimates a ground-state energy by
optimising a parameterised state against a Hamiltonian. :class:`~divi.qprog.algorithms.VQE`
takes its problem wrapped in a :class:`~divi.qprog.problems.HamiltonianProblem`.
The problem is built with one of these constructors:

- **A qubit Hamiltonian** — ``HamiltonianProblem(hamiltonian)``. Chemistry
  ansätze such as :class:`~divi.qprog.algorithms.HartreeFockAnsatz` also need
  its electron counts.
- **A closed-shell molecule** (PySCF or PennyLane) —
  :meth:`~divi.qprog.problems.MolecularProblem.from_molecule`, which runs
  Hartree-Fock for you.
- **An active space of a PySCF mean field**, including open-shell ones —
  :meth:`~divi.qprog.problems.MolecularProblem.from_casci`.
- **Your own one-/two-electron integrals** —
  :class:`~divi.qprog.problems.MolecularProblem` directly.

Divi accepts the problem in the ecosystem where it already lives:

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
Qubit ``2p`` is the alpha spin-orbital of spatial orbital ``p`` and qubit
``2p + 1`` its beta partner, so the Hartree-Fock state of H2 reads ``1100``.

``best_loss`` is the expectation value of the problem's qubit Hamiltonian; for a
molecule, the total energy. On a sampling backend it is the lowest of many noisy
estimates, so it can sit below the true energy at ``best_params``; see
:ref:`analytic-vs-sampling`.

PySCF and OpenFermion Inputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Divi does not require converting between PennyLane, PySCF and OpenFermion
inputs before building a problem for :class:`~divi.qprog.algorithms.VQE`; PySCF
molecules go straight to
:meth:`~divi.qprog.problems.MolecularProblem.from_molecule`. Open-shell
molecules go through
:meth:`~divi.qprog.problems.MolecularProblem.from_casci` (below), or through
:doc:`localized_active_space_sqd`, whose constructor accepts them directly.

An OpenFermion ``QubitOperator`` is converted explicitly and wrapped in a
:class:`~divi.qprog.problems.HamiltonianProblem`:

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
:class:`~divi.qprog.problems.HamiltonianProblem`. VQE's default ansatz,
:class:`~divi.qprog.algorithms.HartreeFockAnsatz`, needs electron counts and is
closed-shell only, so a Hamiltonian with no chemistry meaning needs a
non-chemistry ansatz such as
:class:`~divi.qprog.algorithms.GenericLayerAnsatz`:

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

An ansatz whose ``starts_at_reference_state`` attribute is ``True``, such as
:class:`~divi.qprog.algorithms.HartreeFockAnsatz`, starts at its reference
state, so the energy starts at the Hartree-Fock energy; every other ansatz
starts from random parameters. Pass ``initial_params`` to ``run()`` to
warm-start; see :doc:`../execution_workflows/core_concepts`.

Initial State
^^^^^^^^^^^^^

Pass a different :class:`~divi.qprog.initial_states.InitialState` via the
``initial_state`` constructor argument to change the starting register. The
chemistry ansätze (Hartree-Fock, UCCSD, QCC) embed their own reference-state
preparation, so combining them with another initial state emits a
:class:`UserWarning`.

Reduced Density Matrices
^^^^^^^^^^^^^^^^^^^^^^^^

For a :class:`~divi.qprog.problems.MolecularProblem`,
:meth:`~divi.qprog.algorithms.VQE.measure_rdms` measures the spin-resolved one-
and two-body reduced density matrices of the trained state. Continuing from the
basic example above:

.. code-block:: python

   from divi.hamiltonians import sum_spin_rdms

   rdms = vqe_problem.measure_rdms()
   (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = rdms
   print(f"Electrons: {dm1a.trace() + dm1b.trace():.6f}")
   dm1, dm2 = sum_spin_rdms(rdms)

The result uses PySCF's ``make_rdm12s`` layout;
:func:`~divi.hamiltonians.sum_spin_rdms` converts it to the spin-summed pair.
Measuring RDMs requires the ``chem`` extra.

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

The solver finds one state, needs restricted integrals, and cannot serve
methods that read the CI vector directly, such as NEVPT2; single-fragment
:doc:`localized_active_space_sqd` provides NEVPT2.

Custom Ansätze
--------------

Subclass :class:`~divi.qprog.algorithms.Ansatz` to write your own; the built-in
ansätze in :doc:`/api_reference/qprog/algorithms` serve as examples. Override
:meth:`~divi.qprog.algorithms.Ansatz.transform_observable` when the circuit
prepares its state in a different frame from the problem's encoding, as
:class:`~divi.qprog.algorithms.LUCJAnsatz` does, and
:meth:`~divi.qprog.algorithms.Ansatz.parameter_frequencies` where the gates
overstate a parameter's frequencies: too many cost extra gradient evaluations,
too few give a wrong gradient.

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
  default), :class:`~divi.qprog.algorithms.adapt.PauliPool` and
  :class:`~divi.qprog.algorithms.adapt.CEOPool` offer different operator sets;
  a custom pool subclasses :class:`~divi.qprog.algorithms.adapt.OperatorPool`.
- **Growth** — ``growth="single"`` appends one operator per step;
  ``growth="tetris"`` can append several on disjoint qubits.
- **Re-optimisation** — ``reoptimize="all"`` re-optimises every parameter each
  step; ``reoptimize="new"`` only the newly added ones.

On a backend that computes expectation values, the run stops when no gradient
reaches ``gradient_threshold`` or after ``max_steps`` steps. A small largest
gradient does not bound the energy error, so set the thresholds from the
accuracy a study needs. ``adapt.stop_reason`` gives the
:class:`~divi.qprog.StopReason` that ended the run.

On a sampling backend
^^^^^^^^^^^^^^^^^^^^^

Measured gradients carry shot noise, so fixed thresholds stop meaning anything:
an operator chosen by the largest measured gradient may be noise. On a backend
that samples, ``AdaptVQE`` therefore tests each gradient for significance and
doubles the shots, up to ``max_shot_scale``, when none is significant. The run
stops when no gradient is significant at the largest shot scale, so
``max_steps`` is its budget. An ``early_stopping`` can halt a run whose progress
per step is smaller than the measurement noise. Optimisation methods that use
each parameter's frequencies, such as
:class:`~divi.qprog.optimizers.RotosolveOptimizer`, need no gradient estimate.
See :class:`~divi.qprog.algorithms.AdaptVQE` for the sampling options.

After a run, ``adapt.step_history`` records each step and ``adapt.operators``
lists the grown circuit's operators. Those operators make a fixed
:class:`~divi.qprog.algorithms.AdaptAnsatz`, which an ordinary
:class:`~divi.qprog.algorithms.VQE` can train, for example at a nearby geometry
starting from ``adapt.best_params``. ADAPT-VQE does not support checkpointing.

VQE Hyperparameter Sweep
------------------------

Use :class:`~divi.qprog.ensembles.VQEHyperparameterSweep` when the same VQE
study spans several molecular geometries, ansatzes, or optimizer settings. It
builds the Cartesian product of those choices, runs each configuration, and
aggregates the results for comparison.

Configuring the Molecular Transformations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~divi.qprog.ensembles.MoleculeTransformer` generates variants of a base
molecule by changing bond lengths, one variant per ``bond_modifiers`` value.
Positive-only values scale the bonds; otherwise they are added to the bond
lengths, and ``1`` or ``0`` respectively keeps the base molecule.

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

The sweep contracts all bonds by 0.4 and 0.25 Bohr, stretches them by 0.25 and
0.4 Bohr, and also runs the base molecule (the ``0`` entry), each under both
ansätze. ``aggregate_results()`` returns the lowest-energy
``(ansatz_name, bond_modifier)`` key and its energy; every run's energy is in
``vqe_sweep.programs``, keyed the same way:

.. code-block:: python

   for (ansatz_name, modifier), program in vqe_sweep.programs.items():
       print(f"{ansatz_name} {modifier}: {program.best_loss:.6f} Ha")

``program.problem.molecule`` is each variant's molecule:

.. code-block:: python

   for (ansatz_name, modifier), program in vqe_sweep.programs.items():
       print(modifier, program.problem.molecule.atom_coords())

Sweeping Over Arbitrary Problems
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``problems`` instead of ``molecule_transformer`` to sweep over unrelated
:class:`~divi.qprog.problems.HamiltonianProblem` instances, such as several
distinct molecules. A ``Mapping`` labels each program:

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

A ``problems`` sweep reads its results from ``sweep.programs``, since
:meth:`~divi.qprog.ensembles.VQEHyperparameterSweep.visualize_results` plots
against the bond-modifier axis.

.. tip::

   On a sampling backend, ``grouping_strategy`` controls how a multi-term
   Hamiltonian is measured. See :ref:`measuring-observables` for every option.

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

``shot_distribution`` only takes effect on a sampling backend, which is why the
example sets ``force_sampling=True``; see :ref:`analytic-vs-sampling`.
:ref:`adaptive-shot-allocation` lists every strategy.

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
