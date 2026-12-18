Quantum-Selected Configuration Interaction (QSCI)
=================================================

:class:`~divi.qprog.ensembles.qsci.QSCI` estimates a ground-state energy by
letting a quantum circuit choose which determinants to keep. It samples
bitstrings from one or more quantum programs, keeps the most frequent as a seed
subspace, grows the subspace with the determinants the Hamiltonian couples to it
most strongly, and diagonalises the Hamiltonian projected onto it on a
classical computer. The quantum programs supply the samples; a classical
diagonalisation gives the energy.

QSCI takes a qubit Hamiltonian as a Qiskit ``SparsePauliOp``, such as the
``hamiltonian`` of a :class:`~divi.qprog.problems.MolecularProblem`. Chemistry
inputs need the ``chem`` extra: ``pip install qoro-divi[chem]``. Choosing
between methods: use :doc:`VQE <ground_state_energy_estimation_vqe>` when the
energy should come from the optimised circuit itself, QSCI when sampled
determinants plus a classical diagonalisation are enough, and
:doc:`LASSQD <localized_active_space_sqd>` when the active space must be split
into fragments.

Basic Usage
-----------

``program_factory`` receives the backend and returns the sampling programs
keyed by name, such as a :class:`~divi.qprog.algorithms.VQE`. Bitstrings follow
Divi's qubit order, where qubit ``2p`` is the alpha spin-orbital of spatial
orbital ``p`` and ``2p + 1`` its beta partner, so ``config_filter`` can keep
only the determinants with the right electron counts:

.. code-block:: python

   from pyscf import gto, scf
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import VQE, UCCSDAnsatz
   from divi.qprog.ensembles import ReportingLevel
   from divi.qprog.ensembles.qsci import QSCI
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
   from divi.qprog.problems import MolecularProblem

   mean_field = scf.RHF(
       gto.M(atom="H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3", basis="sto-3g", verbose=0)
   ).run()
   problem = MolecularProblem.from_molecule(mean_field)


   def build_programs(backend):
       return {
           "vqe": VQE(
               problem,
               ansatz=UCCSDAnsatz(),
               optimizer=ScipyOptimizer(ScipyMethod.L_BFGS_B),
               max_iterations=5,
               backend=backend,
           )
       }


   def has_right_electrons(config: str) -> bool:
       return (
           config[0::2].count("1") == problem.n_alpha
           and config[1::2].count("1") == problem.n_beta
       )


   qsci = QSCI(
       problem.hamiltonian,
       build_programs,
       backend=MaestroSimulator(shots=2000),
       config_filter=has_right_electrons,
       max_seed_configs=4,
       expansion_width=6,
       reporting_level=ReportingLevel.OFF,
   )
   state = qsci.run().aggregate_results()
   print(f"Energy: {state.energy:.6f} Ha")
   for step, record in enumerate(state.records):
       print(step, record.subspace_size, f"{record.pt2_correction:.6f}")

``aggregate_results()`` returns a :class:`~divi.qprog.ensembles.qsci.QSCIState`
whose ``records`` hold one :class:`~divi.qprog.ensembles.qsci.ExpansionRecord`
per growth step, starting with the sampled seed.

Options
-------

- **Seed.** ``config_filter`` drops sampled bitstrings that break a symmetry,
  such as the wrong electron counts; ``max_seed_configs`` caps the seed.
  Every program the factory returns contributes samples to the same seed.
- **Expansion.** ``n_expansions``, ``expansion_width``, ``max_subspace_size``
  and ``delta_conv`` control how far the subspace grows past the seed.
- **Spin.** ``penalty`` and ``lambda_penalty`` keep the state near a target
  spin, for example with ``S^2 - S(S+1)``.
- **PT2 extrapolation.**
  :func:`~divi.qprog.ensembles.qsci.extrapolate_pt2_to_zero` fits the energy
  against the second-order correction over ``state.records`` to estimate the
  energy at zero correction.

See :class:`~divi.qprog.ensembles.qsci.QSCI` for every option.

PySCF Active-Space Solver
-------------------------

:class:`~divi.qprog.ensembles.qsci.QSCISolver` runs QSCI as the ``fcisolver`` of
a PySCF ``mcscf.CASCI`` or ``mcscf.CASSCF``. Each call trains a
:class:`~divi.qprog.algorithms.VQE` on the active space and runs QSCI on its
samples:

.. code-block:: python

   from pyscf import gto, mcscf, scf
   from divi.backends import MaestroSimulator
   from divi.qprog.algorithms import UCCSDAnsatz
   from divi.qprog.ensembles.qsci import QSCISolver
   from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer

   mean_field = scf.RHF(
       gto.M(atom="H 0 0 0; H 0 0 0.74", basis="6-31g", verbose=0)
   ).run()
   casci = mcscf.CASCI(mean_field, 2, 2)
   casci.fcisolver = QSCISolver(
       backend=MaestroSimulator(shots=2000),
       optimizer=ScipyOptimizer(ScipyMethod.L_BFGS_B),
       ansatz=UCCSDAnsatz(),
       max_iterations=20,
   )
   casci.kernel()
   print(f"CASCI energy: {casci.e_tot:.6f} Ha")

The solver finds one state and needs restricted integrals.

Next Steps
----------

- API details are in :doc:`../api_reference/qsci`.
- `tutorials/chemistry/qsci_lih.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/chemistry/qsci_lih.py>`_
  seeds QSCI on ``LiH`` from ``QDrift`` time evolution and reports each expansion step
  against exact FCI.
- `tutorials/chemistry/qsci_fcisolver_n2.py <https://github.com/QoroQuantum/divi/blob/main/tutorials/chemistry/qsci_fcisolver_n2.py>`_
  uses ``QSCISolver`` on an N2 active space along its dissociation curve.
