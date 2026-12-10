Problems
========

QAOA and related solvers accept a :class:`~divi.qprog.problems.QAOAProblem`
instance that encapsulates the optimisation objective, mixer, initial state,
and solution decoding. Divi provides concrete classes for common graph and
binary optimisation problems.

:class:`~divi.qprog.algorithms.VQE` instead takes a
:class:`~divi.qprog.problems.HamiltonianProblem` — a qubit Hamiltonian plus
optional electron counts — or its subclass
:class:`~divi.qprog.problems.MolecularProblem`, built from spatial-orbital
integrals or a molecule via
:meth:`~divi.qprog.problems.MolecularProblem.from_molecule`.
:class:`~divi.qprog.ensembles.VQEHyperparameterSweep` sweeps over either
problem type via its ``problems`` argument.
:class:`~divi.qprog.ensembles.lassqd.LASSQD` requires a
:class:`~divi.qprog.problems.MolecularProblem` built with ``from_molecule``
from a PySCF input, since it re-optimises molecular orbitals in the
atomic-orbital basis that only that constructor path retains.

.. automodapi:: divi.qprog.problems
   :headings: ~^
   :no-main-docstr:
   :no-inheritance-diagram:
   :no-inherited-members:
   :include-all-objects:
   :skip: MaxCliqueProblem, MaxIndependentSetProblem, MinVertexCoverProblem, PortfolioAllocationProblem, PortfolioSelectionProblem

Problems with Shared Implementations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These problems share their constructor, properties and methods with sibling
problems; the members below are documented on each class.

.. currentmodule:: divi.qprog.problems

.. autoclass:: MaxCliqueProblem
   :members:
   :inherited-members: GraphProblemBase
   :show-inheritance:

.. autoclass:: MaxIndependentSetProblem
   :members:
   :inherited-members: GraphProblemBase
   :show-inheritance:

.. autoclass:: MinVertexCoverProblem
   :members:
   :inherited-members: GraphProblemBase
   :show-inheritance:

.. autoclass:: PortfolioAllocationProblem
   :members:
   :inherited-members: BinaryOptimizationProblem
   :show-inheritance:

.. autoclass:: PortfolioSelectionProblem
   :members:
   :inherited-members: BinaryOptimizationProblem
   :show-inheritance:
