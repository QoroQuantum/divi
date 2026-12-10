Backends
========

The ``divi.backends`` module provides interfaces for running quantum circuits on
different backends, from local simulators to cloud-based quantum hardware.

All backends implement the :class:`~divi.backends.CircuitRunner` interface,
providing a consistent API for circuit execution. This abstraction allows
switching between different execution environments without changing quantum
program code.

All :meth:`~divi.backends.CircuitRunner.submit_circuits` methods return an
:class:`~divi.backends.ExecutionResult` object, which provides a unified
interface for handling both synchronous and asynchronous backend responses.

.. automodapi:: divi.backends
   :no-heading:
   :no-inheritance-diagram:
   :no-inherited-members:
   :include-all-objects:
   :skip: DeviceConfig
   :skip: JobConfig
   :skip: MaestroConfig
   :skip: QPU
   :skip: QPUSystem
   :skip: SimulatorCluster

Configuration and Targets
-------------------------

.. autopydantic_model:: divi.backends.JobConfig
   :members:

.. autopydantic_model:: divi.backends.DeviceConfig
   :members:

.. autopydantic_model:: divi.backends.MaestroConfig
   :members:

.. autopydantic_model:: divi.backends.QPU
   :members:

.. autopydantic_model:: divi.backends.QPUSystem
   :members:

.. autopydantic_model:: divi.backends.SimulatorCluster
   :members:

Characterisation
----------------

The ``divi.backends.characterization`` module provides QUBO/HUBO
characterisation and validation helpers that submit through
:class:`~divi.backends.QoroService`.

.. automodapi:: divi.backends.characterization
   :no-heading:
   :no-inheritance-diagram:
   :no-inherited-members:
   :include-all-objects:
   :skip: CharacterizationAnsatz
   :skip: CharacterizationConstraint
   :skip: CharacterizationOptions

.. autopydantic_model:: divi.backends.characterization.CharacterizationOptions
   :members:

.. autopydantic_model:: divi.backends.characterization.CharacterizationAnsatz
   :members:

.. autopydantic_model:: divi.backends.characterization.CharacterizationConstraint
   :members:
