Optimizers
==========

Divi provides multiple optimisation strategies for quantum algorithm parameter
tuning, from classical gradient-based methods to quantum-inspired approaches.

.. automodapi:: divi.qprog.optimizers
   :headings: ~^
   :no-main-docstr:
   :no-inheritance-diagram:
   :no-inherited-members:
   :include-all-objects:
   :skip: OptimizerState, QNGOptimizer, QNSPSAOptimizer, QUIVEROptimizer, SPSAOptimizer

.. autopydantic_model:: divi.qprog.optimizers.OptimizerState
   :members:

Optimizers with Shared Implementations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These optimizers share their SPSA configuration or metric handling with
sibling optimizers; the members below are documented on each class.

.. currentmodule:: divi.qprog.optimizers

.. autoclass:: QNGOptimizer
   :members:
   :inherited-members: Optimizer
   :show-inheritance:

.. autoclass:: QNSPSAOptimizer
   :members:
   :inherited-members: Optimizer
   :show-inheritance:

.. autoclass:: QUIVEROptimizer
   :members:
   :inherited-members: Optimizer
   :show-inheritance:

.. autoclass:: SPSAOptimizer
   :members:
   :inherited-members: Optimizer
   :show-inheritance:

.. automodapi:: divi.qprog.optimizers.metrics
   :headings: ~^
   :no-inheritance-diagram:
   :no-inherited-members:
   :include-all-objects:
