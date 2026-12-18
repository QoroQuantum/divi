QUBO Characterisation Service
=============================

The Qoro **QUBO Characterisation Service** analyses a QUBO or HUBO. It
compares QAOA against a classical baseline on the same problem, states whether
and how to run QAOA, and returns optimised angles. The analysis is classical
and does not use quantum hardware.

Quick Start
-----------

The helper creates a cloud job, waits for it to finish, and returns a
:class:`~divi.backends.characterization.CharacterizationResult`.

.. skip: next

.. code-block:: python

   import numpy as np

   from divi.backends import QoroService
   from divi.backends.characterization import (
       CharacterizationOptions,
       characterize_and_validate,
   )
   from divi.qprog.problems import BinaryOptimizationProblem

   problem = BinaryOptimizationProblem(np.array([[-1, 2], [0, -1]]))

   result = characterize_and_validate(
       problem,
       reference_states=["01", "10"],
       service=QoroService(),
       options=CharacterizationOptions(ansatz={"layers": 2}),
   )

   print(result)  # the summary and every recommendation
   result         # in a notebook: the full HTML report

Set ``QORO_API_KEY`` in the environment or a ``.env`` file first.

``problem`` may also be any :class:`~divi.qprog.problems.QAOAProblem` with a
diagonal cost, such as a :class:`~divi.qprog.problems.MaxCutProblem` or one of
its partitions. ``reference_states`` are candidate bitstrings the report
covers; they are not constraints or a warm start. The service minimises every
submitted objective, so reported energies are costs and lower is better.

Reading the Result
------------------

``result.summary`` is one sentence on whether and how to run QAOA, and
``result.recommendations`` lists the recommendations behind it. In a notebook,
the result renders the full HTML report. The report's sections are exposed as
dictionaries, and shortcuts such as ``recommended_layers``, ``gap_closed``,
``fixed_values`` and ``qaoa_initial_params`` read individual values; see
:class:`~divi.backends.characterization.CharacterizationResult` for all of
them.

Each recommendation is a dict with ``level``, ``topic`` and plain ``text``:

.. skip: next

.. code-block:: python

   for rec in result.recommendations:
       if rec["level"] == "action":
           print(f'{rec["topic"]}: {rec["text"]}')

Characterising a QAOA Program
-----------------------------

:meth:`QAOA.characterize <divi.qprog.algorithms.QAOA.characterize>` moves
the program to ``recommended_layers_for_sampling`` (else
``recommended_layers``) and starts ``run`` from the report's angles:

.. skip: next

.. code-block:: python

   qaoa = QAOA(problem, backend=backend, optimizer=optimizer)
   qaoa.characterize(QoroService(), reference_states=["01", "10"])
   qaoa.run()

:meth:`PartitioningProgramEnsemble.characterize
<divi.qprog.ensembles.PartitioningProgramEnsemble.characterize>` does this for
every partition.

Configuring the Run
-------------------

:class:`~divi.backends.characterization.CharacterizationOptions` sets the
ansatz (layers and mixer), constraint descriptors for feasibility diagnostics
(they do not modify the QUBO), and the qubit count.

Penalties and Constraints
-------------------------

When the problem is built with a penalty, either by passing
:class:`~divi.qprog.problems.LinearConstraint`\ s through ``constraints=``
(see :ref:`linear-constraints`) or with ``penalty=``, divi sends its cost and
penalty separately and the report gains a ``penalty`` section: the penalty
weight thresholds, a recommended weight, and the weight the submitted QUBO
itself uses.

.. skip: next

.. code-block:: python

   problem = BinaryOptimizationProblem(
       cost_terms,
       penalty=penalty_terms,
       penalty_weight=10.0,
   )
   options = CharacterizationOptions(
       constraints=[
           {"type": "max_cardinality", "bound": 3},
           {"type": "inequality", "bound": 10, "weights": {0: 4, 1: 5, 2: 7}},
       ],
   )

The supported constraint types are listed on
:class:`~divi.backends.characterization.CharacterizationOptions`.

Job Lifecycle and Recovery
--------------------------

Submission only queues the job. The convenience helper then polls until the job
is terminal, showing progress, and fetches the report. ``Ctrl-C`` stops the wait
without cancelling the job; its id is logged when the job is created, so you can
fetch it later.

If submission, polling or result retrieval fails after the job was created,
:exc:`~divi.exceptions.CharacterizationSubmitError` carries its ``job_id``, and
:func:`~divi.backends.characterization.get_characterization_result` fetches
that job by id:

.. skip: next

.. code-block:: python

   from divi.backends import QoroService
   from divi.backends.characterization import get_characterization_result
   from divi.exceptions import CharacterizationSubmitError

   try:
       result = characterize_and_validate(
           problem,
           reference_states=reference_states,
           service=QoroService(),
       )
   except CharacterizationSubmitError as exc:
       result = get_characterization_result(exc.job_id, service=QoroService())

A job that ended in a failed, cancelled, timed-out or insufficient-credits
state raises the matching error; see the function's documentation.

Cost
----

Characterisation is priced by variable count. See the
`dashboard <https://dash.qoroquantum.net/>`_ for current tiers.

See Also
--------

* ``tutorials/backends/characterize_maxcut_qubo.py`` for an end-to-end
  MaxCut example.
* :class:`~divi.backends.characterization.CharacterizationResult` for the
  result's sections and shortcuts.
* :class:`~divi.backends.characterization.CharacterizationOptions` for the
  complete configuration schema.
* :doc:`../algorithms/combinatorial_optimisation_qaoa` for the QAOA
  workflow.
