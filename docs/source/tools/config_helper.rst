.. _saved-qoro-defaults:

divi-config-helper: Saved Qoro Service Defaults
===============================================

``divi-config-helper`` is a terminal screen for choosing your default Qoro
Service target and its options. It saves them to a file that every
``QoroService()`` starts from, so your scripts need no
:class:`~divi.backends.JobConfig`, :class:`~divi.backends.MaestroConfig` or
:class:`~divi.backends.DeviceConfig` to run on the target you chose.

It comes with the core package. It needs your ``QORO_API_KEY`` (in a ``.env``
file or the environment, as for :class:`~divi.backends.QoroService`) and a
network connection, because it lists the targets your key can use and the
options each one takes.

.. code-block:: console

   $ divi-config-helper

Choosing a Target
-----------------

The first screen lists every QPU system and simulator cluster your key can use.
QPU systems show their number of QPUs, their largest qubit count, their vendors
and how many QPUs are online; simulator clusters show their tier. A dot marks
your current default.

:kbd:`Enter`
   Make the highlighted target your default and edit its options.

:kbd:`e`
   Edit the highlighted target's options and leave the default as it is.

:kbd:`Escape` or :kbd:`q`
   Quit without saving.

Setting Options
---------------

The next screen lists the options the target takes, with the value you saved,
what it accepts and its default. The highlighted option's explanation is shown
below the table.

* A **QPU system** takes the device options of its vendors, as
  :meth:`~divi.backends.QoroService.fetch_vendor_blueprints` describes them.
  When the system has QPUs from more than one vendor, each option lists every
  vendor's choices and the tightest bounds. The keys that select a device are
  left out, because the QPU system decides which device runs the job.
* A **simulator cluster** takes Maestro's simulator options, the same ones
  :class:`~divi.backends.MaestroConfig` takes. The simulator type, simulation
  type and maximum bond dimension come first; the rest are under the advanced
  options.

Values you saved earlier are shown in green, values you changed are marked
``*``, and options left at their default are dimmed.

:kbd:`Enter`
   Edit the highlighted option. Toggles and options with fixed choices open a
   list; the others take typed text, and an empty value clears the option.

:kbd:`Delete` or :kbd:`Backspace`
   Clear the highlighted option, so the target's own setting applies.

:kbd:`a`
   Show or hide the advanced options. ``divi-config-helper --advanced`` starts
   with them shown.

:kbd:`s`
   Review and save.

:kbd:`Escape`
   Go back to the target list, after confirming if there are unsaved changes.

:kbd:`q`
   Quit, after confirming if there are unsaved changes.

Reviewing and Saving
--------------------

The review shows what saving writes: the default target, each option you
added, changed or cleared, and the equivalent ``QoroService(...)`` call in
Python. A value outside the range or choices the service gives for an option
is listed as one the service will reject jobs with; you can still save it.
:kbd:`Enter` saves, and :kbd:`Escape` returns to the options.

Running ``divi-config-helper`` again starts from what you saved. Choosing a
target of the other kind keeps the other kind's options: saving Maestro
options for a simulator cluster keeps your QPU device options, and the other
way round.

The Saved File
--------------

The defaults are saved as ``qoro.json`` in divi's user configuration folder
(for example ``~/.config/divi/qoro.json`` on Linux), with one section for each
configuration ``QoroService`` takes. It never holds your API key:

.. code-block:: json

   {
     "device_config": {
       "USE_MITIGATION": true
     },
     "job_config": {
       "qpu_system": "my_qpu_system",
       "shots": 500
     },
     "maestro_config": {
       "max_bond_dimension": 64,
       "seed": 7
     }
   }

You can copy the file to another machine whose key can use the same targets. If
it cannot be read, ``divi-config-helper`` tells you on its first screen, and
saving replaces it.

How QoroService Uses It
-----------------------

``QoroService()`` starts from the saved file. Arguments you pass take
precedence:

* A ``job_config`` overrides only the fields you set, so
  ``QoroService(job_config=JobConfig(shots=500))`` keeps the saved target.
* A ``maestro_config`` or ``device_config`` replaces the saved one.
* ``use_saved_defaults=False`` ignores the file.

.. code-block:: python

   from divi.backends import JobConfig, QoroService

   service = QoroService()  # the saved target and options
   more_shots = QoroService(job_config=JobConfig(shots=500))  # saved target, 500 shots
   unsaved = QoroService(use_saved_defaults=False)  # the qoro_maestro cluster

If the file cannot be read, or names a target your key can no longer use,
``QoroService()`` raises a ``ValueError`` naming the file; run
``divi-config-helper`` again to replace it.

See :doc:`../execution_workflows/backends` for configuring
:class:`~divi.backends.QoroService` in code.
