.. _saved-qoro-defaults:

divi-config-helper: Saved Qoro Service Defaults
===============================================

``divi-config-helper`` is a terminal screen for choosing your default Qoro
Service target and its options. It saves them to a file that every
``QoroService()`` starts from, so your scripts need no
:class:`~divi.backends.JobConfig`, :class:`~divi.backends.MaestroConfig` or
:class:`~divi.backends.DeviceConfig` to run on the target you chose.

It comes with the core package and needs a network connection and your
``QORO_API_KEY``, read as :class:`~divi.backends.QoroService` reads it: from the
environment, or else from a ``.env`` file in the working folder or a parent.
It needs an interactive terminal, so it does not run from a notebook cell or a
script; there, pass the configurations to ``QoroService`` instead.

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
   Quit, after confirming if there are unsaved changes or a new default target.

Reviewing and Saving
--------------------

The review shows what saving writes: the default target, each option you
added, changed or cleared, and the equivalent ``QoroService(...)`` call in
Python. A value outside the range or choices the service gives for an option
is listed as one the service will reject jobs with; you can still save it.
:kbd:`Enter` saves to the file and quits, and :kbd:`Escape` returns to the
options. The exit status is 1 if the last attempt to save failed, and 0
otherwise.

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

Each saved section is the default for the ``QoroService`` argument of the same
name: a ``job_config``, ``maestro_config`` or ``device_config`` you pass is
used instead of the saved one, and ``use_saved_defaults=False`` ignores the
file. Without a saved ``job_config``, the ``qoro_maestro`` cluster is the
target. To change one saved value and keep the rest, use ``override``:

.. code-block:: python

   from divi.backends import QoroService

   service = QoroService()
   service.job_config = service.job_config.override(shots=500)

The saved sections a service uses are logged at INFO; call
:func:`divi.reporting.enable_logging` before creating it to see them. If the
file cannot be read, or names a target your key can no longer use,
``QoroService()`` raises a ``ValueError`` naming the file and how to fix it.

See :doc:`../execution_workflows/backends` for configuring
:class:`~divi.backends.QoroService` in code.
