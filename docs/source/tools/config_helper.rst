.. _saved-qoro-defaults:

divi-config-helper: Saved Qoro Service Defaults
===============================================

``divi-config-helper`` chooses your default Qoro Service target and its
options, and saves them to a file every ``QoroService()`` starts from.

.. code-block:: console

   $ divi-config-helper

It needs:

* an interactive terminal (not a notebook cell or script; there, pass the
  configurations to ``QoroService``);
* a network connection;
* ``QORO_API_KEY``, from the environment or a ``.env`` file in the working
  folder or a parent.

Choosing a Target
-----------------

The first screen lists the QPU systems and simulator clusters your key can use:
for a QPU system, its devices, largest qubit count, vendors and which devices
are online; for a simulator cluster, its tier. A dot marks the target
``QoroService()`` uses now: your saved default, or ``qoro_maestro`` if none is
saved.

:kbd:`Enter`
   Make the target your default and edit its options.

:kbd:`e`
   Edit the options of the target's kind; keep the default.

:kbd:`Escape` or :kbd:`q`
   Quit without saving.

Setting Options
---------------

Options are one set per target kind, as ``QoroService`` takes them:

* **QPU systems**: one ``device_config`` for every QPU system on your account,
  with the device options of all their vendors, from
  :meth:`~divi.backends.QoroService.fetch_vendor_blueprints`. Each QPU reads
  only its vendor's keys; the Vendors column shows which vendors take each
  option, and the Allowed column shows each vendor's rules where they differ.
  Advanced options are grouped by category. Device-selection keys are left out.
* **Simulator clusters**: one ``maestro_config`` for every simulator cluster,
  with Maestro's options as :class:`~divi.backends.MaestroConfig` takes them.

Green values are saved, ``*`` marks a change, ``!`` in red marks a saved value
the service no longer accepts (fix or clear it to save), and dimmed options are
at their default. Advanced options with a value are always listed.

The editor refuses a value no vendor accepts, or that Maestro refuses with your
other Maestro options, and says why.

:kbd:`Enter`
   Edit the option. An empty value clears it.

:kbd:`Delete` or :kbd:`Backspace`
   Clear the option.

:kbd:`a`
   Show or hide the advanced options (``--advanced`` starts with them shown).

:kbd:`s`
   Review and save.

:kbd:`Escape`
   Back to the targets, confirming unsaved changes.

:kbd:`q`
   Quit, confirming unsaved changes or a new default.

Reviewing and Saving
--------------------

The review lists the default target, each changed option, the vendors whose
QPUs will refuse a value, and the equivalent ``QoroService(...)`` call.
:kbd:`Enter` saves and quits; :kbd:`Escape` returns to the options. Rules that
span several options are checked when a job starts.

The exit status is 1 if the last save failed, otherwise 0. Saving one target
kind keeps the other kind's options.

The Saved File
--------------

``qoro.json`` in divi's user configuration folder (``~/.config/divi`` on
Linux), one section per ``QoroService`` configuration, never the API key:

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
       "seed": 7,
       "simulation_type": "MatrixProductState"
     }
   }

It can be copied to a machine whose key uses the same targets. An unreadable
file is reported on the first screen and replaced on save.

How QoroService Uses It
-----------------------

* Each saved section is the default for the argument of the same name; a
  config you pass replaces it.
* ``use_saved_defaults=False``, or passing all three configs, skips the file.
* With no saved ``job_config``, the target is ``qoro_maestro``.
* The sections in use are logged at INFO (see
  :func:`divi.reporting.enable_logging`).
* An unreadable file, or a target your key can no longer use, raises a
  ``ValueError`` naming the file.

To change one saved value:

.. code-block:: python

   from divi.backends import QoroService

   service = QoroService()
   service.job_config = service.job_config.override(shots=500)

See :doc:`../execution_workflows/backends` for configuring
:class:`~divi.backends.QoroService` in code.
