Building Documentation
=======================

This guide explains how to build and maintain the Divi documentation.

Install the documentation dependencies with ``uv sync --group docs``. All
builds go through the Makefile in ``docs/``, run from that directory.

Building the Documentation
--------------------------

**Standard Build**

Run ``make clean`` before ``make build``: an incremental build skips unchanged
pages and can hide warnings. ``make build`` treats warnings as errors
(``-W``).

.. code-block:: bash

   cd docs
   make clean
   make build

The built documentation will be available in ``docs/build/html/``.

**Live Development Server**

.. code-block:: bash

   cd docs
   make dev

``make dev`` runs ``sphinx-autobuild``: it rebuilds when files change, reloads
the browser, and opens it. It binds to all interfaces (``--host 0.0.0.0``) on
port 8000; override the port with ``make dev PORT=8080``.

**Serving Built Documentation**

To serve already-built documentation:

.. code-block:: bash

   cd docs
   make serve

Auto-generating API Documentation
---------------------------------

The API documentation is automatically generated from docstrings using `Sphinx's autodoc extension <https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html>`_. When you add or modify docstrings in your code, the documentation will be updated the next time you build.

Key Files
---------

- ``docs/source/conf.py`` - Sphinx configuration
- ``docs/source/index.rst`` - Main documentation index
- ``docs/source/api_reference/`` - Auto-generated API docs
- ``docs/Makefile`` - Build commands

Writing Good Docstrings
-----------------------

Follow these guidelines for docstrings that work well with Sphinx:

1. **Use Google-style or NumPy-style docstrings**
2. **Include type hints** - Sphinx will automatically link them
3. **Document all public methods and classes**

Example:

.. skip: next

.. code-block:: python

   def optimize_circuit(self, circuit: Circuit, method: str = "default") -> Circuit:
       """Optimize a quantum circuit using the specified method.

       Args:
           circuit: The quantum circuit to optimize
           method: Optimization method to use

       Returns:
           The optimized circuit

       Raises:
           ValueError: If the method is not supported
       """
       pass

**Additional Makefile Commands**

The documentation Makefile provides several useful commands:

.. code-block:: bash

   cd docs
   make help          # Show all available commands
   make clean         # Remove all build files
   make test          # Run all quality checks (spelling, linkcheck, coverage)
   make spelling      # Check for spelling errors
   make linkcheck     # Check for broken links
   make coverage      # Run a documentation coverage check
   make open          # Open the built documentation in your browser
   make install       # Install documentation dependencies

Documentation code snippets (Sybil)
-----------------------------------

Python examples in ``*.rst`` files are executed in CI (see the **Build Docs** workflow)
using `Sybil <https://sybil.readthedocs.io/>`_ and ``docs/source/conftest.py``. This
catches stale imports and API drift in the guides.

**Run locally**

.. code-block:: bash

   cd docs
   make test-snippets

By default this runs **all** snippet examples (no early exit). To stop at the first
failure while debugging:

.. code-block:: bash

   make test-snippets-fast

or ``PYTEST_ADDOPTS=-x make test-snippets``.

**Authoring**

- Prefer **runnable** ``.. code-block:: python`` sections. Use ``.. skip: next`` only
  when the block is pseudocode, uses ``...`` placeholders, or needs symbols you do
  not want to wire up yet.
- Keep skipped blocks as ``python`` (not ``text``) for consistent highlighting unless
  the content is not Python at all.
- Shared setup for many pages belongs in ``docs/source/conftest.py`` (namespace
  injection, ceilings on iterations/shots, ``DocStubQoroService`` for cloud examples).
- For ``literalinclude`` from the test suite, point at files that are already run by
  ``pytest`` so examples stay single-sourced.

Pattern quick reference
^^^^^^^^^^^^^^^^^^^^^^^

**Runnable snippet** — Default. Use a normal ``.. code-block:: python`` that runs as
written in the doc test session.

**Invisible setup** — Use ``.. invisible-code-block: python`` (single colon after
``invisible-code-block``; double ``::`` breaks Sybil’s lexer) for shared state between
nearby examples when repeating setup would hurt readability. The code still runs in
Sybil; it is not shown in the built HTML.

**Skip marker** — Use ``.. skip: next`` only for intentionally non-runnable blocks
(pseudocode, placeholders, or examples that are too heavy for CI doc-test budgets).

Finding ``skip`` directives
^^^^^^^^^^^^^^^^^^^^^^^^^^^

List ``skip`` directives by searching ``docs/source`` for the text ``.. skip:``,
for example with ``grep -rn '\.\. skip:' docs/source``.

Invisible snippets
^^^^^^^^^^^^^^^^^^

``execution_workflows/visualization.rst`` uses invisible setup to define shared scan inputs once
and keep later examples short while still runnable.
