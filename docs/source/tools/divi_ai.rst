divi-ai: AI Coding Assistant
============================

.. important::

   divi-ai is **experimental**. It runs on CPU with small local models, so
   answers may be inaccurate and knowledge is limited to what was indexed at
   build time. Always verify code against the
   `official documentation <https://divi.readthedocs.io/en/latest/>`_.

**divi-ai** is a coding assistant for Divi that runs directly in your terminal.
It answers questions, generates code examples, and explains APIs — all using a
local LLM on your machine. No API keys are required. An internet connection is
needed initially to cache the generation and retrieval models. Once those
models are cached, divi-ai works offline.

Installation
------------

.. code-block:: bash

   pip install "qoro-divi[ai]"

If installation fails due to ``llama-cpp-python``, see
:ref:`Troubleshooting <divi-ai-troubleshooting>` below.

.. _choosing-a-model:

Choosing a Model
----------------

On first launch, an interactive selector lists the available models with their
download size and estimated RAM use. It detects your architecture and RAM and
marks the models that fit with a check mark; the mark is a fit indicator, not a
performance ranking. The ``4b`` model is pre-selected whenever it fits your
system; otherwise the largest fitting model is pre-selected. Larger models
generally give better answers and need more RAM. Run ``divi-ai --reselect-model``
to see the current list.

First Launch
------------

.. code-block:: bash

   divi-ai

On the first run:

1. The interactive model selector opens (arrow keys to navigate, Enter to
   confirm).
2. The selected generation model and the retrieval embedding model are cached.
   The first question may also download the relevance model. Keep the machine
   online until the first question completes successfully.
3. The model and search index are loaded into memory.
4. The TUI opens and you can start asking questions.

Subsequent launches reuse the cached models. The cache location is
platform-dependent and determined by ``platformdirs``. If an upgrade removes
the selected model from the catalogue, divi-ai asks you to choose again. It
does not delete the old model files automatically; obsolete model folders can
be removed from the cache to recover disk space.

Using the Chat Interface
------------------------

Type a question and press Enter to get an answer. The header bar tracks
how much of the model's context window your conversation has used.

* Press **Escape** to cancel generation mid-stream.

Slash Commands
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Command
     - Description
   * - ``/save <file>``
     - Save the last code block to a file (relative to your working directory).
       Automatically runs a syntax check on the saved file.
   * - ``/copy``
     - Copy the last code block to the clipboard.
       Requires ``xclip`` or ``xsel`` on Linux.
   * - ``/check``
     - Syntax-check all Python code blocks from the last response.
   * - ``/retry``
     - Re-run the query (including retrieval) to get a different response.
   * - ``/reset``
     - Clear conversation history and free context window space.
   * - ``/clear``
     - Clear the screen and reset history.
   * - ``/quit``, ``/exit``
     - Exit the TUI.

CLI Options
-----------

.. code-block:: text

   divi-ai [OPTIONS]

``--reselect-model``
   Forget the saved model preference and re-prompt for selection.

``--top-k N``
   Number of documentation chunks retrieved per query (default: 3).
   Higher values use more of the context window.

``--max-tokens N``
   Maximum tokens the model can generate per response (default: 1024).

``--debug``
   Show index loading info and library messages.

``--dev``
   Developer mode: show retrieved chunks, FAISS scores, sources, and
   token generation speed after each response.

.. _divi-ai-troubleshooting:

Troubleshooting
---------------

**llama-cpp-python fails to install**
   ``llama-cpp-python`` has no prebuilt wheels on PyPI, so
   ``pip install`` always downloads the source and compiles it, which requires
   a C++ toolchain. The options are:

   1. **Use a prebuilt CPU wheel from abetlen's index**, when one is available
      for your platform:

      .. code-block:: bash

         pip install "qoro-divi[ai]" \
             --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
             --only-binary=llama-cpp-python

      Divi's dependency constraint selects a compatible version.
      ``--only-binary=llama-cpp-python`` makes pip report an error if the wheel
      index has no compatible build instead of silently compiling that package
      from source.

   2. **If you must build from source**, install a C++ toolchain:

      * **Linux:** ``build-essential`` (Debian/Ubuntu) or equivalent.
      * **macOS:** Xcode Command Line Tools (``xcode-select --install``).
      * **Windows:** Visual Studio Build Tools with the *Desktop
        development with C++* workload. Run ``pip install`` from an
        *x64 Native Tools Command Prompt for VS* so MSVC's ``cl.exe``
        is on ``PATH``.

   .. note::

      **Windows: Strawberry Perl on PATH.** If a Windows source build
      fails and the build log shows ``C:/Strawberry/c/bin/gcc.exe`` or
      any path under ``C:\Strawberry``, CMake is picking up the MinGW
      compiler bundled with Strawberry Perl instead of MSVC. The
      vendored ``llama.cpp`` sources do not build cleanly with that
      toolchain. Either remove ``C:\Strawberry\c\bin`` from ``PATH``
      in the current Command Prompt window, or launch an *x64 Native
      Tools Command Prompt for VS* before running pip.

**"Context window exceeded" / answers cut off mid-sentence**
   The conversation has filled the model's context window. Use ``/reset``
   to clear history.

**Answers seem wrong or hallucinated**
   See the important notice at the top of this page.

.. _divi-ai-dev-tools:

For Contributors
----------------

These commands are for Divi contributors rebuilding or evaluating the
search index. ``build`` indexes the repository's source and documentation, so it
needs a source checkout, and it writes the index to ``divi/ai/_data``. Install
the AI dependencies first with ``uv sync --extra ai`` to pull in only the AI
stack, or ``uv sync --all-extras`` if you are also working on docs, tests, or
other areas that need the full development environment.

.. code-block:: bash

   python -m divi.ai help       # Show commands and workflow overview
   python -m divi.ai build      # Rebuild the FAISS index from source
   python -m divi.ai search     # Interactive search against the index
   python -m divi.ai inspect    # Inspect assembled prompts (no LLM)
   python -m divi.ai eval       # Run eval queries, save results
   python -m divi.ai compare    # Compare two eval runs side-by-side

Typical development workflow:

1. Change source code or docs.
2. ``python -m divi.ai build`` to rebuild the index.
3. ``python -m divi.ai search`` or ``inspect`` to verify retrieval quality.
4. ``divi-ai`` to test end-to-end.

``build`` options:

``--batch-size N``
   Embedding batch size (default: 4). Lower it if ``build`` runs out of
   memory; raise it for throughput at higher peak RAM.

``--threads N``
   Number of threads used to index the documents (default: CPU count minus 2,
   minimum 1).

``--no-cache``
   Embed every chunk from scratch, ignoring and not writing the embedding
   cache.
