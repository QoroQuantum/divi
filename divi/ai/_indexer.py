# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Document chunking, embedding, and FAISS index management.

Two workflows:

1. **CI / developer** — ``build_index()`` scans the local repo, chunks and
   embeds the docs, and writes ``vectors.faiss`` + ``chunks.json`` to an
   output directory.  These files are then published to HuggingFace Hub.
2. **End-user** — ``load_index()`` reads the pre-built files shipped
   in the ``divi/ai/_data/`` package directory.

Chunking strategies:
- ``.py`` files are parsed with :mod:`ast` to extract function / class
  docstrings with their signatures (structured, noise-free).
- ``.rst`` / ``.md`` files use character-based chunking at ~1024 chars.
- Every chunk is prefixed with its source path for embedding context.
"""

import ast
import hashlib
import json
import os
import re
import subprocess
import tomllib
import zipfile
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import faiss
import numpy as np
from docutils.frontend import get_default_settings
from docutils.nodes import section, system_message, title
from docutils.parsers.rst import Parser as RstParser
from docutils.utils import new_document
from fastembed import TextEmbedding
from rich.console import Console
from rich.progress import track

from divi._optional import import_optional

from ._retriever import SearchStack
from ._retriever import tokenize as _bm25_tokenize
from ._types import ChunkMeta, display_path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-base-code"
CHUNK_SIZE = 1024  # characters for docs (approximate token proxy)
CHUNK_OVERLAP = 128
MIN_CHUNK_LENGTH = 50  # skip chunks shorter than this

# Bump to invalidate every cached embedding when the embed input changes shape
# without any of the constants above changing.
_EMBED_CACHE_VERSION = 1

EXTENSIONS = {".py", ".rst", ".md"}

# Files and directories to exclude from indexing — they add noise without
# providing useful user-facing content.
SKIP_NAMES = {
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "README.md",
    "CONTRIBUTING.md",
    "AGENTS.md",
    "divi_ai.rst",
}
SKIP_PREFIXES = ("test_", "conftest")
INCLUDE_DIRS = {"divi", "docs", "tutorials", "tests"}


# Sections to skip — they contain navigation links but no substance
SKIP_SECTIONS = {
    "see also",
    "next steps",
    "references",
    "contents",
    "table of contents",
    "indices and tables",
}

# Markdown: # Header
_MD_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$")
# TOML: [section] or [[array-of-tables]]
_TOML_SECTION_RE = re.compile(r"^\[{1,2}([^\]]+)\]{1,2}\s*$")
# Docutils noise: system messages + role-resolution chatter
_DOCUTILS_NOISE_RE = re.compile(
    r"(^/.+\.rst:\d+: \(.+\) .+$)|(^Trying \".*\" as canonical role name\.\s*$)",
    re.MULTILINE,
)
# Chunk prefix lines added for display: [Source: ...] or [Module: ...]
_EMBED_PREFIX_RE = re.compile(r"^\[(Source|Module|Function|Class): ([^\]]+)\]\n?")


def _strip_embed_prefix(text: str) -> str:
    """Strip the structural prefix label but keep the discriminating identifier.

    Replaces ``[Label: <identifier>]`` with just ``<identifier>``. The label
    words (``Source``, ``Module``, ``Function``, ``Class``) and the brackets
    are uniform across all chunks — they inflated cosine similarity for any
    query against any chunk. The *identifier* (qualified symbol name or
    section title) is the actually-discriminating part and binds the chunk
    to topic-specific queries (e.g. ``ZNE`` for a chunk about Zero Noise
    Extrapolation). For Source chunks with a section, the file path is
    dropped — those path components identify a documentation category rather
    than the topic, while the section title is discriminating.
    """
    m = _EMBED_PREFIX_RE.match(text)
    if not m:
        return text.strip()
    label = m.group(1)
    inside = m.group(2)

    if label == "Source" and " § " in inside:
        kept = inside.split(" § ", 1)[1]
    else:
        kept = inside

    rest = text[m.end() :]
    return f"{kept}\n{rest}".strip() if rest else kept.strip()


def _chunk_text(text: str, source_file: str) -> list[ChunkMeta]:
    """Split docs into section-aware chunks.

    RST files are parsed with ``docutils`` for accurate section extraction.
    Markdown files use header-based splitting.  TOML files are split on
    ``[section]`` headers.  Navigation-only sections are skipped.  Long
    sections are split with character-based overlap.

    Each chunk is prefixed with ``[Source: <path> § <section>]``.
    """
    if source_file.endswith(".rst"):
        return _chunk_rst(text, source_file)
    if source_file.endswith(".toml"):
        return _chunk_toml(text, source_file)
    return _chunk_markdown(text, source_file)


def _chunk_rst(text: str, source_file: str) -> list[ChunkMeta]:
    """Parse RST with docutils and extract sections as chunks."""
    short_path = display_path(source_file)
    parser = RstParser()
    settings = get_default_settings(RstParser)
    settings.report_level = 4  # SEVERE — suppress Sphinx-role warnings
    settings.halt_level = 5
    doc = new_document(source_file, settings)
    parser.parse(text, doc)

    chunks: list[ChunkMeta] = []
    lines = text.splitlines(keepends=True)

    for node in doc.findall(section):
        title_node = node.next_node(title)
        section_title = title_node.astext() if title_node else None

        if section_title and section_title.lower().strip() in SKIP_SECTIONS:
            continue

        # Extract text, skipping child sections and system messages
        section_text = "\n".join(
            child.astext()
            for child in node.children
            if not isinstance(child, (section, system_message))
        ).strip()
        section_text = _DOCUTILS_NOISE_RE.sub("", section_text).strip()

        if not section_text or len(section_text) < MIN_CHUNK_LENGTH:
            continue

        start_line = node.line or 1
        end_line = min(start_line + section_text.count("\n") + 5, len(lines))

        if section_title:
            prefix = f"[Source: {short_path} § {section_title}]\n"
        else:
            prefix = f"[Source: {short_path}]\n"

        if len(section_text) <= CHUNK_SIZE:
            chunks.append(
                ChunkMeta(
                    text=prefix + section_text,
                    source_file=source_file,
                    start_line=start_line,
                    end_line=end_line,
                )
            )
        else:
            section_lines = section_text.splitlines(keepends=True)
            _split_long_section(section_lines, prefix, source_file, start_line, chunks)

    # Fallback: no sections found → chunk whole file
    if not chunks:
        prefix = f"[Source: {short_path}]\n"
        if len(text) <= CHUNK_SIZE:
            chunks.append(
                ChunkMeta(
                    text=prefix + text.strip(),
                    source_file=source_file,
                    start_line=1,
                    end_line=len(lines),
                )
            )
        else:
            _split_long_section(lines, prefix, source_file, 1, chunks)

    return chunks


def _chunk_by_headers(
    text: str,
    source_file: str,
    header_re: re.Pattern[str],
    title_group: int,
    *,
    skip_sections: set[str] | None = None,
) -> list[ChunkMeta]:
    """Split text into chunks by matching header lines with *header_re*.

    Parameters
    ----------
    header_re:
        Compiled regex whose match on a stripped line signals a new section.
    title_group:
        Which capture group in *header_re* contains the section title.
    skip_sections:
        Optional set of lowercased section titles to skip entirely.
    """
    short_path = display_path(source_file)
    lines = text.splitlines(keepends=True)
    chunks: list[ChunkMeta] = []

    sections: list[tuple[str | None, int, int]] = []
    current_title: str | None = None
    current_start = 0

    for i, line in enumerate(lines):
        m = header_re.match(line.strip())
        if m:
            if i > current_start:
                sections.append((current_title, current_start, i - 1))
            current_title = m.group(title_group).strip()
            current_start = i

    if current_start < len(lines):
        sections.append((current_title, current_start, len(lines) - 1))

    for section_title, start, end in sections:
        if (
            skip_sections
            and section_title
            and section_title.lower().strip() in skip_sections
        ):
            continue

        section_lines = lines[start : end + 1]
        section_text = "".join(section_lines).strip()
        if not section_text or len(section_text) < MIN_CHUNK_LENGTH:
            continue

        if section_title:
            prefix = f"[Source: {short_path} § {section_title}]\n"
        else:
            prefix = f"[Source: {short_path}]\n"

        if len(section_text) <= CHUNK_SIZE:
            chunks.append(
                ChunkMeta(
                    text=prefix + section_text,
                    source_file=source_file,
                    start_line=start + 1,
                    end_line=end + 1,
                )
            )
        else:
            _split_long_section(section_lines, prefix, source_file, start + 1, chunks)

    return chunks


def _chunk_markdown(text: str, source_file: str) -> list[ChunkMeta]:
    """Split Markdown by header lines."""
    return _chunk_by_headers(
        text,
        source_file,
        _MD_HEADER_RE,
        title_group=2,
        skip_sections=SKIP_SECTIONS,
    )


def _chunk_toml(text: str, source_file: str) -> list[ChunkMeta]:
    """Split a TOML file by ``[section]`` headers."""
    return _chunk_by_headers(
        text,
        source_file,
        _TOML_SECTION_RE,
        title_group=1,
    )


def _split_long_section(
    lines: list[str],
    prefix: str,
    source_file: str,
    base_line: int,
    chunks: list[ChunkMeta],
) -> None:
    """Split a long section into overlapping chunks."""
    buf: list[str] = []
    buf_chars = 0
    start_line = base_line

    for i, line in enumerate(lines):
        buf.append(line)
        buf_chars += len(line)

        if buf_chars >= CHUNK_SIZE:
            chunks.append(
                ChunkMeta(
                    text=prefix + "".join(buf),
                    source_file=source_file,
                    start_line=start_line,
                    end_line=base_line + i,
                )
            )
            # Overlap
            overlap_chars = 0
            overlap_start = len(buf)
            while overlap_start > 0 and overlap_chars < CHUNK_OVERLAP:
                overlap_start -= 1
                overlap_chars += len(buf[overlap_start])

            buf = buf[overlap_start:]
            buf_chars = sum(len(line) for line in buf)
            start_line = base_line + i - len(buf) + 1

    if buf:
        chunks.append(
            ChunkMeta(
                text=prefix + "".join(buf),
                source_file=source_file,
                start_line=start_line,
                end_line=base_line + len(lines) - 1,
            )
        )


# ---------------------------------------------------------------------------
# Chunking — Python (.py) via AST
# ---------------------------------------------------------------------------


def _extract_python_units(text: str, source_file: str) -> list[ChunkMeta]:
    """Parse a Python file and extract function/class units as chunks.

    Each unit contains the fully qualified name, signature, and docstring.
    This avoids indexing noisy raw code like import blocks, constant
    definitions, and license headers.

    Parameters
    ----------
    text:
        The full Python file content.
    source_file:
        Path string stored in the chunk metadata.

    Returns
    -------
    list[ChunkMeta]
        One chunk per documented function, class, or module docstring.
    """
    try:
        tree = ast.parse(text, filename=source_file)
    except SyntaxError:
        return []

    # Derive a module-style path: divi/pipeline/_core.py → divi.pipeline._core
    short_path = display_path(source_file)
    module_path = short_path.replace("/", ".").removesuffix(".py")

    chunks: list[ChunkMeta] = []

    # Module-level docstring — enriched with defined symbols
    module_doc = ast.get_docstring(tree)
    if module_doc:
        # Collect top-level public names to make the chunk more specific
        symbols = [
            node.name
            for node in tree.body
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and not node.name.startswith("_")
        ]

        chunk_text = f"[Module: {module_path}]\n{module_doc}"
        if symbols:
            chunk_text += f"\nDefines: {', '.join(symbols)}"

        chunks.append(
            ChunkMeta(
                text=chunk_text,
                source_file=source_file,
                start_line=1,
                end_line=tree.body[0].end_lineno or 1,
            )
        )

    method_nodes = {
        child
        for cls_node in ast.walk(tree)
        if isinstance(cls_node, ast.ClassDef)
        for child in cls_node.body
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            _extract_class(node, module_path, source_file, chunks)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            # Only top-level functions (methods are handled inside _extract_class)
            if node not in method_nodes:
                _extract_function(node, module_path, source_file, chunks)

    # Capture `if __name__ == "__main__"` blocks — these contain runnable
    # examples (especially in tutorials) that are critical for code queries.
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        ):
            is_tutorial = "tutorial" in source_file.lower()
            if is_tutorial:
                # For tutorials, include the ENTIRE file (imports + main
                # block) so the model sees correct import paths.
                block_text = text.strip()
                start, end = 1, len(text.splitlines())
            else:
                start = node.lineno
                end = node.end_lineno or start
                block_text = "\n".join(text.splitlines()[max(0, start - 1) : end])

            if len(block_text) >= MIN_CHUNK_LENGTH:
                label = "Example" if is_tutorial else "Module"
                chunks.append(
                    ChunkMeta(
                        text=f"[{label}: {short_path}]\n{block_text}",
                        source_file=source_file,
                        start_line=start,
                        end_line=end,
                    )
                )

    return chunks


def _extract_class(
    node: ast.ClassDef,
    module_path: str,
    source_file: str,
    chunks: list[ChunkMeta],
) -> None:
    """Extract a class and its methods as chunks."""
    qualified = f"{module_path}.{node.name}"
    class_doc = ast.get_docstring(node)

    # Build class header: name + bases + docstring
    bases = [_name_of(b) for b in node.bases]
    bases_str = f"({', '.join(bases)})" if bases else ""
    header = f"[Class: {qualified}]\nclass {node.name}{bases_str}:"

    if class_doc:
        header += f'\n    """{class_doc}"""'

    chunks.append(
        ChunkMeta(
            text=header,
            source_file=source_file,
            start_line=node.lineno,
            end_line=node.end_lineno or node.lineno,
        )
    )

    # Extract documented methods
    for child in node.body:
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            _extract_function(child, qualified, source_file, chunks)


def _extract_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    parent_path: str,
    source_file: str,
    chunks: list[ChunkMeta],
) -> None:
    """Extract a function/method as a chunk (signature + docstring)."""
    doc = ast.get_docstring(node)
    if not doc:
        return  # Skip undocumented functions — not useful for RAG

    qualified = f"{parent_path}.{node.name}"
    sig = _get_signature(node)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"

    chunk_text = f"[Function: {qualified}]\n{prefix} {node.name}{sig}:\n"
    chunk_text += f'    """{doc}"""'

    chunks.append(
        ChunkMeta(
            text=chunk_text,
            source_file=source_file,
            start_line=node.lineno,
            end_line=node.end_lineno or node.lineno,
        )
    )


def _get_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Reconstruct a function's parameter signature from the AST.

    Includes type annotations when present so that retrieved chunks
    show the expected types (e.g. ``method: ScipyMethod`` rather than
    just ``method``).
    """
    args = node.args
    parts: list[str] = []

    # positional args
    for arg in args.args:
        parts.append(_annotated_arg(arg))

    # *args
    if args.vararg:
        parts.append(f"*{_annotated_arg(args.vararg)}")
    elif args.kwonlyargs:
        parts.append("*")

    # keyword-only args
    for arg in args.kwonlyargs:
        parts.append(_annotated_arg(arg))

    # **kwargs
    if args.kwarg:
        parts.append(f"**{_annotated_arg(args.kwarg)}")

    return f"({', '.join(parts)})"


def _annotated_arg(arg: ast.arg) -> str:
    """Return ``name: Type`` if the argument has an annotation, else just ``name``."""
    if arg.annotation is not None:
        return f"{arg.arg}: {_format_annotation(arg.annotation)}"
    return arg.arg


def _format_annotation(node: ast.expr) -> str:
    """Convert an annotation AST node to a readable string."""
    if isinstance(node, ast.Constant):
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_format_annotation(node.value)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return f"{_format_annotation(node.value)}[{_format_annotation(node.slice)}]"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return f"{_format_annotation(node.left)} | {_format_annotation(node.right)}"
    if isinstance(node, ast.Tuple):
        return ", ".join(_format_annotation(e) for e in node.elts)
    if isinstance(node, ast.List):
        return "[" + ", ".join(_format_annotation(e) for e in node.elts) + "]"
    # Fallback: try ast.unparse (Python 3.9+), else dump
    try:
        return ast.unparse(node)
    except AttributeError:
        return ast.dump(node)


def _name_of(node: ast.expr) -> str:
    """Get a readable name from an AST expression (for base classes)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_name_of(node.value)}.{node.attr}"
    return "..."


# ---------------------------------------------------------------------------
# Chunking — Test files (.py under tests/)
# ---------------------------------------------------------------------------

MAX_TEST_CHUNK_CHARS = 1500


MAX_IMPORT_BLOCK_CHARS = 400


def _extract_import_block(lines: list[str]) -> str:
    """Extract the import block from the top of a Python file.

    Capped at :data:`MAX_IMPORT_BLOCK_CHARS` to avoid bloating chunks
    with test files that import dozens of symbols.
    """
    import_lines: list[str] = []
    in_docstring: str | None = None
    for line in lines:
        stripped = line.strip()

        # Track multi-line docstrings so we skip all their lines.
        if in_docstring is not None:
            if in_docstring in stripped:
                in_docstring = None
            continue

        if stripped.startswith(('"""', "'''")):
            marker = stripped[:3]
            # Single-line docstring: """text""" — skip this line only.
            if stripped.count(marker) >= 2:
                continue
            # Opening of a multi-line docstring.
            in_docstring = marker
            continue

        if stripped.startswith(("import ", "from ", "#")) or stripped == "":
            import_lines.append(line)
        else:
            break
    result = "".join(import_lines).strip()
    if len(result) > MAX_IMPORT_BLOCK_CHARS:
        # Keep only the first N chars, ending at a line boundary
        truncated = result[:MAX_IMPORT_BLOCK_CHARS]
        last_newline = truncated.rfind("\n")
        if last_newline > 0:
            result = truncated[:last_newline]
    return result


def _extract_test_usage(text: str, source_file: str) -> list[ChunkMeta]:
    """Extract test functions as usage-example chunks.

    Unlike :func:`_extract_python_units`, this extracts **full function
    bodies** because test functions demonstrate real API usage patterns.

    Parameters
    ----------
    text:
        The full Python file content.
    source_file:
        Path string stored in the chunk metadata.

    Returns
    -------
    list[ChunkMeta]
        One chunk per test function (skipping overly long ones).
    """
    try:
        tree = ast.parse(text, filename=source_file)
    except SyntaxError:
        return []

    lines = text.splitlines(keepends=True)
    file_imports = _extract_import_block(lines)

    short_path = display_path(source_file)

    chunks: list[ChunkMeta] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if not node.name.startswith("test_"):
            continue

        start = node.lineno
        end = node.end_lineno or start
        func_text = "".join(lines[max(0, start - 1) : end])

        if len(func_text) > MAX_TEST_CHUNK_CHARS:
            continue

        # Heuristic: skip heavily-mocked tests (not good usage examples)
        if func_text.count("mocker.patch") + func_text.count("mocker.spy") > 2:
            continue

        prefix = f"[Test: {short_path}::{node.name}]\n"
        chunk_text = prefix
        if file_imports:
            chunk_text += file_imports + "\n\n"
        chunk_text += func_text.strip()

        chunks.append(
            ChunkMeta(
                text=chunk_text,
                source_file=source_file,
                start_line=start,
                end_line=end,
                chunk_type="test",
            )
        )

    return chunks


# ---------------------------------------------------------------------------
# File scanning
# ---------------------------------------------------------------------------


def _is_noise_file(path: Path) -> bool:
    """Whether *path* is excluded on its own name, wherever it sits."""
    if path.name in SKIP_NAMES:
        return True
    is_test_file = "tests" in path.parts
    # Only apply SKIP_PREFIXES to non-test files (we want test_*.py)
    if not is_test_file and path.stem.startswith(SKIP_PREFIXES):
        return True
    return any(part in {"__pycache__", "_build", ".git"} for part in path.parts)


def _in_included_dirs(path: Path) -> bool:
    """Whether a root-relative *path* sits under an indexable top-level directory."""
    parts = path.parts
    if not any(part in INCLUDE_DIRS for part in parts):
        return False
    # Skip the AI module itself — it's the chatbot, not library documentation
    return not (
        "divi" in parts
        and "ai" in parts
        and parts.index("ai") == parts.index("divi") + 1
    )


def _should_skip(path: Path) -> bool:
    """Return ``True`` if *path* should be excluded from a directory scan.

    ``path`` must be relative to the scanned root: the directory checks match
    against its components, and an absolute path carries the checkout's own
    directory names — a checkout named ``divi`` would satisfy them for free.
    """
    return _is_noise_file(path) or not _in_included_dirs(path)


def _collect_files(source_dirs: list[Path]) -> list[Path]:
    """Collect indexable files from *source_dirs*, respecting ``.gitignore``.

    Uses ``git ls-files`` so the skip list stays in sync with ``.gitignore``
    automatically.  Falls back to a simple recursive walk if ``git`` is
    unavailable or the directory is not inside a repository.
    """
    files: list[Path] = []
    for base in source_dirs:
        if base.is_file():
            # A named file is an explicit request, so only the name-based
            # exclusions apply — the top-level allowlist scopes walks.
            if base.suffix in EXTENSIONS and not _is_noise_file(Path(base.name)):
                files.append(base)
            continue

        try:
            result = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                cwd=str(base),
                capture_output=True,
                text=True,
                check=True,
            )
            for rel in result.stdout.splitlines():
                path = base / rel
                if (
                    path.is_file()
                    and path.suffix in EXTENSIONS
                    and not _should_skip(Path(rel))
                ):
                    files.append(path)
        except (subprocess.CalledProcessError, FileNotFoundError):
            # git not available or not a repo — fall back to simple walk
            for path in sorted(base.rglob("*")):
                if (
                    path.is_file()
                    and path.suffix in EXTENSIONS
                    and not _should_skip(path.relative_to(base))
                ):
                    files.append(path)

    # Always include pyproject.toml for project metadata (Python version, etc.)
    for base in source_dirs:
        pyproject = base / "pyproject.toml"
        if pyproject.is_file() and pyproject not in files:
            files.append(pyproject)

    return files


# ---------------------------------------------------------------------------
# Index building (CI / developer)
# ---------------------------------------------------------------------------


def _embed_cache_salt() -> str:
    """Fingerprint what produces a vector, beyond the chunk text itself.

    A cache carrying a different salt is discarded rather than reused — a
    vector produced by another model or another version of the embedding
    library is wrong, not merely stale, and mixing it with freshly embedded
    rows would corrupt retrieval silently. Chunker settings need no entry
    here: the cache key is the digest of the final chunk text, so any
    chunking change already changes the key.
    """
    try:
        fastembed_version = metadata.version("fastembed")
    except metadata.PackageNotFoundError:
        fastembed_version = "unknown"

    parts = (
        EMBEDDING_MODEL,
        fastembed_version,
        str(_EMBED_CACHE_VERSION),
    )
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _load_embed_cache(path: Path | None) -> dict[str, np.ndarray]:
    """Load ``digest -> vector`` from *path*, or return empty on any mismatch."""
    if path is None or not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["salt"]) != _embed_cache_salt():
                return {}
            keys = data["keys"]
            vectors = data["vectors"]
            if len(keys) != len(vectors):
                return {}
            return {str(k): v for k, v in zip(keys, vectors)}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return {}


def _save_embed_cache(path: Path, entries: dict[str, np.ndarray]) -> None:
    """Write *entries* to *path* atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(entries)
    stacked = (
        np.stack([entries[k] for k in keys]).astype(np.float32, copy=False)
        if keys
        else np.empty((0, 0), dtype=np.float32)
    )
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            salt=np.array(_embed_cache_salt()),
            keys=np.array(keys, dtype=np.str_),
            vectors=stacked,
        )
    tmp.replace(path)


def build_index(
    source_dirs: list[Path],
    output_dir: Path,
    batch_size: int = 16,
    threads: int | None = None,
    cache_path: Path | None = None,
) -> tuple[faiss.IndexFlatIP, list[ChunkMeta]]:
    """Build a FAISS index from source files and write it to *output_dir*.

    This is intended for CI or local development — the output files
    (``vectors.faiss`` and ``chunks.json``) are shipped in the
    ``divi/ai/_data/`` package directory.

    Parameters
    ----------
    source_dirs:
        Directories (and individual files) to scan.
    output_dir:
        Directory to write the index files into.
    cache_path:
        Optional ``.npz`` cache of previously computed embeddings, keyed by
        chunk-text digest. Chunks whose text is unchanged since the last
        build are reused instead of re-embedded, and the file is rewritten
        holding exactly the chunks of this build. ``None`` disables it.

    Returns
    -------
    tuple[faiss.IndexFlatIP, list[ChunkMeta]]
        The FAISS inner-product index and the corresponding chunk metadata.
    """
    files = _collect_files(source_dirs)

    # Chunk all files — route by extension
    all_chunks: list[ChunkMeta] = []
    py_count = 0
    doc_count = 0
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            continue

        is_test = "tests" in fpath.parts
        is_tutorial = "tutorial" in str(fpath).lower()

        if fpath.suffix == ".py" and is_test:
            new_chunks = _extract_test_usage(text, str(fpath))
            py_count += 1
        elif fpath.suffix == ".py":
            new_chunks = _extract_python_units(text, str(fpath))
            # For short tutorials without an [Example:] chunk, add full file
            if is_tutorial and len(text) < 2500:
                has_example = any("[Example:" in c.text for c in new_chunks)
                if not has_example:
                    new_chunks.append(
                        ChunkMeta(
                            text=f"[Example: {display_path(str(fpath))}]\n{text.strip()}",
                            source_file=str(fpath),
                            start_line=1,
                            end_line=len(text.splitlines()),
                            chunk_type="tutorial",
                        )
                    )
            py_count += 1
        else:
            new_chunks = _chunk_text(text, str(fpath))
            for c in new_chunks:
                c.chunk_type = "doc"
            doc_count += 1

        all_chunks.extend(new_chunks)

    # Synthetic chunk for install / Python version so retrieval can find it
    _install_chunk = ChunkMeta(
        text=(
            "Install: pip install divi. "
            "Python: see pyproject.toml [project].requires-python. "
            "Install and Python version requirements are in the project metadata."
        ),
        source_file="PROJECT:install",
        start_line=0,
        end_line=0,
    )
    all_chunks.append(_install_chunk)

    if not all_chunks:
        msg = "No documents found to index."
        raise RuntimeError(msg)

    # Default: leave 2 cores free so an interactive system stays usable.
    # CI overrides this with --threads $(nproc) since nothing else runs.
    if threads is not None:
        max_threads = max(1, threads)
    else:
        max_threads = max(1, (os.cpu_count() or 4) - 2)
    all_chunks.sort(key=lambda c: len(_strip_embed_prefix(c.text)), reverse=True)

    # Embed the body text only — strip [Source: ...] / [Module: ...] prefix
    # lines that inflate cosine similarity for every chunk.
    texts = [_strip_embed_prefix(c.text) for c in all_chunks]
    digests = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]

    cache = _load_embed_cache(cache_path)

    # One entry per distinct unseen digest — duplicate texts embed once.
    pending: list[int] = []
    queued: set[str] = set()
    for i, digest in enumerate(digests):
        if digest not in cache and digest not in queued:
            queued.add(digest)
            pending.append(i)

    print(
        f"Embedding {len(pending)} of {len(all_chunks)} chunks "
        f"({len(all_chunks) - len(pending)} reused from cache, "
        f"{py_count} .py files, {doc_count} doc files) "
        f"using {max_threads} threads …"
    )

    fresh: dict[str, np.ndarray] = {}
    if pending:
        # Disable ONNX Runtime's CPU memory arena: it never returns memory to the OS,
        # which OOMs late in the embed loop on larger corpora / higher thread counts.
        embedder = TextEmbedding(
            model_name=EMBEDDING_MODEL,
            threads=max_threads,
            extra_session_options={"enable_cpu_mem_arena": False},
        )
        pending_texts = [texts[i] for i in pending]

        try:
            is_tty = Console().is_terminal
            if is_tty:
                vectors = list(
                    track(
                        embedder.embed(pending_texts, batch_size=batch_size),
                        total=len(pending_texts),
                        description="Embedding …",
                    )
                )
            else:
                vectors = []
                total = len(pending_texts)
                for i, vec in enumerate(
                    embedder.embed(pending_texts, batch_size=batch_size), 1
                ):
                    vectors.append(vec)
                    if i % 100 == 0 or i == total:
                        print(f"  Embedded {i}/{total} chunks", flush=True)
        except KeyboardInterrupt:
            print("\nInterrupted — index not saved.")
            raise SystemExit(1)

        for i, vec in zip(pending, vectors):
            fresh[digests[i]] = vec

    # Index by digest so row *i* matches all_chunks[i] whatever the cache held.
    lookup = cache | fresh
    embeddings = np.array([lookup[d] for d in digests], dtype=np.float32)

    if cache_path is not None:
        # Rewrite with exactly this build's chunks so deleted ones age out.
        _save_embed_cache(cache_path, {d: lookup[d] for d in digests})

    # Normalise for cosine similarity via inner product
    faiss.normalize_L2(embeddings)

    # Build FAISS index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Build BM25 index over the *unstripped* chunk text — the prefix carries
    # the qualified name / section title, which is the strongest BM25 signal.
    print("Building BM25 index …")
    bm25s = import_optional("bm25s", extra="ai", capability="divi-ai indexing")
    bm25 = bm25s.BM25()
    bm25.index([_bm25_tokenize(c.text) for c in all_chunks], show_progress=False)

    # Persist
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "vectors.faiss"))
    (output_dir / "chunks.json").write_text(
        json.dumps([asdict(c) for c in all_chunks], ensure_ascii=False),
        encoding="utf-8",
    )
    bm25_dir = output_dir / "bm25_index"
    if bm25_dir.exists():
        # Clean out stale files from a previous build so size shrinks too.
        for p in bm25_dir.iterdir():
            p.unlink()
    else:
        bm25_dir.mkdir(parents=True)
    bm25.save(str(bm25_dir), show_progress=False)
    print(f"Index built: {len(all_chunks)} chunks → {output_dir}")

    return index, all_chunks


# ---------------------------------------------------------------------------
# Shared paths
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent / "_data"

# ---------------------------------------------------------------------------
# Index loading (end-user)
# ---------------------------------------------------------------------------

_DEV_INDEX_MISSING_MSG = (
    "[red bold]Search index not found.[/red bold]\n\n"
    "  Run [bold]python -m divi.ai build[/bold] to generate it.\n\n"
    "  [dim]Troubleshooting:[/dim]\n"
    "    • [bold]OOM:[/bold] python -m divi.ai build --batch-size 4\n"
    "    • [bold]Missing deps:[/bold] uv sync --extra ai\n"
)

_PKG_INDEX_MISSING_MSG = (
    "[red bold]Search index not found.[/red bold]\n\n"
    "  The installed package is missing its search index.\n"
    "  Reinstall with [bold]pip install qoro-divi[ai][/bold]\n"
)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _check_index_staleness() -> None:
    """Warn if the built index version doesn't match the project version."""
    meta_file = DATA_DIR / _META_FILE
    if not meta_file.exists() or not (_REPO_ROOT / ".git").exists():
        return
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        index_version = meta.get("project", {}).get("version")
        current_version = _read_pyproject(_REPO_ROOT).get("version")
        if index_version and current_version and index_version != current_version:
            Console().print(
                f"[yellow]Search index was built for v{index_version} "
                f"but the project is v{current_version}.[/yellow]\n"
                "  Run [bold]python -m divi.ai build[/bold] to update it.\n"
            )
    except (json.JSONDecodeError, OSError):
        pass


def load_index(index_dir: Path) -> tuple[faiss.IndexFlatIP, list[ChunkMeta]]:
    """Load a pre-built FAISS index and chunk metadata from *index_dir*.

    Parameters
    ----------
    index_dir:
        Directory containing ``vectors.faiss`` and ``chunks.json``,
        typically ``divi/ai/_data/``.

    Returns
    -------
    tuple[faiss.IndexFlatIP, list[ChunkMeta]]
        The FAISS index and corresponding chunk metadata.
    """
    index = faiss.read_index(str(index_dir / "vectors.faiss"))
    raw = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = [ChunkMeta(**entry) for entry in raw]
    return index, chunks


def load_search_stack() -> "SearchStack":
    """Load the full retrieval stack from the bundled index, or exit on failure.

    Returns a :class:`divi.ai._retriever.SearchStack` bundling the FAISS
    index, chunk metadata, dense embedder, and BM25 index. The cross-encoder
    reranker is *not* loaded here — it's lazy-loaded on first
    :func:`divi.ai._retriever.retrieve` call.

    Raises
    ------
    SystemExit
        If any required index file is missing from :data:`DATA_DIR`.
    """
    bm25_dir = DATA_DIR / "bm25_index"
    if not (DATA_DIR / "vectors.faiss").exists() or not bm25_dir.is_dir():
        msg = (
            _DEV_INDEX_MISSING_MSG
            if (_REPO_ROOT / ".git").exists()
            else _PKG_INDEX_MISSING_MSG
        )
        Console().print(msg)
        raise SystemExit(1)

    _check_index_staleness()
    index, chunks = load_index(DATA_DIR)
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    bm25s = import_optional("bm25s", extra="ai", capability="divi-ai search")
    bm25 = bm25s.BM25.load(str(bm25_dir))
    return SearchStack(index=index, chunks=chunks, embedder=embedder, bm25=bm25)


# ---------------------------------------------------------------------------
# Project metadata (import map + project info)
# ---------------------------------------------------------------------------

_META_FILE = "project_meta.json"


def _scan_public_exports(package_dir: Path) -> dict[str, list[str]]:
    """Scan public modules for the names they export.

    A package ``__init__.py`` exports what it imports; a single module whose
    name has no leading underscore exports its literal ``__all__``. Returns a
    mapping from dotted module path to exported names, e.g.
    ``{"divi.qprog.algorithms": ["VQE", "QAOA", ...]}``.
    """
    exports: dict[str, list[str]] = {}

    for source in sorted(package_dir.rglob("*.py")):
        is_package = source.name == "__init__.py"
        if not is_package and source.stem.startswith("_"):
            continue
        rel = source.relative_to(package_dir.parent)
        module = ".".join(rel.parent.parts if is_package else rel.with_suffix("").parts)

        try:
            tree = ast.parse(source.read_text(encoding="utf-8"))
        except SyntaxError:
            continue

        names: list[str] = []
        for node in ast.iter_child_nodes(tree):
            if is_package and isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    # Skip private names and star imports
                    if name.startswith("_") or name == "*":
                        continue
                    names.append(name)
            elif (
                not is_package
                and isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
                )
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                names.extend(
                    elt.value
                    for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                )

        if names:
            exports[module] = names

    return exports


def _read_pyproject(repo_root: Path) -> dict[str, str]:
    """Extract key metadata from ``pyproject.toml``."""
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return {}

    with open(pyproject, "rb") as f:
        data = tomllib.load(f)

    project = data.get("project", {})
    meta: dict[str, str] = {}
    if "name" in project:
        meta["name"] = project["name"]
    if "version" in project:
        meta["version"] = project["version"]
    if "requires-python" in project:
        meta["python"] = project["requires-python"]
    return meta


def build_project_meta(repo_root: Path, output_dir: Path) -> dict:
    """Build and save project metadata (import map + project info).

    Scans public modules and packages for exported names and reads
    ``pyproject.toml`` for version and Python requirements.
    Saves the result as ``project_meta.json`` in *output_dir*.
    """
    package_dir = repo_root / "divi"
    import_map = _scan_public_exports(package_dir)
    project_info = _read_pyproject(repo_root)

    # Modules to skip entirely
    _SKIP = {".ai", ".reporting", ".pipeline", ".stages"}

    # Build deduplicated import lines — prefer the shortest module path
    # for each name (e.g. ``divi.qprog.algorithms`` over a deeper re-export)
    name_to_module: dict[str, str] = {}
    for module, names in sorted(import_map.items()):
        # Skip root 'divi' (only has enable_logging)
        if module == "divi":
            continue
        # Skip private sub-packages (e.g. divi.circuits._cirq)
        if "._" in module:
            continue
        # Skip internal modules
        if any(skip in module for skip in _SKIP):
            continue

        for name in names:
            existing = name_to_module.get(name)
            if existing is None or len(module) < len(existing):
                name_to_module[name] = module

    # Group names by module for readable output
    module_to_names: dict[str, list[str]] = {}
    for name, module in sorted(name_to_module.items()):
        module_to_names.setdefault(module, []).append(name)

    import_lines = [
        f"from {mod} import {', '.join(sorted(names))}"
        for mod, names in sorted(module_to_names.items())
    ]

    meta = {
        "import_lines": import_lines,
        "project": project_info,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / _META_FILE).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Project metadata saved: {len(import_lines)} import lines")

    return meta


def load_project_meta() -> dict | None:
    """Load project metadata from the bundled data directory.

    Returns ``None`` if the metadata file does not exist.
    """
    path = DATA_DIR / _META_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
