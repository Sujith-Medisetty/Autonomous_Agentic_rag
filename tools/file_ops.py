"""
File operations — read, write, edit, grep, glob.
Ported from Rust: runtime/src/file_ops.rs

Every limit, validation, and error message matches the Rust implementation.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path


# Ported from Rust: file_ops.rs constants
MAX_READ_SIZE  = 10 * 1024 * 1024   # 10 MB
MAX_WRITE_SIZE = 10 * 1024 * 1024   # 10 MB

# Directories skipped during glob/grep search
# Ported from Rust: file_ops.rs GLOB_SEARCH_IGNORED_DIRS
IGNORED_DIRS = {
    ".git", "node_modules", "target", "__pycache__",
    ".venv", "venv", "env", "dist", "build",
    ".next", ".nuxt", "coverage", ".pytest_cache",
    ".mypy_cache", ".ruff_cache",
}

# Binary file extensions — refuse to read these
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp",
    ".pdf", ".zip", ".tar", ".gz", ".rar", ".7z",
    ".exe", ".dll", ".so", ".dylib", ".bin",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".woff", ".woff2", ".ttf", ".otf",
    ".pyc", ".pyo",
}


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

@dataclass
class ReadFileOutput:
    file_path:   str
    content:     str
    num_lines:   int
    start_line:  int
    total_lines: int


def read_file(
    path: str,
    offset: int | None = None,
    limit: int | None = None,
) -> ReadFileOutput:
    """
    Read a text file, optionally windowed by offset/limit.
    Ported from Rust: file_ops.rs read_file()
    """
    abs_path = Path(path).expanduser().resolve()

    if not abs_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if abs_path.suffix.lower() in BINARY_EXTENSIONS:
        raise ValueError(f"File appears to be binary: {path}")

    size = abs_path.stat().st_size
    if size > MAX_READ_SIZE:
        raise ValueError(
            f"File too large ({size:,} bytes, max {MAX_READ_SIZE:,} bytes): {path}"
        )

    content = abs_path.read_text(encoding="utf-8", errors="replace")
    lines   = content.splitlines()

    start = min(offset or 0, len(lines))
    end   = min(start + limit, len(lines)) if limit else len(lines)

    selected = "\n".join(lines[start:end])

    return ReadFileOutput(
        file_path   = str(abs_path),
        content     = selected,
        num_lines   = end - start,
        start_line  = start + 1,
        total_lines = len(lines),
    )


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------

@dataclass
class WriteFileOutput:
    file_path:     str
    kind:          str    # "create" or "update"
    bytes_written: int


def write_file(path: str, content: str) -> WriteFileOutput:
    """
    Write a file, creating parent dirs if needed.
    Ported from Rust: file_ops.rs write_file()
    """
    if len(content.encode("utf-8")) > MAX_WRITE_SIZE:
        raise ValueError(
            f"Content too large ({len(content):,} chars, max {MAX_WRITE_SIZE:,} bytes)"
        )

    abs_path = Path(path).expanduser().resolve()
    existed  = abs_path.exists()

    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(content, encoding="utf-8")

    return WriteFileOutput(
        file_path     = str(abs_path),
        kind          = "update" if existed else "create",
        bytes_written = len(content.encode("utf-8")),
    )


# ---------------------------------------------------------------------------
# edit_file
# ---------------------------------------------------------------------------

@dataclass
class EditFileOutput:
    file_path:     str
    replacements:  int
    preview:       str    # first 200 chars of new content


def edit_file(
    path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> EditFileOutput:
    """
    Replace exact text in a file.
    Ported from Rust: file_ops.rs edit_file()
    """
    abs_path = Path(path).expanduser().resolve()

    if not abs_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    original = abs_path.read_text(encoding="utf-8", errors="replace")

    if old_string == new_string:
        raise ValueError("old_string and new_string must be different")

    if old_string not in original:
        raise ValueError(
            f"old_string not found in file: {path}\n"
            f"Make sure to copy the exact text including whitespace."
        )

    if replace_all:
        new_content  = original.replace(old_string, new_string)
        replacements = original.count(old_string)
    else:
        new_content  = original.replace(old_string, new_string, 1)
        replacements = 1

    abs_path.write_text(new_content, encoding="utf-8")

    return EditFileOutput(
        file_path    = str(abs_path),
        replacements = replacements,
        preview      = new_content[:200],
    )


# ---------------------------------------------------------------------------
# grep_search
# ---------------------------------------------------------------------------

@dataclass
class GrepMatch:
    file:    str
    line:    int
    content: str


@dataclass
class GrepSearchOutput:
    pattern:   str
    num_files: int
    matches:   list[GrepMatch]
    truncated: bool = False


def grep_search(
    pattern: str,
    path: str = ".",
    case_sensitive: bool = False,
    context_lines: int = 2,
    max_results: int = 100,
    include: str | None = None,    # e.g. "*.py"
) -> GrepSearchOutput:
    """
    Recursive regex search across files.
    Ported from Rust: file_ops.rs grep_search()
    """
    try:
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern '{pattern}': {e}")

    base   = Path(path).expanduser().resolve()
    files  = list(_collect_files(base, include))
    matches: list[GrepMatch] = []
    matched_files = set()
    truncated = False

    for fpath in files:
        if len(matches) >= max_results:
            truncated = True
            break
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        lines = content.splitlines()
        for i, line in enumerate(lines):
            if regex.search(line):
                start = max(0, i - context_lines)
                end   = min(len(lines), i + context_lines + 1)
                for j in range(start, end):
                    matches.append(GrepMatch(
                        file    = str(fpath),
                        line    = j + 1,
                        content = lines[j],
                    ))
                matched_files.add(str(fpath))

                if len(matches) >= max_results:
                    truncated = True
                    break

    return GrepSearchOutput(
        pattern   = pattern,
        num_files = len(matched_files),
        matches   = matches,
        truncated = truncated,
    )


# ---------------------------------------------------------------------------
# glob_search
# ---------------------------------------------------------------------------

@dataclass
class GlobSearchOutput:
    pattern:   str
    num_files: int
    files:     list[str]
    truncated: bool = False


def glob_search(
    pattern: str,
    path: str = ".",
    max_results: int = 200,
) -> GlobSearchOutput:
    """
    Find files by glob pattern.
    Ported from Rust: file_ops.rs glob_search()
    """
    base  = Path(path).expanduser().resolve()
    found = []
    truncated = False

    try:
        all_matches = list(base.rglob(pattern))
    except Exception as e:
        raise ValueError(f"Invalid glob pattern '{pattern}': {e}")

    for match in sorted(all_matches):
        # skip ignored directories
        parts = match.relative_to(base).parts
        if any(part in IGNORED_DIRS for part in parts):
            continue
        found.append(str(match))
        if len(found) >= max_results:
            truncated = True
            break

    return GlobSearchOutput(
        pattern   = pattern,
        num_files = len(found),
        files     = found,
        truncated = truncated,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_files(base: Path, include: str | None):
    """Walk directory tree, skipping ignored dirs. Yield file paths."""
    if base.is_file():
        yield base
        return

    pattern = include or "*"

    for fpath in base.rglob(pattern):
        if not fpath.is_file():
            continue
        parts = fpath.relative_to(base).parts
        if any(part in IGNORED_DIRS for part in parts):
            continue
        if fpath.suffix.lower() in BINARY_EXTENSIONS:
            continue
        yield fpath
