"""
NotebookEdit — Jupyter notebook cell editor.
Ported from Rust: tools/src/lib.rs NotebookEdit spec

Edit Jupyter notebook cells without breaking the JSON structure.
"""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class NotebookEditResult:
    path:        str
    cell_index:  int
    action:      str
    new_source:  str


def notebook_edit(
    path:        str,
    cell_index:  int,
    new_source:  str,
    cell_type:   str = "code",
) -> NotebookEditResult:
    """
    Edit a cell in a Jupyter notebook.
    Ported from Rust: tools/src/lib.rs NotebookEdit handler.
    """
    nb_path = Path(path).expanduser().resolve()

    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")

    if nb_path.suffix not in (".ipynb",):
        raise ValueError(f"Not a Jupyter notebook: {path}")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    if cell_index < 0 or cell_index >= len(cells):
        raise IndexError(
            f"Cell index {cell_index} out of range. "
            f"Notebook has {len(cells)} cells (0-{len(cells)-1})."
        )

    # update cell source
    source_lines = new_source.splitlines(keepends=True)
    cells[cell_index]["source"]    = source_lines
    cells[cell_index]["cell_type"] = cell_type

    # clear outputs if it's a code cell being edited
    if cell_type == "code" and "outputs" in cells[cell_index]:
        cells[cell_index]["outputs"]         = []
        cells[cell_index]["execution_count"] = None

    nb_path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )

    return NotebookEditResult(
        path       = str(nb_path),
        cell_index = cell_index,
        action     = "edited",
        new_source = new_source,
    )


def notebook_insert_cell(
    path:       str,
    after_index: int,
    source:     str,
    cell_type:  str = "code",
) -> NotebookEditResult:
    """Insert a new cell after the given index."""
    nb_path = Path(path).expanduser().resolve()

    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")

    nb    = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    new_cell: dict = {
        "cell_type": cell_type,
        "source":    source.splitlines(keepends=True),
        "metadata":  {},
    }
    if cell_type == "code":
        new_cell["outputs"]         = []
        new_cell["execution_count"] = None

    insert_at = min(after_index + 1, len(cells))
    cells.insert(insert_at, new_cell)
    nb["cells"] = cells

    nb_path.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )

    return NotebookEditResult(
        path       = str(nb_path),
        cell_index = insert_at,
        action     = "inserted",
        new_source = source,
    )


def notebook_read(path: str) -> str:
    """Read notebook cells as readable text."""
    nb_path = Path(path).expanduser().resolve()

    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook not found: {path}")

    nb    = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    lines = [f"Notebook: {nb_path.name} ({len(cells)} cells)\n"]

    for i, cell in enumerate(cells):
        ctype  = cell.get("cell_type", "unknown")
        source = "".join(cell.get("source", []))
        lines.append(f"[{i}] {ctype}:")
        lines.append(source[:500])
        if len(source) > 500:
            lines.append("... (truncated)")
        lines.append("")

    return "\n".join(lines)
