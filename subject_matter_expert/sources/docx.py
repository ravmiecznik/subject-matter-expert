"""Word (.docx) extraction driven by paragraph styles.

A .docx has no fixed pages or line numbers, so structure comes from the built-in
heading styles ("Heading 1", "Heading 2", ...) and locators are paragraph numbers.
Body content is read in document order so tables keep their place in the flow.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import Line, Unit, flatten_outline

try:  # pragma: no cover - exercised indirectly when the dependency is present
    import docx
    from docx.document import Document as _Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    _AVAILABLE = True
except ImportError:  # pragma: no cover - handled at call sites
    _AVAILABLE = False

_HEADING_STYLE = re.compile(r"^heading\s+(\d+)$", re.I)


def available() -> bool:
    """Whether python-docx is importable."""
    return _AVAILABLE


def _iter_block_items(document: "_Document"):
    """Yield paragraphs and tables in document order."""
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, document)
        elif child.tag == qn("w:tbl"):
            yield Table(child, document)


def _heading_level(paragraph: "Paragraph") -> int | None:
    """Return the outline level of a heading paragraph, or None for body text."""
    style = paragraph.style
    name = getattr(style, "name", "") or ""
    if name.strip().lower() == "title":
        return 1
    match = _HEADING_STYLE.match(name.strip())
    if match:
        # Clamp to the six levels the flattener and text sources share.
        return min(int(match.group(1)), 6)
    return None


def _table_lines(table: "Table") -> list[str]:
    """Render a table as tab-separated rows so its text is indexable."""
    rows: list[str] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()) for cell in row.cells]
        line = "\t".join(cells).strip()
        if line:
            rows.append(line)
    return rows


def _read_blocks(path: Path) -> list[tuple[str, int | None]]:
    """Flatten the document into (text, heading level) entries in order."""
    document = docx.Document(str(path))
    blocks: list[tuple[str, int | None]] = []
    for item in _iter_block_items(document):
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            blocks.append((text, _heading_level(item)))
        else:  # Table
            for line in _table_lines(item):
                blocks.append((line, None))
    return blocks


def extract(path: Path) -> list[Unit]:
    """Split a .docx into units using its heading styles.

    Falls back to a single unit for the whole file when no headings are present.
    Paragraphs are numbered 1..N and cited like text-file line numbers.
    """
    if not _AVAILABLE:
        raise RuntimeError(
            "Reading .docx files requires the 'python-docx' package. "
            "Install it with: pip install python-docx"
        )

    blocks = _read_blocks(path)
    if not blocks:
        return []

    document = path.name
    default_title = path.stem.replace("_", " ").replace("-", " ")
    headings = [
        (level, text, index)
        for index, (text, level) in enumerate(blocks)
        if level is not None
    ]

    def collect(unit: Unit, start: int, stop: int, skip_heading_line: bool) -> Unit:
        unit.document = document
        begin = start + 1 if skip_heading_line else start
        for index in range(begin, min(stop + 1, len(blocks))):
            text = blocks[index][0]
            if text.strip():
                unit.lines.append(Line(text=text, loc=index, printed=index + 1))
        return unit

    # No headings at all: the file itself is one unit.
    if not headings:
        unit = collect(Unit(title=default_title), 0, len(blocks) - 1, False)
        return [unit] if unit.lines else []

    units: list[Unit] = []
    # Content before the first heading still belongs to the document.
    if headings[0][2] > 0:
        preamble = collect(Unit(title=default_title), 0, headings[0][2] - 1, False)
        if preamble.lines:
            units.append(preamble)

    # Pass one-past-the-end so the final unit keeps its last paragraph: for every
    # unit `stop` then points at the block that starts the next unit (exclusive).
    for unit, start, stop in flatten_outline(headings, len(blocks)):
        end = stop - 1 if stop > start else stop
        filled = collect(unit, start, end, skip_heading_line=True)
        if filled.lines:
            units.append(filled)
    return units
