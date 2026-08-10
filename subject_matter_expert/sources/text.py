"""Plain text, Markdown, reStructuredText and AsciiDoc extraction.

Text files have no outline, so headings are recovered from the markup. Locators
are line numbers rather than pages.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import Line, Unit, flatten_outline

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ADOC_HEADING = re.compile(r"^(={1,6})\s+(.+?)\s*$")
_NUMBERED_HEADING = re.compile(r"^\s{0,3}(\d+(?:\.\d+){0,3})[.)]?\s+(\S.{0,90})$")
_SETEXT_UNDERLINE = re.compile(r"^(=+|-+)\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def _decode(path: Path) -> list[str]:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").splitlines()


def _code_fence_mask(lines: list[str]) -> list[bool]:
    """Mark lines inside fenced code blocks, which no heading rule should touch."""
    mask = [False] * len(lines)
    inside = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            mask[index] = True
            inside = not inside
            continue
        mask[index] = inside
    return mask


def _find_headings(lines: list[str], in_code: list[bool]) -> list[tuple[int, str, int]]:
    """Recover an outline as (level, title, line index)."""
    headings: list[tuple[int, str, int]] = []
    rst_levels: list[str] = []

    for index, line in enumerate(lines):
        if in_code[index] or not line.strip():
            continue

        atx = _ATX_HEADING.match(line)
        if atx:
            headings.append((len(atx.group(1)), atx.group(2).strip(), index))
            continue

        adoc = _ADOC_HEADING.match(line)
        if adoc and line.lstrip().startswith("="):
            headings.append((len(adoc.group(1)), adoc.group(2).strip(), index))
            continue

        # Underlined headings: the line below decorates the line above.
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if following and not in_code[min(index + 1, len(lines) - 1)]:
            if _SETEXT_UNDERLINE.match(following) and len(following.strip()) >= 3:
                level = 1 if following.strip().startswith("=") else 2
                headings.append((level, line.strip(), index))
                continue
            if _RST_UNDERLINE.match(following) and len(following.strip()) >= len(line.strip()) - 2:
                char = following.strip()[0]
                if char not in rst_levels:
                    rst_levels.append(char)
                headings.append((rst_levels.index(char) + 1, line.strip(), index))
                continue

        numbered = _NUMBERED_HEADING.match(line)
        if numbered and len(line.strip()) <= 100 and not line.rstrip().endswith((".", ",", ";")):
            depth = numbered.group(1).count(".") + 1
            headings.append((depth, line.strip(), index))

    return headings


def extract(path: Path) -> list[Unit]:
    """Split a text document into units using recovered headings."""
    lines = _decode(path)
    if not any(line.strip() for line in lines):
        return []

    in_code = _code_fence_mask(lines)
    document = path.name
    headings = _find_headings(lines, in_code)

    def collect(unit: Unit, start: int, stop: int, skip_heading_line: bool) -> Unit:
        unit.document = document
        begin = start + 1 if skip_heading_line else start
        for index in range(begin, min(stop + 1, len(lines))):
            text = lines[index]
            if text.strip():
                unit.lines.append(Line(text=text.rstrip(), loc=index, printed=index + 1))
        return unit

    # No headings at all: the file itself is the unit.
    if not headings:
        unit = collect(Unit(title=path.stem.replace("_", " ").replace("-", " ")), 0, len(lines) - 1, False)
        return [unit] if unit.lines else []

    # Content before the first heading still belongs to the document.
    units: list[Unit] = []
    if any(lines[i].strip() for i in range(headings[0][2])):
        preamble = collect(Unit(title=path.stem.replace("_", " ").replace("-", " ")), 0, headings[0][2] - 1, False)
        if preamble.lines:
            units.append(preamble)

    for unit, start, stop in flatten_outline(headings, len(lines) - 1):
        # `stop` is the next heading's own line, which belongs to that heading.
        end = stop - 1 if stop > start else stop
        filled = collect(unit, start, end, skip_heading_line=True)
        if filled.lines:
            units.append(filled)
    return units
