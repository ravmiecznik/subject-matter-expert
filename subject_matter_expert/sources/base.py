"""Shared representation that every source format is reduced to.

A source produces Units (the smallest titled region of a document), each holding
Lines tagged with a locator. Chunking, indexing, and citation formatting all work
on this representation and never look at the original format again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUMBER_PREFIX = re.compile(r"^\s*([A-Z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)*)[\s.\u2014\u2013-]+")
_WS = re.compile(r"\s+")

_CODE_HINTS = (
    re.compile(r"\b(def|class|assert|import|new|return|void|null|function|const|let|var)\b"),
    re.compile(r"[{}();]"),
    re.compile(r"(->|=>|=~|<<|\?:|\*\.|\.\.<|==~|::)"),
    re.compile(r"^\s{2,}\S"),
)


@dataclass
class Line:
    """One line of source text with internal and printable locators.

    Attributes:
        text: Line contents.
        loc: 0-based internal position (page index for PDFs, line index for text).
        printed: Human-citable locator (printed page or 1-based line), if known.
    """

    text: str
    loc: int
    printed: int | None


@dataclass
class Unit:
    """The smallest titled region of a document."""

    title: str
    number: str | None = None
    part: str | None = None
    chapter: str | None = None
    chapter_number: int | None = None
    document: str | None = None
    lines: list[Line] = field(default_factory=list)


@dataclass
class Chunk:
    """Indexable text window derived from a unit."""

    text: str
    title: str
    number: str | None
    part: str | None
    chapter: str | None
    chapter_number: int | None
    document: str | None
    loc_start: int
    loc_end: int
    printed_start: int | None
    printed_end: int | None
    locator: str
    code_ratio: float
    word_count: int

    @property
    def is_code(self) -> bool:
        """Whether this chunk looks predominantly like code."""
        return self.code_ratio >= 0.4


def normalize(text: str) -> str:
    """Lowercase alphanumeric text with collapsed whitespace."""
    return _WS.sub(" ", "".join(c.lower() for c in text if c.isalnum() or c.isspace())).strip()


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lowercase + collapse whitespace, keeping a map back to original offsets."""
    out: list[str] = []
    index_map: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                index_map.append(i)
                prev_space = True
            continue
        if ch.isalnum():
            out.append(ch.lower())
            index_map.append(i)
            prev_space = False
    return "".join(out), index_map


def split_number(title: str) -> tuple[str | None, str]:
    """Separate a leading section number ('7.2.1', 'C.11') from the title text."""
    match = _NUMBER_PREFIX.match(title)
    if not match:
        return None, title.strip()
    return match.group(1), title[match.end():].strip()


def flatten_outline(entries: list[tuple[int, str, int]], end: int) -> list[tuple[Unit, int, int]]:
    """Turn a hierarchical outline into leaf units with their locator ranges.

    `entries` is (level, title, location), shallowest level first. Only leaves
    become units: an entry with children is just context for them. Returns each
    unit with its start and end locator.
    """
    results: list[tuple[Unit, int, int]] = []
    part: str | None = None
    chapter: str | None = None
    chapter_number: int | None = None

    for position, (level, raw_title, start) in enumerate(entries):
        number, plain = split_number(raw_title.strip())

        if level == 1:
            part = plain or raw_title
            chapter = None
            chapter_number = None
        elif level == 2:
            chapter = plain
            chapter_number = int(number) if number and number.isdigit() else None

        is_leaf = position + 1 >= len(entries) or entries[position + 1][0] <= level
        if not is_leaf:
            continue

        stop = entries[position + 1][2] if position + 1 < len(entries) else end
        results.append(
            (
                Unit(
                    title=plain or raw_title,
                    number=number,
                    part=part,
                    chapter=chapter,
                    chapter_number=chapter_number,
                ),
                start,
                max(start, stop),
            )
        )
    return results


def looks_like_code(line: str) -> bool:
    """Heuristic check for whether a line resembles source code."""
    stripped = line.strip()
    if not stripped:
        return False
    hits = sum(1 for pattern in _CODE_HINTS if pattern.search(line))
    words = stripped.split()
    # Prose sentences are long and hint-poor; code is short and symbol-dense.
    return hits >= 2 or (hits >= 1 and len(words) <= 6)


def _code_ratio(lines: list[str], forced: bool) -> float:
    if forced:
        return 1.0
    if not lines:
        return 0.0
    return sum(1 for line in lines if looks_like_code(line)) / len(lines)


def _reflow(lines: list[str]) -> str:
    """Join hyphenated line breaks in prose while leaving code lines intact."""
    out: list[str] = []
    for line in lines:
        if out and not looks_like_code(line) and not looks_like_code(out[-1]):
            previous = out[-1]
            if previous.endswith("-") and line[:1].islower():
                out[-1] = previous[:-1] + line.lstrip()
                continue
        out.append(line)
    return "\n".join(out)


def _make_chunk(unit: Unit, window: list[Line], locator: str, forced_code: bool) -> Chunk:
    texts = [line.text for line in window]
    printed = [line.printed for line in window if line.printed is not None]
    text = _reflow(texts)
    return Chunk(
        text=text,
        title=unit.title,
        number=unit.number,
        part=unit.part,
        chapter=unit.chapter,
        chapter_number=unit.chapter_number,
        document=unit.document,
        loc_start=window[0].loc,
        loc_end=window[-1].loc,
        printed_start=printed[0] if printed else None,
        printed_end=printed[-1] if printed else None,
        locator=locator,
        code_ratio=_code_ratio(texts, forced_code),
        word_count=len(text.split()),
    )


def window_unit(
    unit: Unit,
    target_words: int,
    overlap_words: int,
    locator: str = "page",
    forced_code: bool = False,
) -> list[Chunk]:
    """Slide a word-budget window over a unit's lines, overlapping at the seams."""
    chunks: list[Chunk] = []
    window: list[Line] = []
    words = 0

    for line in unit.lines:
        window.append(line)
        words += len(line.text.split())
        if words < target_words:
            continue

        chunks.append(_make_chunk(unit, window, locator, forced_code))

        carry: list[Line] = []
        carried = 0
        for entry in reversed(window):
            if carried >= overlap_words:
                break
            carry.insert(0, entry)
            carried += len(entry.text.split())
        window = carry
        words = carried

    # Fold a stub tail into the previous chunk rather than indexing it alone.
    if window:
        remaining = sum(len(line.text.split()) for line in window)
        is_only_overlap = bool(chunks) and remaining <= overlap_words
        if not is_only_overlap:
            chunks.append(_make_chunk(unit, window, locator, forced_code))
    return chunks
