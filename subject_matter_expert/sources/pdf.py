"""PDF extraction driven by the document's own outline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .base import Line, Unit, flatten_outline, normalize, normalize_with_map

_BARE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
_BOILERPLATE = re.compile(r"licensed to|www\.itbook|manning publications", re.I)

# Front and back matter carry no subject knowledge, and a back-of-book index is
# actively harmful in a keyword index: it is a dense bag of every term in the book.
_NON_CONTENT = re.compile(
    r"^(front cover|back cover|brief contents|contents|index|foreword|preface|"
    r"acknowledgment|about this book|about the author|advance praise|praise for|"
    r"author online|about the cover|colophon|copyright)",
    re.I,
)


@dataclass
class Page:
    """One PDF page after header/boilerplate cleanup."""

    index: int
    printed: int | None
    text: str


def _extract_pages(doc: pymupdf.Document) -> list[Page]:
    pages: list[Page] = []
    for index in range(doc.page_count):
        raw = doc[index].get_text("text")
        lines = raw.split("\n")
        printed: int | None = None

        # Running headers are the first one or two lines: a bare folio and the
        # part/chapter title. Dropping them keeps them out of the search index.
        header_budget = 2
        while lines and header_budget:
            candidate = lines[0]
            if _BARE_NUMBER.match(candidate):
                printed = int(candidate.strip())
                lines.pop(0)
                header_budget -= 1
                continue
            if not candidate.strip() or _BOILERPLATE.search(candidate):
                lines.pop(0)
                continue
            break

        kept = [ln for ln in lines if not _BOILERPLATE.search(ln)]
        pages.append(Page(index=index, printed=printed, text="\n".join(kept)))
    return pages


def _slice_from_heading(page_text: str, heading: str) -> str:
    """Trim the leading part of a page that belongs to the previous unit."""
    needle = normalize(heading)
    if len(needle) < 6:
        return page_text
    haystack, index_map = normalize_with_map(page_text)
    found = haystack.find(needle)
    if found == -1:
        return page_text
    return page_text[index_map[found]:]


def _slice_until_heading(page_text: str, heading: str) -> str:
    """Trim the trailing part of a page that belongs to the next unit."""
    needle = normalize(heading)
    if len(needle) < 6:
        return page_text
    haystack, index_map = normalize_with_map(page_text)
    found = haystack.find(needle)
    if found == -1:
        return page_text
    return page_text[: index_map[found]]


def extract(path: Path) -> list[Unit]:
    """Split a PDF into units using its outline; falls back to one unit per page."""
    doc = pymupdf.open(path)
    try:
        pages = _extract_pages(doc)
        toc = doc.get_toc()
        document = path.name

        if not toc:
            return [
                Unit(
                    title=f"{path.stem} p. {page.index + 1}",
                    document=document,
                    lines=[
                        Line(text=line, loc=page.index, printed=page.printed)
                        for line in page.text.split("\n")
                        if line.strip()
                    ],
                )
                for page in pages
                if page.text.strip()
            ]

        entries = [(level, title.strip(), page - 1) for level, title, page in toc]
        flattened = flatten_outline(entries, doc.page_count - 1)

        units: list[Unit] = []
        for position, (unit, start, stop) in enumerate(flattened):
            if _NON_CONTENT.match(unit.part or unit.title):
                continue
            unit.document = document
            next_title = flattened[position + 1][0].title if position + 1 < len(flattened) else None

            for page in pages[start: stop + 1]:
                text = page.text
                if page.index == start:
                    text = _slice_from_heading(text, unit.title)
                if page.index == stop and next_title:
                    text = _slice_until_heading(text, next_title)
                for line in text.split("\n"):
                    if line.strip():
                        unit.lines.append(
                            Line(text=line.rstrip(), loc=page.index, printed=page.printed)
                        )

            if unit.lines:
                units.append(unit)
        return units
    finally:
        doc.close()
