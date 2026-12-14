"""Source dispatch: turn files and directories into chunks."""

from __future__ import annotations

from pathlib import Path

from .. import config
from . import docx, pdf, text
from .base import Chunk, Line, Unit, window_unit

__all__ = ["Chunk", "Line", "Unit", "collect_sources", "extract_units", "chunk_sources"]


def collect_sources(paths: list[Path]) -> list[Path]:
    """Expand directories into the supported files they contain."""
    found: list[Path] = []
    for path in paths:
        resolved = Path(path).expanduser()
        if not resolved.exists():
            raise FileNotFoundError(f"Source not found: {resolved}")
        if resolved.is_dir():
            found.extend(
                child
                for child in sorted(resolved.rglob("*"))
                if child.is_file() and child.suffix.lower() in config.SUPPORTED_SUFFIXES
            )
        elif resolved.suffix.lower() in config.SUPPORTED_SUFFIXES:
            found.append(resolved)
        else:
            raise ValueError(
                f"Unsupported file type: {resolved.suffix or resolved.name}. "
                f"Supported: {', '.join(sorted(config.SUPPORTED_SUFFIXES))}"
            )
    if not found:
        raise FileNotFoundError("No supported source files found")
    return found


def locator_for(path: Path) -> str:
    """Return the citation locator unit for a source path (`page` or `line`)."""
    return "page" if path.suffix.lower() in config.PDF_SUFFIXES else "line"


def extract_units(path: Path) -> list[Unit]:
    """Extract titled units from one source file."""
    if path.suffix.lower() in config.PDF_SUFFIXES:
        return pdf.extract(path)
    if path.suffix.lower() in config.DOCX_SUFFIXES:
        return docx.extract(path)
    return text.extract(path)


def chunk_sources(
    paths: list[Path],
    target_words: int | None = None,
    overlap_words: int | None = None,
) -> tuple[list[Chunk], list[Unit]]:
    """Extract and window all sources into indexable chunks and outline units."""
    target = target_words or config.CHUNK_TARGET_WORDS
    overlap = overlap_words or config.CHUNK_OVERLAP_WORDS

    chunks: list[Chunk] = []
    units: list[Unit] = []
    for path in collect_sources(paths):
        locator = locator_for(path)
        for unit in extract_units(path):
            units.append(unit)
            chunks.extend(window_unit(unit, target, overlap, locator))
    return chunks, units
