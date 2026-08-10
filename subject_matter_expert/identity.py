"""What subject this server is an expert in.

The identity is written into the index at ingest time and read back by the
server at startup, so pointing the tool at a different corpus produces a
different expert with no code change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")
_WORD_SPLIT = re.compile(r"[\s_-]+")

# Words that describe the artifact rather than the subject, so they make poor
# tool names: "search_groovy" beats "search_groovy_in_action_2nd_edition".
_TITLE_NOISE = frozenset(
    """in action the a an guide book handbook definitive complete reference manual
    cookbook edition 1st 2nd 3rd 4th first second third fourth revised updated
    programming introduction to for beginners essential mastering learning
    docs doc documentation notes pdf""".split()
)


def slugify(value: str, *, fallback: str = "subject") -> str:
    """Normalize a string into a stable slug for tool names and paths."""
    slug = _SLUG_STRIP.sub("_", value.strip().lower()).strip("_")
    if slug and slug[0].isdigit():
        slug = f"s_{slug}"
    return slug or fallback


def subject_from_title(title: str) -> str:
    """Reduce a document title to the shortest words that still name the subject."""
    words = [w for w in _WORD_SPLIT.split(title.strip()) if w]
    meaningful = [w for w in words if _SLUG_STRIP.sub("", w.lower()) not in _TITLE_NOISE]
    chosen = meaningful[:2] if meaningful else words[:2]
    return slugify(" ".join(chosen))


def title_from_path(path: Path) -> str:
    """Derive a human-readable title from a file or directory path."""
    stem = path.stem if path.is_file() else path.name
    return " ".join(word.capitalize() for word in _WORD_SPLIT.split(stem) if word)


@dataclass
class Identity:
    """Corpus identity used for tool names, citations, and server metadata.

    Attributes:
        subject: Slug used for tool names and the resource scheme.
        title: Human-readable corpus title, used in citations.
        description: What the server claims expertise in.
        locator: Location unit for citations (`page` for PDFs, `line` for text).
    """

    subject: str
    title: str
    description: str
    locator: str = "page"

    @classmethod
    def derive(
        cls,
        sources: list[Path],
        *,
        subject: str | None = None,
        title: str | None = None,
        description: str | None = None,
        locator: str = "page",
    ) -> Identity:
        """Build an identity from source paths and optional overrides.

        Args:
            sources: Source paths used when deriving title and subject.
            subject: Optional explicit subject slug.
            title: Optional explicit corpus title.
            description: Optional expertise description.
            locator: Citation locator unit. Defaults to `page`.

        Returns:
            Resolved identity for the corpus.
        """
        resolved_title = title or (
            title_from_path(sources[0]) if len(sources) == 1 else title_from_path(sources[0].parent)
        )
        resolved_subject = slugify(subject) if subject else subject_from_title(resolved_title)
        readable = resolved_subject.replace("_", " ")
        return cls(
            subject=resolved_subject,
            title=resolved_title,
            # The corpus title is appended by whoever renders this, so leave it out.
            description=description or f"{readable} expertise",
            locator=locator,
        )

    @property
    def label(self) -> str:
        """The subject as prose, e.g. 'groovy' -> 'groovy', 'spring_boot' -> 'spring boot'."""
        return self.subject.replace("_", " ")

    @property
    def headline(self) -> str:
        """Description with a leading capital, without flattening acronyms like MCP."""
        text = self.description.strip()
        if text and text[0].islower():
            return text[0].upper() + text[1:]
        return text

    @property
    def server_name(self) -> str:
        """MCP server name derived from the subject slug."""
        return f"{self.subject.replace('_', '-')}-expert"

    @property
    def scheme(self) -> str:
        """URI scheme for resources; underscores are not legal in a scheme."""
        return self.subject.replace("_", "-")

    @property
    def server_title(self) -> str:
        """Human-readable MCP server title."""
        return f"{self.label.title()} Expert"

    def tool_name(self, template: str) -> str:
        """Format a tool-name template with this identity's subject."""
        return template.format(subject=self.subject)

    def to_meta(self) -> dict[str, str]:
        """Serialize identity fields for index metadata storage."""
        return {
            "subject": self.subject,
            "title": self.title,
            "description": self.description,
            "locator": self.locator,
        }

    @classmethod
    def from_meta(cls, meta: dict[str, str | None]) -> Identity:
        """Reconstruct an identity from stored index metadata."""
        subject = meta.get("subject") or "subject"
        title = meta.get("title") or "the indexed corpus"
        return cls(
            subject=subject,
            title=title,
            description=meta.get("description") or f"expertise grounded in {title}",
            locator=meta.get("locator") or "page",
        )
