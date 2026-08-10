"""Hosts one MCP endpoint per indexed subject inside a single ASGI app.

Each subject is a directory under the data root holding its own index. Its MCP
server is exposed at /mcp/<subject>, and new subjects can be mounted while the
process is running, so ingesting through the UI does not require a restart.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starlette.applications import Starlette

from .. import config, retrieval, store
from ..server import Expert, create_server

SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")


def valid_name(name: str) -> bool:
    """Guard the path segment: subject names become directories and URLs."""
    return bool(SAFE_NAME.match(name)) and ".." not in name


@dataclass
class Mounted:
    """A subject MCP endpoint currently attached to the parent app."""

    name: str
    expert: Expert
    path: str


class Registry:
    """Discover, mount, and summarize per-subject MCP servers."""

    def __init__(self, root: Path | None = None) -> None:
        """Create a registry rooted at the given data directory."""
        self.root = Path(root or config.DATA_ROOT)
        self.mounted: dict[str, Mounted] = {}
        self._app: Starlette | None = None
        self._stack: contextlib.AsyncExitStack | None = None

    # -- discovery ---------------------------------------------------------

    def index_path(self, name: str) -> Path:
        """Return the SQLite index path for a subject."""
        return self.root / name / config.INDEX_FILENAME

    def discover(self) -> list[str]:
        """List subject directories that already contain an index."""
        if not self.root.exists():
            return []
        return sorted(
            child.name
            for child in self.root.iterdir()
            if child.is_dir()
            and valid_name(child.name)
            and (child / config.INDEX_FILENAME).exists()
        )

    # -- lifecycle ---------------------------------------------------------

    async def start(self, app: Starlette, stack: contextlib.AsyncExitStack) -> None:
        """Bind to the parent app and mount every discovered subject."""
        self._app = app
        self._stack = stack
        for name in self.discover():
            await self.mount(name)

    async def mount(self, name: str) -> Mounted | None:
        """Attach a subject's MCP endpoint to the running app."""
        if name in self.mounted:
            return self.mounted[name]
        if self._app is None or self._stack is None:
            raise RuntimeError("Registry.start must run before mounting")
        if not self.index_path(name).exists():
            return None

        path = f"/mcp/{name}"
        server, expert = create_server(db_path=self.index_path(name))
        # host="0.0.0.0" keeps the SDK from auto-enabling localhost-only DNS
        # rebinding protection, which would reject LAN and reverse-proxy clients.
        sub = server.streamable_http_app(streamable_http_path=path, host="0.0.0.0")

        # The transport's whole lifespan is its session manager; run it in the
        # app's exit stack and lift its routes into the parent router.
        await self._stack.enter_async_context(sub.router.lifespan_context(sub))
        self._app.router.routes.extend(sub.routes)

        entry = Mounted(name=name, expert=expert, path=path)
        self.mounted[name] = entry
        return entry

    async def refresh(self, name: str) -> Mounted | None:
        """Call after (re)ingesting: mount a new subject or reload an existing one."""
        if name in self.mounted:
            self.mounted[name].expert.reload()
            return self.mounted[name]
        return await self.mount(name)

    # -- reporting ---------------------------------------------------------

    def summary(self, name: str) -> dict[str, Any]:
        """Build a UI-facing summary for one subject."""
        entry = self.mounted.get(name)
        if entry is None:
            return {"name": name, "mounted": False, "mcp_path": None}
        conn = entry.expert.connection()
        stats = store.stats(conn)
        identity = entry.expert.identity
        return {
            "name": name,
            "mounted": True,
            "mcp_path": entry.path,
            "subject": identity.subject,
            "title": identity.title,
            "description": identity.description,
            "locator": identity.locator,
            "tool_prefix": identity.tool_name("search_{subject}"),
            "semantic_search": retrieval.vector_search_available(conn),
            **stats,
        }

    def summaries(self) -> list[dict[str, Any]]:
        """Summaries for every currently mounted subject."""
        return [self.summary(name) for name in sorted(self.mounted)]

    def expert(self, name: str) -> Expert | None:
        """Return the Expert for a mounted subject, if present."""
        entry = self.mounted.get(name)
        return entry.expert if entry else None

    def forget(self, name: str) -> None:
        """Drop a deleted subject. Its route stays but will 404 on a fresh index."""
        entry = self.mounted.pop(name, None)
        if entry is None:
            return
        with contextlib.suppress(Exception):
            retrieval.invalidate(entry.expert.connection())
            entry.expert.connection().close()
