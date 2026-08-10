"""MCP server exposing subject-matter expertise grounded in an indexed corpus.

The server's name, instructions, tool names and resource scheme are all derived
from the identity stored in the index, so the same code serves any subject.
"""

from __future__ import annotations

import hmac
import sqlite3
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from . import config, retrieval, store
from .identity import Identity
from .store import Hit

INSTRUCTIONS_TEMPLATE = """\
{description}, grounded in "{title}".

Use these tools before answering {label} questions instead of relying on memory:
- {search}: general passage retrieval over the whole corpus.
- {explain}: prose and code passages for a concept.
- {example}: concrete examples of an API, command, or idiom.
- {lookup} / {chapters}: navigate the corpus by its table of contents.

Every passage carries a `citation` field. Quote or cite it when you use the
content, prefer the corpus's conventions over invented ones, and say so
explicitly when the retrieved passages do not cover the question.\
"""


class Expert:
    """Bundles the index connection with the identity read out of it."""

    def __init__(self, db_path: Path | str | None = None, allow_empty: bool = False) -> None:
        """Open (or lazily create) an expert bound to one index database.

        Args:
            db_path: Path to the SQLite index. Defaults to `config.DB_PATH`.
            allow_empty: When True, create an empty index if the file is missing.
        """
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._db_path = db_path
        self._allow_empty = allow_empty
        self.identity = Identity.from_meta(store.all_meta(self.connection()))
        self.documents = store.documents(self.connection())

    @property
    def db_path(self) -> Path:
        """Resolved filesystem path of the backed index."""
        return Path(self._db_path) if self._db_path else config.DB_PATH

    def reload(self) -> None:
        """Pick up a rebuilt index without restarting the process."""
        conn = self.connection()
        retrieval.invalidate(conn)
        self.identity = Identity.from_meta(store.all_meta(conn))
        self.documents = store.documents(conn)

    def connection(self) -> sqlite3.Connection:
        """Return the shared SQLite connection, opening it on first use."""
        with self._lock:
            if self._conn is None:
                # allow_empty lets a container start before anything is ingested,
                # so a UI can accept its first upload against a running server.
                self._conn = store.connect(self._db_path, create=self._allow_empty)
                if self._allow_empty:
                    store.initialize(self._conn)
            return self._conn

    @property
    def multi_document(self) -> bool:
        """Whether citations should include the source document name."""
        return len(self.documents) > 1

    def render(
        self,
        hits: Sequence[Hit],
        query: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Format retrieval hits into the standard tool response payload."""
        if not hits:
            return {
                "query": query,
                "passages": [],
                "note": (
                    f"No passage in {self.identity.title} matched. Answer from general "
                    "knowledge and state that the indexed corpus was not the source."
                ),
            }
        payload: dict[str, Any] = {
            "query": query,
            "source": self.identity.title,
            "passages": [
                hit.to_dict(self.identity.title, self.multi_document) for hit in hits
            ],
        }
        if extra:
            payload.update(extra)
        return payload


def create_server(
    db_path: Path | str | None = None, allow_empty: bool = False
) -> tuple[MCPServer, Expert]:
    """Build an MCP server and expert bound to one index.

    Args:
        db_path: Path to the SQLite index. Defaults to `config.DB_PATH`.
        allow_empty: When True, allow starting against a missing/empty index.

    Returns:
        The configured MCP server and its backing Expert.
    """
    expert = Expert(db_path, allow_empty=allow_empty)
    identity = expert.identity
    label = identity.label

    names = {
        "search": identity.tool_name("search_{subject}"),
        "explain": identity.tool_name("explain_{subject}_concept"),
        "example": identity.tool_name("find_{subject}_example"),
        "lookup": identity.tool_name("lookup_{subject}_section"),
        "chapters": identity.tool_name("list_{subject}_chapters"),
        "sections": identity.tool_name("list_{subject}_sections"),
        "status": identity.tool_name("{subject}_index_status"),
    }

    server = MCPServer(
        name=identity.server_name,
        title=identity.server_title,
        version="0.2.0",
        instructions=INSTRUCTIONS_TEMPLATE.format(
            description=identity.headline,
            title=identity.title,
            label=label,
            **names,
        ),
    )

    def search(
        query: Annotated[str, Field(description="Natural-language question or keyword")],
        limit: Annotated[int, Field(description="Number of passages", ge=1, le=20)] = 6,
        prefer_code: Annotated[
            bool, Field(description="Bias results toward code or command listings")
        ] = False,
        chapter: Annotated[
            int | None, Field(description="Restrict to a chapter number", ge=1)
        ] = None,
        document: Annotated[
            str | None, Field(description="Restrict to one source document")
        ] = None,
    ) -> dict[str, Any]:
        hits = retrieval.search(
            expert.connection(),
            query,
            limit=limit,
            prefer_code=prefer_code,
            chapter_number=chapter,
            document=document,
        )
        return expert.render(hits, query)

    def explain_concept(
        topic: Annotated[str, Field(description="Concept to explain")],
        depth: Annotated[
            Literal["brief", "normal", "deep"],
            Field(description="How much material to gather"),
        ] = "normal",
    ) -> dict[str, Any]:
        budget = {"brief": 3, "normal": 6, "deep": 12}[depth]
        conn = expert.connection()

        merged = retrieval.search(conn, topic, limit=budget)
        seen = {hit.id for hit in merged}
        for hit in retrieval.search(conn, topic, limit=max(2, budget // 3), prefer_code=True):
            if hit.id not in seen:
                seen.add(hit.id)
                merged.append(hit)

        return expert.render(
            merged,
            topic,
            {
                "guidance": (
                    "Synthesize an explanation from these passages, cite the sections "
                    "you use, and adapt the examples rather than inventing them."
                )
            },
        )

    def find_example(
        pattern: Annotated[str, Field(description="API, command, or idiom to demonstrate")],
        limit: Annotated[int, Field(description="Number of listings", ge=1, le=15)] = 4,
    ) -> dict[str, Any]:
        hits = retrieval.search(expert.connection(), pattern, limit=limit, prefer_code=True)
        return expert.render(
            hits,
            pattern,
            {"guidance": "Prefer adapting these listings over writing from memory."},
        )

    def lookup_section(
        section: Annotated[str, Field(description="Section number or title fragment")],
        max_passages: Annotated[int, Field(description="Passage cap", ge=1, le=30)] = 8,
    ) -> dict[str, Any]:
        hits = store.chunks_for_section(expert.connection(), section, limit=max_passages)
        if not hits:
            return {
                "query": section,
                "passages": [],
                "note": f"No such section. Call {names['chapters']} to browse the outline.",
            }
        return expert.render(hits, section)

    def list_chapters() -> dict[str, Any]:
        return {
            "source": expert.identity.title,
            "documents": expert.documents,
            "chapters": store.list_chapters(expert.connection()),
        }

    def list_sections(
        chapter: Annotated[int | None, Field(description="Chapter number", ge=1)] = None,
    ) -> dict[str, Any]:
        return {"chapter": chapter, "sections": store.list_sections(expert.connection(), chapter)}

    def index_status() -> dict[str, Any]:
        conn = expert.connection()
        summary = store.stats(conn)
        summary["semantic_search"] = retrieval.vector_search_available(conn)
        summary["retrieval_mode"] = (
            "hybrid" if summary["semantic_search"] else "keyword-only (BM25)"
        )
        summary["database"] = str(expert.db_path)
        return summary

    server.add_tool(
        search,
        name=names["search"],
        title=f"Search {identity.title}",
        description=(
            f"Hybrid keyword + semantic search over {identity.title}. Returns passages "
            f"with citations. Use for any {label} question."
        ),
    )
    server.add_tool(
        explain_concept,
        name=names["explain"],
        title=f"Explain a {label} concept",
        description=(
            f"Gather {identity.title}'s explanation of a {label} concept together with "
            "supporting examples."
        ),
    )
    server.add_tool(
        find_example,
        name=names["example"],
        title=f"Find a {label} example",
        description=(
            f"Retrieve listings from {identity.title} demonstrating an API, command, or idiom."
        ),
    )
    server.add_tool(
        lookup_section,
        name=names["lookup"],
        title="Look up a section",
        description=(
            "Read a specific section by number ('7.2.1') or title substring. "
            f"Use after {names['chapters']} to read in order."
        ),
    )
    server.add_tool(
        list_chapters,
        name=names["chapters"],
        title="List chapters",
        description="List the corpus's documents and chapters, for orienting before a lookup.",
    )
    server.add_tool(
        list_sections,
        name=names["sections"],
        title="List sections",
        description="List section headings, optionally restricted to one chapter.",
    )
    server.add_tool(
        index_status,
        name=names["status"],
        title="Index status",
        description="Report what is indexed and whether semantic search is active.",
    )

    scheme = identity.scheme

    @server.resource(
        f"{scheme}://toc",
        name="Table of contents",
        description=f"Full outline of {identity.title}",
        mime_type="application/json",
    )
    def toc_resource() -> dict[str, Any]:
        conn = expert.connection()
        return {"chapters": store.list_chapters(conn), "sections": store.list_sections(conn)}

    @server.resource(
        f"{scheme}://chapter/{{chapter}}",
        name="Chapter text",
        description="Indexed passages of one chapter",
        mime_type="application/json",
    )
    def chapter_resource(chapter: str) -> dict[str, Any]:
        hits = store.chunks_for_chapter(expert.connection(), int(chapter))
        return {
            "chapter": int(chapter),
            "passages": [
                hit.to_dict(identity.title, expert.multi_document) for hit in hits
            ],
        }

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        """Unauthenticated liveness probe, so remote clients can test reachability."""
        return JSONResponse({"status": "ok", "server": identity.server_name})

    return server, expert


class BearerAuthMiddleware:
    """Pure-ASGI bearer check.

    Deliberately not a Starlette BaseHTTPMiddleware: that buffers responses and
    would break the streaming transport.
    """

    def __init__(
        self,
        app: ASGIApp,
        token: str,
        exempt: frozenset[str] = frozenset({"/health"}),
    ) -> None:
        """Wrap an ASGI app with bearer-token authentication.

        Args:
            app: Downstream ASGI application.
            token: Expected bearer token value (without the `Bearer ` prefix).
            exempt: Paths that skip authentication.
        """
        self.app = app
        self.expected = f"Bearer {token}"
        self.exempt = exempt

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Authenticate HTTP requests before forwarding them downstream."""
        if scope["type"] != "http" or scope.get("path") in self.exempt:
            await self.app(scope, receive, send)
            return

        provided = ""
        for key, value in scope.get("headers") or []:
            if key == b"authorization":
                provided = value.decode("latin-1")
                break

        if not hmac.compare_digest(provided, self.expected):
            response = PlainTextResponse(
                "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def run_http(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    path: str = "/mcp",
    token: str | None = None,
    allowed_hosts: list[str] | None = None,
    allow_empty: bool = False,
) -> None:
    """Serve over streamable HTTP, optionally behind a bearer token."""
    import uvicorn

    server, expert = create_server(allow_empty=allow_empty)

    security = None
    if allowed_hosts:
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=[f"http://{h}" for h in allowed_hosts]
            + [f"https://{h}" for h in allowed_hosts],
        )

    app = server.streamable_http_app(
        streamable_http_path=path, transport_security=security, host=host
    )
    if token:
        app = BearerAuthMiddleware(app, token)
    else:
        print(
            f"WARNING: serving on {host}:{port} without a token. Anyone who can reach "
            "this port can read the indexed text. Set SME_TOKEN or keep the server on "
            "localhost behind an SSH tunnel.",
            file=sys.stderr,
        )

    # Warm the vectors before accepting traffic, so the first remote call is not
    # paying model load latency.
    retrieval.vector_search_available(expert.connection())

    print(
        f"{expert.identity.server_name} listening on http://{host}:{port}{path}",
        file=sys.stderr,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


def main(transport: str = "stdio", allow_empty: bool = False, **kwargs: Any) -> None:
    """Run the MCP server over the requested transport."""
    if transport == "streamable-http":
        run_http(allow_empty=allow_empty, **kwargs)
        return
    server, _ = create_server(allow_empty=allow_empty)
    server.run(transport=transport, **kwargs)


if __name__ == "__main__":
    main()
