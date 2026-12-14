"""One ASGI app serving both the management UI and every subject's MCP endpoint.

Routes:
    /                    the UI
    /api/*               JSON used by the UI
    /mcp/<subject>       MCP streamable HTTP, one per indexed subject
    /health              unauthenticated liveness probe
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .. import config, retrieval, sources, store
from ..server import BearerAuthMiddleware
from .jobs import JobManager
from .registry import Registry, valid_name

STATIC_DIR = Path(__file__).parent / "static"


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def create_app(
    data_root: Path | None = None,
    documents_dir: Path | None = None,
    token: str | None = None,
) -> Starlette:
    """Build the management UI app with optional bearer auth.

    Args:
        data_root: Directory holding one folder per subject index.
        documents_dir: Where uploaded source documents are stored.
        token: Optional bearer token required for `/api` and `/mcp`.

    Returns:
        Configured Starlette application.
    """
    registry = Registry(data_root or config.DATA_ROOT)
    jobs = JobManager()
    uploads = Path(documents_dir or config.DOCUMENTS_DIR)
    registry.root.mkdir(parents=True, exist_ok=True)
    uploads.mkdir(parents=True, exist_ok=True)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as stack:
            await registry.start(app, stack)
            yield

    # -- API ---------------------------------------------------------------

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "server": "subject-matter-expert",
                "subjects": sorted(registry.mounted),
            }
        )

    async def list_subjects(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "subjects": registry.summaries(),
                "supported_formats": sorted(config.SUPPORTED_SUFFIXES),
                "jobs": jobs.recent(5),
            }
        )

    async def subject_overview(request: Request) -> JSONResponse:
        name = request.path_params["name"]
        expert = registry.expert(name)
        if expert is None:
            return _error(f"No such subject: {name}", 404)
        conn = expert.connection()
        return JSONResponse(
            {
                # `sections` stays the count from stats; `toc` carries the listing.
                **registry.summary(name),
                "document_stats": store.document_stats(conn),
                "chapters": store.list_chapters(conn),
                "toc": store.list_sections(conn)[:400],
            }
        )

    async def subject_search(request: Request) -> JSONResponse:
        name = request.path_params["name"]
        expert = registry.expert(name)
        if expert is None:
            return _error(f"No such subject: {name}", 404)
        query = (request.query_params.get("q") or "").strip()
        if not query:
            return JSONResponse({"query": "", "passages": []})
        try:
            limit = max(1, min(int(request.query_params.get("n", 8)), 25))
        except ValueError:
            limit = 8
        hits = retrieval.search(
            expert.connection(),
            query,
            limit=limit,
            prefer_code=request.query_params.get("code") == "1",
        )
        return JSONResponse(
            {
                "query": query,
                "passages": [
                    hit.to_dict(expert.identity.title, expert.multi_document) for hit in hits
                ],
            }
        )

    async def delete_subject(request: Request) -> JSONResponse:
        name = request.path_params["name"]
        if not valid_name(name):
            return _error("Invalid subject name")
        target = registry.root / name
        if not target.is_dir():
            return _error(f"No such subject: {name}", 404)
        registry.forget(name)
        shutil.rmtree(target, ignore_errors=True)
        return JSONResponse({"deleted": name})

    async def start_ingest(request: Request) -> JSONResponse:
        form = await request.form()
        subject = (form.get("subject") or "").strip().lower().replace(" ", "_")
        if not valid_name(subject):
            return _error(
                "Subject must be lowercase letters, digits, '-' or '_' (max 63 chars)."
            )

        uploaded = [f for f in form.getlist("files") if getattr(f, "filename", "")]
        target_dir = uploads / subject
        target_dir.mkdir(parents=True, exist_ok=True)

        saved: list[Path] = []
        for upload in uploaded:
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in config.SUPPORTED_SUFFIXES:
                return _error(f"Unsupported file type: {upload.filename}")
            destination = target_dir / Path(upload.filename).name
            with destination.open("wb") as handle:
                shutil.copyfileobj(upload.file, handle)
            saved.append(destination)

        # With no new uploads, re-index whatever is already in the subject's folder.
        try:
            all_sources = sources.collect_sources([target_dir])
        except (FileNotFoundError, ValueError) as exc:
            return _error(str(exc))

        job = await jobs.run_ingest(
            subject=subject,
            sources=all_sources,
            db_dir=registry.root / subject,
            title=(form.get("title") or "").strip() or None,
            description=(form.get("description") or "").strip() or None,
            with_embeddings=form.get("embeddings", "1") != "0",
            on_success=registry.refresh,
        )
        return JSONResponse(
            {"job": job.to_dict(), "added": [p.name for p in saved]},
            status_code=200 if job.status == "done" else 500,
        )

    async def job_status(request: Request) -> JSONResponse:
        job = jobs.get(request.path_params["job_id"])
        if job is None:
            return _error("No such job", 404)
        return JSONResponse(job.to_dict())

    async def index_page(_request: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html")

    routes = [
        Route("/", index_page),
        Route("/health", health),
        Route("/api/subjects", list_subjects),
        Route("/api/subjects/{name}", subject_overview),
        Route("/api/subjects/{name}", delete_subject, methods=["DELETE"]),
        Route("/api/subjects/{name}/search", subject_search),
        Route("/api/ingest", start_ingest, methods=["POST"]),
        Route("/api/jobs/{job_id}", job_status),
    ]

    app = Starlette(routes=routes, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    if token:
        # The UI sends the same bearer token from the browser, so protecting
        # /api and /mcp covers both audiences; static assets stay public.
        app.add_middleware(
            _ScopedAuth, token=token, protected=("/api", "/mcp"), exempt=("/health",)
        )
    return app


class _ScopedAuth(BearerAuthMiddleware):
    """Bearer auth applied only to the API and MCP paths."""

    def __init__(
        self,
        app: ASGIApp,
        token: str,
        protected: tuple[str, ...],
        exempt: tuple[str, ...],
    ) -> None:
        super().__init__(app, token)
        self.protected = protected
        self.exempt_paths = exempt

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        needs_auth = scope["type"] == "http" and path.startswith(self.protected)
        if not needs_auth or path in self.exempt_paths:
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def run(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    data_root: Path | None = None,
    documents_dir: Path | None = None,
    token: str | None = None,
) -> None:
    """Serve the management UI and mounted MCP endpoints."""
    import uvicorn

    app = create_app(data_root, documents_dir, token)
    if not token:
        print(
            f"WARNING: serving on {host}:{port} without a token. Anyone who can reach "
            "this port can read and modify your indexes. Set SME_TOKEN.",
            flush=True,
        )
    print(f"subject-matter-expert UI on http://{host}:{port}  (MCP at /mcp/<subject>)", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")
