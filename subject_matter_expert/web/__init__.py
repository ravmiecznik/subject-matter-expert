"""Management UI package: ASGI app, ingest jobs, and per-subject MCP mounts."""

from .app import create_app, run

__all__ = ["create_app", "run"]
