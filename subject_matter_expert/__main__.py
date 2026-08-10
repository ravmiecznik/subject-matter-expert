"""CLI: ingest a corpus, query the index, or run the MCP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import config, ingest, retrieval, store


def _cmd_ingest(args: argparse.Namespace) -> int:
    """Build an index from the provided sources."""
    paths = args.source or ([Path(config.DEFAULT_SOURCE)] if config.DEFAULT_SOURCE else [])
    if not paths:
        print(
            "No source given. Pass one or more files or directories, e.g.\n"
            "  python -m subject_matter_expert ingest book.pdf\n"
            "  python -m subject_matter_expert ingest ./docs --subject kubernetes",
            file=sys.stderr,
        )
        return 1
    ingest.build(
        paths,
        subject=args.subject,
        title=args.title,
        description=args.description,
        with_embeddings=not args.no_embeddings,
        model_name=args.model,
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    """Query the local index and print matching passages."""
    conn = store.connect()
    title = store.get_meta(conn, "title", "") or ""
    multi = len(store.documents(conn)) > 1
    hits = retrieval.search(
        conn,
        args.query,
        limit=args.limit,
        prefer_code=args.code,
        chapter_number=args.chapter,
        document=args.document,
    )
    if args.json:
        print(json.dumps([hit.to_dict(title, multi) for hit in hits], indent=2))
        return 0
    if not hits:
        print("No matches.")
        return 1
    for rank, hit in enumerate(hits, start=1):
        print(f"\n[{rank}] {hit.citation(title, multi)}  (score {hit.score:.4f})")
        print("-" * 78)
        print(hit.text[: args.chars])
    return 0


def _cmd_status(_: argparse.Namespace) -> int:
    """Print index statistics as JSON."""
    conn = store.connect()
    summary = store.stats(conn)
    summary["semantic_search"] = retrieval.vector_search_available(conn)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the single-subject MCP server."""
    if not config.DB_PATH.exists() and not args.allow_empty:
        print(
            f"Index missing at {config.DB_PATH}. "
            "Run `python -m subject_matter_expert ingest <source>` first, "
            "or pass --allow-empty to start anyway.",
            file=sys.stderr,
        )
        return 1
    from . import server

    kwargs: dict[str, Any] = {}
    if args.transport == "streamable-http":
        kwargs = {
            "host": args.host,
            "port": args.port,
            "path": args.path,
            "token": args.token or os.environ.get("SME_TOKEN"),
            "allowed_hosts": args.allowed_host or None,
        }
    elif args.transport == "sse":
        kwargs = {"host": args.host, "port": args.port}
    server.main(transport=args.transport, allow_empty=args.allow_empty, **kwargs)
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    """Run the multi-subject management UI."""
    from .web import run

    run(
        host=args.host,
        port=args.port,
        data_root=args.data_root,
        documents_dir=args.documents,
        token=args.token or os.environ.get("SME_TOKEN"),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(prog="subject-matter-expert", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="build the index from PDFs or text files")
    p_ingest.add_argument(
        "source", nargs="*", type=Path, help="files or directories (.pdf, .txt, .md, .rst, .adoc)"
    )
    p_ingest.add_argument("--subject", default=None, help="slug used in tool names, e.g. groovy")
    p_ingest.add_argument("--title", default=None, help="corpus title used in citations")
    p_ingest.add_argument("--description", default=None, help="what this server is expert in")
    p_ingest.add_argument(
        "--no-embeddings", action="store_true", help="keyword-only index (no model download)"
    )
    p_ingest.add_argument("--model", default=None, help="sentence-transformers model name")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_search = sub.add_parser("search", help="query the index from the terminal")
    p_search.add_argument("query")
    p_search.add_argument("-n", "--limit", type=int, default=5)
    p_search.add_argument("--chapter", type=int, default=None)
    p_search.add_argument("--document", default=None, help="restrict to one source document")
    p_search.add_argument("--code", action="store_true", help="bias toward code listings")
    p_search.add_argument("--chars", type=int, default=900, help="preview length per passage")
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    p_status = sub.add_parser("status", help="show index statistics")
    p_status.set_defaults(func=_cmd_status)

    p_serve = sub.add_parser("serve", help="run the MCP server")
    p_serve.add_argument(
        "--transport", choices=["stdio", "sse", "streamable-http"], default="stdio"
    )
    p_serve.add_argument(
        "--host", default="127.0.0.1", help="bind address; use 0.0.0.0 to accept remote clients"
    )
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--path", default="/mcp", help="HTTP path for the MCP endpoint")
    p_serve.add_argument(
        "--token", default=None, help="require this bearer token (defaults to $SME_TOKEN)"
    )
    p_serve.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="enable DNS rebinding protection for this Host header; repeatable",
    )
    p_serve.add_argument(
        "--allow-empty",
        action="store_true",
        help="start even when nothing is indexed yet, creating an empty index",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_web = sub.add_parser(
        "web", help="run the management UI plus one MCP endpoint per subject"
    )
    p_web.add_argument(
        "--host", default="127.0.0.1", help="bind address; use 0.0.0.0 to accept remote clients"
    )
    p_web.add_argument("--port", type=int, default=8000)
    p_web.add_argument(
        "--data-root", type=Path, default=None, help="directory holding one folder per subject"
    )
    p_web.add_argument(
        "--documents", type=Path, default=None, help="where uploaded documents are stored"
    )
    p_web.add_argument(
        "--token", default=None, help="require this bearer token (defaults to $SME_TOKEN)"
    )
    p_web.set_defaults(func=_cmd_web)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected subcommand."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
