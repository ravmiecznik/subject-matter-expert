"""End-to-end check: exercise every tool over stdio, or against a remote HTTP server.

    python scripts/smoke_test.py
    python scripts/smoke_test.py --url http://127.0.0.1:8000/mcp/groovy --token SECRET

Tool names are derived from the indexed subject, so they are discovered at runtime
rather than hardcoded.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent


def preview(result: Any) -> str:
    """Format a tool-call result as a short terminal preview."""
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            data = json.loads(text)
            if isinstance(data, dict) and data.get("passages"):
                lines = [f"    {p['citation']}" for p in data["passages"][:3]]
                return f"{len(data['passages'])} passages\n" + "\n".join(lines)
            return "    " + json.dumps(data)[:220]
    return "    <no content>"


@contextlib.asynccontextmanager
async def open_streams(
    url: str | None, token: str | None
) -> AsyncIterator[tuple[Any, Any]]:
    """Yield MCP read/write streams over HTTP or local stdio."""
    if url:
        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

        headers = {"Authorization": f"Bearer {token}"} if token else None
        async with create_mcp_http_client(headers=headers) as http_client:
            async with streamable_http_client(url, http_client=http_client) as streams:
                yield streams[0], streams[1]
        return

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "subject_matter_expert", "serve"],
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write):
        yield read, write


def plan(tool_names: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """Match discovered tools to sample arguments by their verb."""
    def find(*fragments: str) -> str | None:
        for name in tool_names:
            if all(fragment in name for fragment in fragments):
                return name
        return None

    calls: list[tuple[str, dict[str, Any]]] = []
    for name, args in (
        (find("index_status"), {}),
        (find("search"), {"query": "closure", "limit": 3}),
        (find("explain"), {"topic": "closure delegate"}),
        (find("find", "example"), {"pattern": "builder", "limit": 2}),
        (find("lookup"), {"section": "5.5", "max_passages": 2}),
        (find("list", "chapters"), {}),
        (find("list", "sections"), {}),
    ):
        if name:
            calls.append((name, args))
    return calls


async def main(url: str | None = None, token: str | None = None) -> int:
    """Run the smoke test against stdio or a remote MCP endpoint.

    Args:
        url: Optional streamable-HTTP MCP URL. When omitted, starts a local stdio server.
        token: Optional bearer token for authenticated HTTP endpoints.

    Returns:
        Process exit code: 0 on success, 1 if any tool call reports an error.
    """
    async with open_streams(url, token) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            info = init.server_info
            print(f"connected to {info.name} v{info.version} via {url or 'stdio'}")

            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            print("tools:", ", ".join(names))

            for name, args in plan(names):
                result = await session.call_tool(name, args)
                status = "ERROR" if result.is_error else "ok"
                print(f"\n[{status}] {name}({json.dumps(args)})")
                print(preview(result))
                if result.is_error:
                    return 1

            resources = await session.list_resources()
            templates = await session.list_resource_templates()
            print(
                "\nresources:",
                ", ".join(str(r.uri) for r in resources.resources)
                or "(none)",
                "| templates:",
                ", ".join(t.uri_template for t in templates.resource_templates) or "(none)",
            )
            if resources.resources:
                toc_uri = str(resources.resources[0].uri)
                payload = json.loads((await session.read_resource(toc_uri)).contents[0].text)
                print(f"resource {toc_uri} -> {len(payload['sections'])} sections")

    print("\nSMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=None, help="MCP endpoint, e.g. http://host:8000/mcp")
    parser.add_argument("--token", default=None, help="bearer token, if the server requires one")
    cli = parser.parse_args()
    raise SystemExit(asyncio.run(main(cli.url, cli.token)))
