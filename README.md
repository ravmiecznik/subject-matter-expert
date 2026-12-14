# subject-matter-expert

Turn a pile of documents into a **subject-matter-expert MCP server**. Point it at PDFs,
Word documents, Markdown, or plain text; it builds a searchable index and exposes retrieval tools that return
passages with citations, so any MCP-capable agent can ground its answers in *your* material
instead of its memory.

Nothing about the engine is subject-specific. The subject comes from the corpus you index:
feed it `groovy.pdf` and you get a Groovy expert whose tools are named `search_groovy`;
feed it your team's runbooks and you get a runbook expert.

No LLM runs inside this server — it is deterministic retrieval, and the calling agent does the
reasoning. See [HOW-IT-WORKS.md](HOW-IT-WORKS.md) for the design rationale.

## How it works

```
your documents (.pdf, .docx, .md, .txt, .rst, .adoc)
      |  ingest: outline/headings -> sections -> overlapping chunks
      v
data/index.sqlite3        FTS5 keyword index + 384-dim vectors + identity
      |  retrieval: BM25 + cosine similarity, fused with reciprocal rank fusion
      v
MCP server (stdio / SSE / streamable-http)  ->  your agent
```

There are two ways to run it. `serve` exposes one index over a single MCP endpoint, which is
what you want for a local stdio setup. `web` (used by the Docker image) serves a management UI
*and* one MCP endpoint per subject from the same port — see [Run with Docker](#run-with-docker).

Chunk boundaries follow the document's own structure — a PDF outline, Word heading styles, or
Markdown/RST/AsciiDoc headings — so every passage knows its chapter, section, and position.
PDFs cite pages; text and Word files cite line/paragraph numbers. Front matter and
back-of-book indexes are skipped, because a book index is a bag of every term in the book and
wrecks keyword search.

Retrieval is hybrid. BM25 catches exact names (`MarkupBuilder`, `?.`), vectors catch
paraphrases ("how do I stop null checks blowing up"), and reciprocal rank fusion merges the two
rankings. Without `sentence-transformers` installed, the server degrades to keyword-only rather
than failing.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[embeddings]"    # omit [embeddings] for keyword-only
```

## Index a corpus

```bash
# a PDF
.venv/bin/python -m subject_matter_expert ingest groovy.pdf \
    --subject groovy --title "groovy.pdf"

# a folder of docs, recursively
.venv/bin/python -m subject_matter_expert ingest ./notes --subject golang

# several sources at once
.venv/bin/python -m subject_matter_expert ingest handbook.pdf ./runbooks notes.md --subject platform
```

`--subject` is the slug used in tool names and the resource scheme; it is guessed from the
title when omitted. `--title` is what appears in citations. Both are stored in the index, and
the server reads them back at startup — that is the only thing that makes it "a Groovy expert".

Indexing a large PDF takes about a minute and writes `data/<subject>/index.sqlite3`. The
first run downloads the embedding model (~130 MB). For a fast, dependency-light index:

```bash
.venv/bin/python -m subject_matter_expert ingest ./docs --no-embeddings
```

| Format | Structure from | Citations use |
|--------|----------------|---------------|
| `.pdf` | the PDF outline, falling back to per-page units | printed page numbers |
| `.docx` | Word heading styles (`Heading 1`…), tables kept in order | paragraph numbers |
| `.md`, `.markdown` | ATX (`##`) and setext headings, fenced code preserved | line numbers |
| `.rst` | underlined headings, discovered in order of appearance | line numbers |
| `.adoc` | `==` headings | line numbers |
| `.txt` | numbered headings if present, otherwise one unit per file | line numbers |

## Try it from the terminal

```bash
.venv/bin/python -m subject_matter_expert search "how does the closure delegate work" -n 3
.venv/bin/python -m subject_matter_expert search "MarkupBuilder" --code
.venv/bin/python -m subject_matter_expert status
.venv/bin/python scripts/smoke_test.py     # exercises every tool over stdio
```

## Connect an agent

**Local stdio** (client starts the process):

```json
{
  "mcpServers": {
    "groovy-expert": {
      "command": "python",
      "args": ["-m", "subject_matter_expert", "serve"],
      "cwd": "/path/to/subject-matter-expert",
      "env": {
        "SME_DATA": "/path/to/subject-matter-expert/data/groovy"
      }
    }
  }
}
```

**Docker / `web`** (client connects to a running HTTP endpoint):

```json
{
  "mcpServers": {
    "groovy-expert": {
      "url": "http://127.0.0.1:8000/mcp/groovy"
    }
  }
}
```

If you set `SME_TOKEN`, add `"headers": { "Authorization": "Bearer your-token" }`.
See [mcp.example.json](mcp.example.json) for both shapes.

## Tools

Tool names are derived from the subject, so several experts can be connected at once without
ambiguity. With `--subject groovy` you get:

| Tool | Use it for |
|------|------------|
| `search_groovy` | Any question; hybrid search over the whole corpus |
| `explain_groovy_concept` | A concept, with prose and supporting examples gathered together |
| `find_groovy_example` | Code or command listings for an API or idiom |
| `lookup_groovy_section` | A known section by number (`5.5.2`) or title fragment |
| `list_groovy_chapters` / `list_groovy_sections` | Browsing the outline |
| `groovy_index_status` | What is indexed and whether semantic search is active |

Resources: `groovy://toc` and `groovy://chapter/{n}`.

Every passage carries a `citation` such as
`groovy.pdf, ch. 7, 7.1.3 Safe dereferencing with the ?. operator, pp. 172-173`,
plus `location`, `document`, and an `is_code_heavy` flag. When nothing matches, the tools say so
explicitly, so the calling agent knows to fall back to general knowledge rather than inventing a
citation.

## Run with Docker

```bash
cp .env.example .env          # set SME_TOKEN if you will expose the port
docker compose up -d expert
```

`-d` runs the container in the background. The `expert` service sets
`restart: unless-stopped`, so after the first successful start Docker brings it back up on
reboot and whenever the Docker daemon starts — unless you stopped it yourself with
`docker compose stop` (or `docker stop`). Ensure the Docker service itself is enabled on boot
(`sudo systemctl enable --now docker` on systemd hosts).

Useful checks:

```bash
docker compose ps
docker compose logs -f expert
```

Open <http://localhost:8000>. Drag documents onto the page, give the subject a name, and the
index is built in the background. Agents connect to `http://localhost:8000/mcp/<subject>`.

One container hosts every index it finds, each at its own MCP endpoint with its own tool names:
`/mcp/groovy` exposes `search_groovy`, `/mcp/handbook` exposes `search_handbook`. Newly ingested
subjects are mounted while the process runs, so no restart is needed after an upload.

The UI also gives each index an overview — passage and section counts, retrieval mode,
table of contents — and a search box that runs the same hybrid retrieval the agent tools use, so
you can see exactly what an agent would get back. URLs are shareable:
`#/groovy/closure%20delegate` links straight to a search.

### The CLI in a container

The `cli` service runs one-shot commands against the same volumes:

```bash
docker compose run --rm cli ingest /documents/book.pdf --subject groovy
SME_SUBJECT=groovy docker compose run --rm cli search "closure delegate" -n 3
SME_SUBJECT=groovy docker compose run --rm cli status
```

`SME_SUBJECT` picks which index those single-index commands act on; the web app serves all of
them regardless.

### Layout inside the container

| Path | Holds | Mounted from |
|------|-------|--------------|
| `/data/<subject>/index.sqlite3` | One index per subject | `./data` |
| `/documents/<subject>/` | Uploaded and mounted source files | `./documents` |
| `/models` | Embedding model cache | named volume |

### Notes

The port binds to `127.0.0.1` by default, because the index contains your documents' text and
the API can create and delete indexes. Set `SME_BIND=0.0.0.0` only together with `SME_TOKEN`,
which then guards the UI, the API, and every MCP endpoint. The browser prompts for the token
and stores it locally.

The image is ~1.8 GB because CPU-only torch and the embedding model are baked in, which buys
offline starts and no cold-start download. For a much smaller keyword-only image:

```bash
INSTALL_EMBEDDINGS=false docker compose build
```

### Without Docker

```bash
.venv/bin/python -m subject_matter_expert web --data-root ./data --port 8000
```

## Running multiple experts

One index holds one subject. To serve several, give each its own data directory and its own
entry in the client config:

```bash
SME_DATA=~/indexes/groovy  python -m subject_matter_expert ingest groovy.pdf --subject groovy
SME_DATA=~/indexes/k8s     python -m subject_matter_expert ingest ./k8s-docs --subject kubernetes
```

```json
{
  "mcpServers": {
    "groovy-expert":     { "command": "python", "args": ["-m", "subject_matter_expert", "serve"],
                           "env": { "SME_DATA": "/path/to/indexes/groovy" } },
    "kubernetes-expert": { "command": "python", "args": ["-m", "subject_matter_expert", "serve"],
                           "env": { "SME_DATA": "/path/to/indexes/k8s" } }
  }
}
```

Under Docker, add a second service alongside `expert` reusing the same `x-sme-common` anchor,
with its own `SME_DATA` and published port.

## Calling it from another machine

The stdio config above only works when the client and server are on the same box. For a
remote agent, run the streamable-HTTP transport instead. Pick one of these three setups.

### SSH tunnel — nothing exposed to the network

Keep the server on loopback and let SSH carry the traffic. Nothing else can reach the port,
and the tunnel is already encrypted and authenticated.

```bash
# on the machine that hosts the index
.venv/bin/python -m subject_matter_expert serve --transport streamable-http --port 8000

# on the client machine
ssh -N -L 8000:127.0.0.1:8000 user@host
```

The client then points at `http://127.0.0.1:8000/mcp` as if the server were local.
With Docker/`web`, tunnel to the same port and use `http://127.0.0.1:8000/mcp/<subject>`.

### Token over a private network (LAN, VPN, Tailscale)

Bind to all interfaces and require a bearer token. Generate one with
`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`.

```bash
export SME_TOKEN="paste-the-generated-token"
.venv/bin/python -m subject_matter_expert serve \
    --transport streamable-http --host 0.0.0.0 --port 8000 \
    --allowed-host sme-host.local:8000
```

The token is optional — without one the server still runs and prints a warning — but anyone who
can reach the port can then read your indexed text. `--allowed-host` turns on DNS-rebinding
protection, rejecting requests whose `Host` header you did not authorize. `GET /health` stays
unauthenticated so you can test reachability.

Client config:

```json
{
  "mcpServers": {
    "groovy-expert": {
      "url": "http://sme-host.local:8000/mcp/groovy",
      "headers": { "Authorization": "Bearer paste-the-generated-token" }
    }
  }
}
```

For a single-index `serve` process the path is `/mcp` instead of `/mcp/<subject>`.

### Public internet

Don't expose this directly. Put it behind a reverse proxy that terminates TLS (Caddy, nginx,
Cloudflare Tunnel), keep the bearer token, and set `--allowed-host` to your real hostname.
A plain-HTTP token travels in cleartext, so TLS is not optional once traffic leaves a
trusted network.

### Verify the remote connection

```bash
curl http://sme-host.local:8000/health
.venv/bin/python scripts/smoke_test.py --url http://sme-host.local:8000/mcp/groovy --token "$SME_TOKEN"
```

The smoke test discovers the tool names, runs every tool against the remote server, and prints
the citations it got back.

### Serving options

| Flag | Default | Purpose |
|------|---------|---------|
| `--host` | `127.0.0.1` | Bind address; `0.0.0.0` accepts remote clients |
| `--port` | `8000` | TCP port |
| `--path` | `/mcp` | HTTP path of the MCP endpoint |
| `--token` | `$SME_TOKEN` | Require this bearer token |
| `--allowed-host` | none | Allowed `Host` header; repeatable, enables rebinding protection |

One caveat: the server holds a single SQLite connection and an in-memory copy of the vectors,
which is fine for a handful of agents. If you need real concurrency, run several instances
behind a load balancer — the index is read-only at serve time.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `SME_DATA` | `./data` | Index location for the single-index commands |
| `SME_DATA_ROOT` | `./data` | Parent of the per-subject index folders the web app serves |
| `SME_DOCUMENTS` | `./documents` | Where the web app stores uploads |
| `SME_SOURCE` | none | Default source path, so `ingest` can take no arguments |
| `SME_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any sentence-transformers model |
| `SME_CHUNK_WORDS` | `320` | Chunk size, in words |
| `SME_CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `SME_TOKEN` | none | Bearer token for the HTTP transport, the UI, and the API |

Re-run `ingest` after changing chunking or the embedding model.

## Layout

```
subject_matter_expert/
  identity.py    subject/title/description, persisted in and read back from the index
  sources/
    base.py      shared Unit/Line/Chunk model, outline flattening, windowing
    pdf.py       PDF outline extraction
    docx.py      Word heading-style extraction
    text.py      Markdown / RST / AsciiDoc / plain text heading recovery
  store.py       SQLite schema, FTS5 queries, citations
  embeddings.py  optional sentence-transformers wrapper
  retrieval.py   hybrid search with reciprocal rank fusion
  server.py      MCP tools, resources, HTTP transport and auth
  ingest.py      index builder
  web/
    app.py       UI routes, JSON API, and the MCP mounts on one ASGI app
    registry.py  discovers subjects and mounts each one's MCP endpoint live
    jobs.py      ingest running in a worker thread, polled by the UI
    static/      the UI itself: one HTML page, CSS, and vanilla JS
  __main__.py    CLI: ingest / search / status / serve / web
scripts/smoke_test.py
```

## A note on sources

Index material you have the right to use. If your corpus is a copyrighted book, the index
contains its text, so keep the server private and don't ship `data/index.sqlite3` — an
unauthenticated public endpoint is effectively republishing it. The `.gitignore` excludes the
index and PDFs by default.
