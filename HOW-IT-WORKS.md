# How it works

The design behind subject-matter-expert: what runs where, why SQLite is doing three different jobs, how
one codebase becomes an expert in any subject, and where the AI actually lives.

## The short version

This is a **search engine over your documents**, not a thinking component. There is no LLM call
anywhere in the codebase — no API key, no prompt, no text generation. It finds the most relevant
passages in an indexed corpus and hands them back with citations. All reasoning happens in
whatever agent calls it.

Ask it the same question twice and you get byte-identical results.

## The division of labor

```
Your agent (Claude, Cursor, ...)      <- the only AI here
   |  "the user asked about closure delegates"
   |  decides to call a tool           <- LLM decision
   v
MCP protocol (JSON-RPC over stdio or HTTP)
   |
   v
subject-matter-expert server          <- zero AI, fully deterministic
   |  BM25 + vector math over SQLite
   v
returns N passages + citations
   |
   v
Your agent writes the answer          <- LLM generation
```

MCP is the wire protocol that makes this reusable across clients. At connection time the
server advertises its tools with typed schemas and a set of usage instructions. The client's
model reads those descriptions and decides when to call them. The intelligence of *choosing to
search* lives on the far side of the connection; this side only answers "what do the documents
say about X".

That separation is the point. Your material stays the source of truth, every claim is traceable
to a page or line, and any MCP-capable agent can reuse the same index.

## What makes it an expert in a particular subject

Nothing in the code. The subject lives in the index.

At ingest time an `Identity` — subject slug, corpus title, description, and locator kind — is
written into the `meta` table. At startup the server reads it back and derives everything from
it:

| Derived from identity | With `--subject groovy` |
|-----------------------|-------------------------|
| Server name | `groovy-expert` |
| Tool names | `search_groovy`, `explain_groovy_concept`, ... |
| Resource scheme | `groovy://toc`, `groovy://chapter/{n}` |
| Instructions | "Groovy language notes, grounded in ..." |
| Citation prefix | `groovy.pdf, ...` |

This is why `server.py` builds the server inside `create_server()` rather than at import time —
it cannot know what it is until it has opened the database.

Tool names are subject-derived rather than generic (`search_groovy`, not `search_book`) because
an agent may have several of these connected at once. Generic names would leave the model
guessing which server holds which knowledge.

## Two phases

### Ingest — once, offline

```
your documents (.pdf, .md, .txt, .rst, .adoc)
   |
   |  PDFs:  PyMuPDF text per page; the PDF outline supplies section boundaries
   |  Text:  headings recovered from markup (##, underlines, == , numbered)
   |
   v  both reduce to the same shape: Units of titled content, holding Lines
   |
   |  each unit is windowed into ~320-word chunks with 64-word overlap
   |  optional: each chunk -> 384-dim vector (BAAI/bge-small-en-v1.5)
   v
data/index.sqlite3
```

Three decisions matter more than the rest:

**Boundaries come from the document's own structure, not from guessing.** A PDF outline or a
heading hierarchy tells us exactly where a section starts and ends, so every chunk knows its
provenance. That metadata is what later becomes a citation. PDF chunks are additionally trimmed
at the headings that start and end each section, so a section's text does not bleed into its
neighbour on shared pages.

**Front and back matter are excluded.** A back-of-book index is a dense bag of every term in
the book. Left in, it outranked real content on nearly every keyword query — it looks like a
perfect match to BM25 while containing no explanation at all.

**Every format collapses to one representation.** `sources/base.py` defines `Unit` (a titled
region) and `Line` (text plus a locator). PDF and text extractors both produce those, and
nothing downstream — chunking, indexing, retrieval, citation — knows which format it came from.
Adding a new format means writing one extractor, not touching the pipeline.

### Serve — per query, tens of milliseconds

```
query: "how does the closure delegate work"
   |
   +-- BM25 over the FTS5 index       -> ranked chunk ids
   +-- cosine similarity over vectors -> ranked chunk ids
   |
   |  reciprocal rank fusion merges the two rankings
   |  small boosts/penalties for code-heavy chunks
   v
top passages, each with a citation
```

## Pages, lines, and other locators

A PDF cites pages; a Markdown file has no pages, so it cites lines. Rather than special-casing
this everywhere, each chunk stores a `locator` naming its unit of measure, an internal position
(`loc_start`/`loc_end`) used for ordering, and the human-facing numbers
(`printed_start`/`printed_end`). One method turns that into text:

- `pp. 172-173` for a PDF
- `lines 152-167` for a text file
- `pdf p. 41` when a PDF has no printed folio on the page

Citations also include the document name once a corpus has more than one file, so a folder of
runbooks produces `Platform Handbook, backup.md, Restoring a snapshot, lines 40-58`.

## What SQLite is for

It plays three roles that would otherwise need three separate systems.

### 1. A metadata store

Each chunk keeps the provenance that makes citations possible (`subject_matter_expert/store.py`):

```sql
CREATE TABLE chunks (
    id             INTEGER PRIMARY KEY,
    text           TEXT NOT NULL,
    title          TEXT NOT NULL,
    number         TEXT,
    part           TEXT,
    chapter        TEXT,
    chapter_number INTEGER,
    document       TEXT,
    loc_start      INTEGER NOT NULL,
    loc_end        INTEGER NOT NULL,
    printed_start  INTEGER,
    printed_end    INTEGER,
    locator        TEXT NOT NULL DEFAULT 'page',
    code_ratio     REAL NOT NULL,
    word_count     INTEGER NOT NULL,
    embedding      BLOB
);
```

This is what turns a raw text match into:

```
groovy.pdf, ch. 7, 7.1.3 Safe dereferencing with the ?. operator, pp. 172-173
```

The same columns power `list_*_chapters`, `lookup_*_section`, and restricting a search to one
chapter or one document. `code_ratio` records how code-dense a chunk is, which drives the
`prefer_code` bias and the `is_code_heavy` flag returned to the client.

The `meta` table holds the identity, the source file names, the embedding model, and the
ingest timestamp — everything needed to make the index self-describing.

### 2. A keyword search engine

The part people don't expect from SQLite: FTS5 is a full-text index with a real BM25 ranking
function built in.

```sql
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    title,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);
```

`content='chunks'` makes it an external-content index — it indexes the existing table without
storing a second copy of the text. The `porter` stemmer makes "building" match "build". Titles
are weighted about 3x the body at query time.

This is what nails exact names — `MarkupBuilder`, `?.`, `@Immutable` — where semantic
similarity is mushy.

One tuning detail: natural-language questions are stripped of stopwords before hitting FTS5.
"How does the closure delegate work" becomes `closure AND delegate`, then falls back to `OR`
if the strict query returns too little. Without that, question words dragged in thousands of
irrelevant chunks through the OR pass.

### 3. A vector store

The 384 floats per chunk are stored as a plain `BLOB`. At first use they are read into one
NumPy matrix, and a similarity search is a single matrix multiply (`subject_matter_expert/retrieval.py`):

```python
scores = matrix @ vector
top = np.argsort(-scores)[:limit]
return [(ids[i], float(scores[i])) for i in top]
```

At ~1,100 chunks that is a 1.7 MB array and takes under a millisecond.

**Why not a real vector database?** Chroma, Qdrant, and LanceDB earn their keep at hundreds of
thousands of vectors, where you need an approximate index instead of scanning everything. At
this scale they would be a service to install, run, and back up in exchange for nothing
measurable. One file that ships with Python does the job, and it is transactional, portable,
and trivial to rebuild.

## Why hybrid retrieval

The two methods fail in opposite directions:

| Query | BM25 alone | Vectors alone |
|-------|-----------|---------------|
| `MarkupBuilder` | exact hit | may drift to "builders in general" |
| "stop null checks blowing up" | no shared words, misses | finds the `?.` operator |

So both run, and their rankings are merged with reciprocal rank fusion:

```python
fused[chunk_id] += weight / (RRF_K + rank + 1)
```

Fusion is by *position*, not by score, because BM25 scores and cosine similarities are not on
comparable scales — averaging them directly would be meaningless. A chunk ranked highly by
both methods rises to the top.

If `sentence-transformers` is not installed, the semantic ranking comes back empty and fusion
degrades to pure BM25. The server still works; it just gets more literal.

## The one machine-learning piece

`sentence-transformers` loads **BAAI/bge-small-en-v1.5**, a ~33M-parameter encoder. It is a
neural network, but not an agent and not a generative language model: text goes in, 384 numbers
come out, and similar meanings land near each other in that space.

That is what lets "how do I stop null checks blowing up" find the section on the `?.` operator
despite sharing no vocabulary with it.

Properties worth knowing:

- It runs locally on CPU and needs no network after the initial ~130 MB download.
- It never generates text, so it cannot hallucinate — the worst it can do is rank badly.
- Chunks are sized at 320 words specifically to fit inside its 512-token window, so nothing
  gets silently truncated during indexing.
- It is optional. Drop it and you keep keyword search.

## Grounding the calling agent

Retrieval quality is only half the job; the other half is making the client *use* it honestly.
Three things push in that direction:

1. **Server instructions**, generated from the identity and sent at connection time, tell the
   agent to call these tools instead of relying on memory and to cite what it uses.
2. **Every passage carries a `citation` field**, so citing is the path of least resistance.
3. **Empty results say so explicitly.** Rather than returning nothing, the tools return a note
   telling the agent the corpus did not cover it and that it should say so — this is what stops
   an agent from inventing a plausible-looking page reference.

## Many experts in one process

The Docker image runs `web`, which serves a management UI and every subject's MCP endpoint from
a single ASGI app. The design question was how one process hosts several MCP servers when the
protocol's Python SDK builds one Starlette app per server.

The answer is that a streamable-HTTP MCP app is thinner than it looks: its entire lifespan is
`session_manager.run()`. So for each subject the registry builds the server's app with its route
path already namespaced (`/mcp/<subject>`), lifts that route into the parent router, and enters
the sub-app's lifespan into an `AsyncExitStack` held open by the parent app. Starlette resolves
routes per request rather than caching a table, so a subject ingested at 10:05 is reachable at
10:06 without a restart. This matters because tool names are derived from the subject, and the
alternative — restarting to pick up a new corpus — would drop every connected agent.

Two consequences fell out of hosting multiple indexes in one process:

- **The vector cache had to become per-database.** It was a module-level global, which was
  correct for one index per process and silently wrong for several: the first subject's vectors
  would have answered every other subject's queries. It is now keyed by database file.
- **The subject name is the directory name**, and ingest is forced to agree with it. Re-indexing
  a subject therefore keeps its endpoint and tool names stable, so `Expert.reload()` only has to
  refresh the identity, document list, and vectors in place.

Ingest itself runs in a worker thread. It is CPU-bound and takes tens of seconds for a book, and
holding the event loop would stall both the UI and any agent mid-conversation.

The UI is deliberately dependency-free: one HTML page, one CSS file, and vanilla JS talking to a
small JSON API. It adds no build step, no npm tree, and nothing that has to be kept in sync with
the Python side beyond the endpoint shapes. Its search box calls the same `retrieval.search` the
agent tools call, so what you see while browsing is what an agent receives.

## Why not other approaches

**Stuff the corpus in a system prompt.** A single technical book is ~300,000 words. Not viable,
and it would be resent on every request.

**Fine-tune a model on it.** Costs real money, must be redone whenever the documents change,
and the result still cannot tell you which page a claim came from. Retrieval gives you citations
for free.

**Just grep the extracted text.** No ranking, no synonyms, no structure. You get every mention
of "closure" in file order rather than the passage that actually explains delegates.

## Component map

| File | Responsibility |
|------|----------------|
| `identity.py` | Subject/title/description, persisted in and read back from the index |
| `sources/base.py` | Shared Unit/Line/Chunk model, outline flattening, windowing |
| `sources/pdf.py` | PDF outline extraction and page slicing |
| `sources/text.py` | Markdown / RST / AsciiDoc / plain text heading recovery |
| `store.py` | SQLite schema, FTS5 queries, citation formatting |
| `embeddings.py` | Optional sentence-transformers wrapper |
| `retrieval.py` | Hybrid search and rank fusion |
| `server.py` | MCP tools, resources, HTTP transport and auth |
| `ingest.py` | Index builder |
| `web/registry.py` | Discovers subjects, mounts each one's MCP endpoint at runtime |
| `web/app.py` | UI routes, JSON API, and the MCP mounts on one ASGI app |
| `web/jobs.py` | Ingest on a worker thread, reported back to the browser |
| `__main__.py` | CLI: ingest / search / status / serve / web |

The dependency direction is one-way: `server` uses `retrieval`, which uses `store` and
`embeddings`. Nothing below the server layer knows MCP exists, which is why the same code is
usable from the CLI (`python -m subject_matter_expert search "..."`) without a client attached.
