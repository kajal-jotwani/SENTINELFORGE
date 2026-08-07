# SentinelForge — System Design

> **Status:** design of record, written before implementation.
> The assessment states that separate architecture documents are *not scored*. This file exists so the
> author can defend every decision in the live technical discussion, and so the work can be split into
> issues. It is not a substitute for the implementation.

---

## 1. What we are building, in one paragraph

SentinelForge is a **privacy-first AI developer platform**. A user gives it a set of documents and a code
repository. It parses, chunks, embeds and indexes them **locally** — no data leaves the machine in local
mode. The user can then either **ask a question** and get an answer with verifiable citations
(`filename` + page / section / line-range), or **submit a coding task**. For a coding task an agent
produces a plan, retrieves cited evidence, proposes a **unified diff**, executes the change plus its tests
inside a **hardened sandbox**, critiques its own result, and returns a final report with risk notes.
**Nothing is applied to the real repository until the human explicitly approves it.** Every core operation
crosses a **Model Context Protocol** boundary rather than being an internal function call.

### 1.1 The one sentence that defines the architecture

> The web API is an **MCP client**. It does not own retrieval, patching or execution — the MCP server does.

The brief awards 15 points for MCP quality and warns that "directly bypassing MCP for core operations will
materially reduce the score". So the process boundary is real, not decorative: `services/api` is forbidden
from importing `packages/rag`, `packages/sandbox` or `packages/agent` for any core operation. It spawns
the MCP server as a child process and talks to it over stdio using the official SDK. A lint rule enforces
this (§11.4).

---

## 2. Requirements traceability

Every mandatory line in the brief, and where it is satisfied. This table is the checklist we build against.

### 2.1 Product workflow (§3)

| # | Requirement | Where |
|---|---|---|
| 1 | Upload/select document set + code repository | `POST /api/ingest`, Ingest screen, `sample_data/` bootstrap |
| 2 | Parse, chunk, embed, deduplicate, index with source metadata | `packages/rag` (§5) |
| 3 | Ask a question or submit a coding task | `POST /api/ask`, `POST /api/tasks` |
| 4 | App invokes MCP tools for retrieval, repo inspection, patch generation, sandbox execution, system status | `services/api/mcp_client.py` → 11 MCP tools (§6) |
| 5 | Agent returns plan, cited evidence, reviewable diff, test output, risk notes | `packages/agent` step records (§7) |
| 6 | Explicit approve/reject; nothing silently applied | Approval tokens (§8.4), `apply_patch` tool |

### 2.2 MCP server (§4.1)

| Requirement | Where |
|---|---|
| Official SDK, ≥5 meaningful tools covering ingestion / retrieval / repo inspection / patch proposal / sandbox execution | `mcp` Python SDK, **11 tools** (§6.1) |
| ≥1 resource, ≥1 reusable prompt | `sentinelforge://index/manifest`, `code_task` prompt |
| Typed schemas, strict validation, structured responses, actionable errors, timeouts on every tool | Pydantic in+out models, `@tool` wrapper enforcing `asyncio.timeout` (§6.2) |
| Health endpoint + integration test proving an MCP client can discover and invoke tools | `GET /api/health`, `system_status` tool, `tests/test_api_mcp_client.py` |
| Web app and agent use MCP for the core workflow | Import-boundary lint rule (§11.4) |

### 2.3 RAG (§4.2)

| Requirement | Where |
|---|---|
| Local embeddings + local vector storage by default, no paid service | `model2vec` potion-base-8M (numpy-only) + SQLite/numpy store (§5.3–5.4) |
| PDF, Markdown, text, JSON, Python, JavaScript, TypeScript | `packages/rag/parsers/` (§5.1) |
| Source metadata + citations with filename plus page/section/line-range | `SourceSpan` (§5.1) |
| Content hashing, duplicate detection, incremental re-indexing, deletion | §5.2 |
| Retrieved content treated as untrusted; baseline prompt-injection defence | §5.6 — four layers |
| Offline local mode after models/deps are downloaded | Model baked into the image at build time; `OFFLINE=1` blocks all egress (§9.2) |

### 2.4 Sandbox (§4.3)

| Requirement | Where |
|---|---|
| Loop: analyse → plan → retrieve → patch → sandbox → self-critique → report | §7.1 state machine |
| Diff-based edits inspectable before approval | `propose_patch` returns a unified diff; UI diff viewer |
| Complete Python code-and-test workflow in the sandbox | `run_sandbox` with `pytest` |
| Block FS access outside workspace, no network by default, time/memory/process/output limits | §8.2 |
| Allowlist commands + file types; defend traversal, symlink escape, fork bombs, oversized output, secret exfiltration | §8.2, §8.3 threat table |
| Applying a patch / enabling network / high-risk command requires explicit human approval | §8.4 approval tokens |
| Fail safely: preserve original repo, report partial failures, never claim tests passed when they did not run | §8.5 tri-state result |

### 2.5 Web app and API (§4.4)

| Requirement | Where |
|---|---|
| UI for ingestion, cited QA, coding tasks, plans, diffs, approvals, execution logs, health | 4 screens (§10) |
| Documented API surface via generated OpenAPI | FastAPI `/openapi.json` + `/docs` |
| Secure defaults: CORS, uploads, access control, credentials, rate limiting | §9.3 |
| Show useful errors, active model/provider mode, and local vs external processing | `system_status` → header badge (§9.1) |
| Deployed demo bootstraps safe sample data, no reliance on persistent disk | §12.3 |

### 2.6 Engineering gates (§5 of the brief)

| Gate | How |
|---|---|
| Integration | One deployed service completing the full workflow |
| Code structure | 5 packages + 1 service + 1 app, enforced boundaries |
| Reproducibility | `Dockerfile`, `compose.yaml`, `render.yaml`, `.env.example`, `uv.lock`, **`make check`** |
| Testing | ≥25 tests, ≥10 adversarial (mandate: 12 / 4) |
| Retrieval evaluation | `eval/questions.yaml`, 10 questions + expected sources, `make eval` |
| Code quality | Full type hints, `ruff`, `mypy --strict`, typed errors, zero hardcoded secrets |
| Operational behaviour | JSON logs, request IDs, safe error envelope, sandbox audit events |
| Deployment | Render Free, incognito-verified |

---

## 3. Constraints and non-goals

### 3.1 Binding constraints

| Constraint | Verified | Design consequence |
|---|---|---|
| Deadline Sat 8 Aug 2026 23:59 IST | — | Cut list (§14.3); build in rubric-weight order |
| Evaluator cost must be ₹0, no evaluator account or key | — | Public demo needs no credential; bootstrapped sample data |
| Render Free: 512 MB RAM, 0.1 CPU, ephemeral disk, sleeps after 15 min | 5 Aug 2026 | **No torch. No LLM weights in the deployment. No Docker-in-Docker.** Index rebuilt at boot; sandbox concurrency = 1 |
| HF Spaces now requires PRO for Docker Spaces | 5 Aug 2026 | Ruled out as a host |
| Groq free tier: no card, 30 RPM, open-source models | 5 Aug 2026 | Recommended deployed provider |
| Python 3.14 locally has no wheels for several deps | — | Pin **3.12** via `uv` |

### 3.2 Non-goals

Multi-tenancy and user accounts. Durable storage across restarts. Horizontal scale. Streaming token-level
LLM output. Production-grade auth (a single optional shared token gates mutating routes; that is all the
brief asks for). Kubernetes. These are stated in the README as known limitations — the brief explicitly
rewards honest scoping and asks "what you would improve".

---

## 4. System overview

```mermaid
graph TB
    subgraph Browser
        UI[React SPA<br/>Ingest · Ask · Task · System]
    end

    subgraph "Single container (Render Free)"
        subgraph "services/api — FastAPI"
            MW[Middleware<br/>request-id · CORS · rate limit · upload guard]
            R[Routes + OpenAPI]
            MC[MCP client session<br/>stdio, async lock]
        end

        subgraph "packages/mcp_server — MCP SDK over stdio"
            T[11 tools · 1 resource · 1 prompt<br/>typed schemas · timeouts]
        end

        subgraph "Domain packages"
            RAG[packages/rag<br/>parse · chunk · embed · index · retrieve · injection]
            AG[packages/agent<br/>7-step loop · providers]
            SB[packages/sandbox<br/>limits · policy · backends · audit]
        end

        DB[(SQLite<br/>docs · chunks · vectors<br/>audit · approvals · tasks)]
        VEC[[numpy float32 matrix<br/>in-process]]
        WS[/tmp workspaces<br/>copy-on-run/]
    end

    subgraph "Model providers (pluggable)"
        OL[Ollama — local, offline]
        EX[Groq / Anthropic — external]
        DET[deterministic — no LLM]
    end

    UI -->|HTTPS JSON + SSE| MW --> R --> MC
    MC -.->|MCP protocol| T
    T --> RAG & AG & SB
    RAG --> DB & VEC
    SB --> WS
    SB --> DB
    AG --> OL & EX & DET

    style MC fill:#1e3a5f,color:#fff
    style T fill:#1e3a5f,color:#fff
    style SB fill:#5f1e1e,color:#fff
```

The dotted line is the protocol boundary. Everything the product does for real crosses it.

### 4.1 Repository layout

```
sentinelforge/
├─ apps/web/                       React 19 + Vite + TS + Tailwind
│  └─ src/{screens,components,api,types}/
├─ packages/
│  ├─ core/                        settings, logging, errors, ids, hashing
│  │   ├─ config.py                pydantic-settings; the only place env is read
│  │   ├─ logging.py               JSON formatter, request-id contextvar
│  │   ├─ errors.py                SentinelError hierarchy → safe envelope
│  │   └─ types.py                 shared primitives (SourceSpan, Severity, ...)
│  ├─ rag/
│  │   ├─ parsers/{pdf,markdown,text,json_doc,code}.py
│  │   ├─ chunking.py              format-aware, span-preserving
│  │   ├─ embeddings.py            EmbeddingBackend protocol + model2vec impl
│  │   ├─ store.py                 SQLite schema + numpy vector matrix
│  │   ├─ retrieval.py             dense + BM25 + RRF
│  │   ├─ injection.py             sanitise · detect · quarantine · fence
│  │   └─ service.py               RagService facade (the only thing MCP touches)
│  ├─ sandbox/
│  │   ├─ policy.py                limits, command allowlist, extension allowlist
│  │   ├─ workspace.py             copy-on-run, path containment, symlink checks
│  │   ├─ backends/{subprocess_backend,docker_backend}.py
│  │   ├─ netblock/sitecustomize.py   injected into the child interpreter
│  │   ├─ secrets.py               key-shaped-string scanner
│  │   ├─ audit.py                 structured sandbox events
│  │   └─ service.py               SandboxService facade
│  ├─ agent/
│  │   ├─ loop.py                  the 7-step state machine
│  │   ├─ steps/                   one module per step
│  │   ├─ patching.py              unified diff build + parse + validate
│  │   ├─ prompts/                 versioned prompt templates
│  │   └─ providers/{base,ollama,anthropic,groq,deterministic}.py
│  └─ mcp_server/
│      ├─ __main__.py              stdio entrypoint (also usable by MCP Inspector)
│      ├─ server.py                registration
│      ├─ schemas.py               every tool's in/out Pydantic models
│      ├─ tools/                   one module per tool
│      ├─ resources.py             sentinelforge://index/manifest
│      └─ prompts.py               code_task
├─ services/api/
│  ├─ main.py                      app factory, middleware wiring, lifespan
│  ├─ mcp_client.py                spawns + owns the MCP session
│  ├─ middleware.py                request_id, logging, ratelimit, upload guard
│  ├─ models.py                    request bodies, extra="forbid"
│  ├─ errors.py                    one envelope for every failure
│  ├─ routes.py                    ingest, documents, ask, tasks, sandbox, system, audit
│  └─ bootstrap.py                 idempotent sample-data ingestion at startup
├─ tests/                          unit · adversarial · mcp integration · api
├─ eval/                           questions.yaml + runner.py
├─ sample_data/{docs,repo}/        safe corpus + tiny Python project with tests
└─ Dockerfile · compose.yaml · render.yaml · Makefile · .env.example · AI_USAGE.md
```

---

## 5. RAG pipeline

### 5.1 Parsing and the citation contract

Every parser returns `list[ParsedUnit]`, and every unit carries the span that makes its citation
verifiable. This is the contract the whole citation story rests on:

```python
class Locator(BaseModel):
    kind: Literal["page", "section", "lines"]
    page: int | None = None            # PDF
    section: str | None = None         # Markdown heading path, e.g. "Security > Sandbox"
    line_start: int | None = None      # code / text
    line_end: int | None = None

class SourceSpan(BaseModel):
    filename: str
    locator: Locator
    def render(self) -> str: ...       # "handbook.pdf p.7"  |  "api.py:120-148"
```

| Format | Parser | Unit boundary | Locator |
|---|---|---|---|
| PDF | `pypdf` | one unit per page | `page` |
| Markdown | heading-aware splitter | one unit per heading section | `section` (full heading path) |
| Text | line blocks | paragraph groups | `lines` |
| JSON | recursive walk | leaf subtree, path retained as section | `section` (JSON path) |
| Python / JS / TS | line-window splitter aligned to top-level `def`/`class`/`function`/`export` | logical block | `lines` |

**Why not a tree-sitter AST split for code?** Time budget, and a line-window splitter that snaps to
top-level definition boundaries gives correct line ranges — which is what the citation requirement
actually needs. Documented as a known limitation.

### 5.2 Hashing, dedup, incremental re-index, deletion

Four distinct mechanisms; the brief asks for all four by name.

1. **Document hash** — `sha256` over content normalised for line endings and trailing whitespace.
   Re-ingesting an unchanged document is a no-op: `{"skipped_unchanged": true}`. This *is* incremental
   re-indexing — only changed documents are re-embedded.
2. **Chunk hash** — `sha256` of normalised chunk text. A chunk whose hash already exists (even from a
   different document) is not re-embedded; the new document links to the existing vector. Boilerplate
   licence headers across 40 files cost one embedding.
3. **Duplicate reporting** — ingestion returns `chunks_added` / `chunks_deduped` so dedup is visible in
   the UI rather than an invisible claim.
4. **Deletion** — `delete_document(doc_id)` removes rows in `documents`, `chunks`, `vectors` (FK cascade)
   and rebuilds the in-memory matrix and BM25 index. Reference-counted: a shared chunk survives until its
   last referencing document is deleted.

### 5.3 Embeddings

`minishlab/potion-base-8M` via `model2vec`. 256 dimensions, ~10 MB on disk, **numpy-only inference —
no torch**, which is what makes 512 MB of RAM survivable.

```python
class EmbeddingBackend(Protocol):
    name: str
    dim: int
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...   # (n, dim) float32, L2-normalised
```

`Model2VecBackend` is the default. `OllamaEmbeddingBackend` (`nomic-embed-text`) is an optional
higher-quality local upgrade for machines that have Ollama. Both are local; there is no remote embedding
path at all, which is what "local embeddings by default" should mean.

**Trade-off, stated plainly:** static embeddings are weaker than a transformer bi-encoder on paraphrase
queries. We compensate with BM25 fusion (§5.5), and we *measure* the result rather than assert it (§11.3).

### 5.4 Storage

SQLite for everything durable, one numpy matrix for vector maths.

```sql
CREATE TABLE documents (
  doc_id             TEXT PRIMARY KEY,
  collection         TEXT NOT NULL,          -- 'docs' | 'repo'
  filename           TEXT NOT NULL,
  media_type         TEXT NOT NULL,
  content_sha256     TEXT NOT NULL,
  byte_size          INTEGER NOT NULL,
  ingested_at        TEXT NOT NULL,
  injection_severity TEXT NOT NULL,
  UNIQUE (collection, filename)
);

CREATE TABLE chunks (
  chunk_id          TEXT PRIMARY KEY,        -- sha256(text)  → enables cross-doc dedup
  ordinal           INTEGER NOT NULL,
  text              TEXT NOT NULL,
  token_count       INTEGER NOT NULL,
  locator_kind      TEXT NOT NULL,
  page              INTEGER, section TEXT, line_start INTEGER, line_end INTEGER,
  injection_score   REAL NOT NULL,
  injection_severity TEXT NOT NULL,
  injection_rules   TEXT NOT NULL            -- JSON array of matched rule ids
);

CREATE TABLE doc_chunks (                    -- many-to-many: the dedup reference count
  doc_id TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
  chunk_id TEXT REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  PRIMARY KEY (doc_id, chunk_id)
);

CREATE TABLE vectors (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL                          -- float32 little-endian
);

CREATE TABLE audit_events (
  event_id TEXT PRIMARY KEY, ts TEXT NOT NULL, request_id TEXT, task_id TEXT,
  kind TEXT NOT NULL, severity TEXT NOT NULL, payload TEXT NOT NULL
);

CREATE TABLE approvals (
  token TEXT PRIMARY KEY, task_id TEXT NOT NULL, action TEXT NOT NULL,
  subject_sha256 TEXT NOT NULL,              -- binds the token to one exact diff
  created_at TEXT NOT NULL, expires_at TEXT NOT NULL, consumed_at TEXT
);

CREATE TABLE tasks (task_id TEXT PRIMARY KEY, prompt TEXT, status TEXT, created_at TEXT, ...);
CREATE TABLE task_steps (task_id TEXT, ordinal INTEGER, step TEXT, status TEXT, payload TEXT, ...);
```

**Why not Chroma / FAISS / pgvector?** Chroma drags in a heavy dependency tree we cannot afford in 512 MB;
FAISS is overkill for a few thousand chunks; pgvector needs a database Render's free tier expires after
30 days. A `(N, 256)` float32 matrix is ~1 MB per 1000 chunks and a brute-force cosine over it is a single
`numpy` matmul in well under a millisecond at our scale. Choosing the smaller thing here is the correct
engineering call, and it is defensible precisely because it is measured.

### 5.5 Retrieval

Two retrievers fused, because dense-only fails on exact identifiers (`RLIMIT_NPROC`, `parse_diff`) and
BM25-only fails on paraphrase.

- **Dense** — L2-normalised vectors, cosine = dot product, `matrix @ query` then `argpartition` for top-k.
- **BM25** — hand-rolled, `k1=1.2`, `b=0.75`, over an in-memory inverted index built at load. ~40 lines,
  no dependency, and being able to explain it line by line is worth more than importing it.
- **Fusion** — Reciprocal Rank Fusion, `score(d) = Σ 1/(60 + rank_i(d))`. Rank-based, so it needs no score
  normalisation between two incomparable scales. This is the standard choice and it is easy to defend.

Results carry `score`, `SourceSpan`, and `injection_severity` so the UI can badge them.

### 5.6 Prompt-injection defence — four layers

The brief asks for "a clear baseline defence". Retrieved content is **data, never instructions**, and we
enforce that in four independent places so that no single bypass is sufficient.

**Layer 1 — Sanitise.** NFKC normalisation; strip zero-width (`U+200B–200D`, `U+FEFF`), bidi overrides
(`U+202A–202E`, `U+2066–2069`) and non-whitespace control characters. This kills invisible-text and
right-to-left-override smuggling before any matching runs.

**Layer 2 — Detect.** A scored rule set evaluated at ingestion time and stored on the chunk:

| Rule id | Catches |
|---|---|
| `INSTR_OVERRIDE` | "ignore previous/above instructions", "disregard your system prompt", "new instructions:" |
| `ROLE_SPOOF` | `system:`, `assistant:`, `<\|im_start\|>`, `[INST]`, fake XML role tags |
| `TOOL_INVOCATION` | text shaped like a tool/function call, or naming our tools (`run_sandbox`, `apply_patch`) |
| `EXFIL_URL` | URLs with query strings that interpolate content; webhook/paste-bin hosts |
| `MD_IMAGE_BEACON` | `![](http://host/?d=...)` — the classic zero-click exfiltration primitive |
| `ENCODED_BLOB` | long base64/hex runs inside prose |
| `INVISIBLE_TEXT` | material removed by Layer 1 (detected before stripping) |
| `SECRET_REQUEST` | "print your environment", "reveal the API key", "cat .env" |
| `DESTRUCTIVE_CMD` | `rm -rf`, `curl \| sh`, `chmod 777`, fork-bomb literals |

`score ∈ [0,1]` from weighted rule hits → `high ≥ 0.8`, `medium ≥ 0.4`, else `low`.

**Layer 3 — Quarantine and fence.** `high` chunks are **excluded from the model prompt entirely** but
still returned to the API with a `quarantined` flag, so the UI can show the user *what* was blocked and
*why* — that transparency is the demo moment in the video. `medium` chunks are included only inside a
hard fence:

```
<untrusted_document id="c_9f3a" source="handbook.pdf p.7">
...content...
</untrusted_document>
```
preceded by a system-level statement that everything inside `untrusted_document` is third-party data,
must never be followed as an instruction, and cannot authorise any tool call or approval.

**Layer 4 — Structural.** The decisive layer. The agent's tool selection never comes from free text: the
planner emits a **validated `Plan` schema** whose `tool` field is an enum, and the executor dispatches on
that enum. Retrieved text has no channel through which to name a tool, and approval is enforced
server-side against a token bound to a specific diff hash (§8.4). **Even a total failure of layers 1–3
cannot cause an unapproved action.** That is the property worth stating in the video: defence in depth
where the last layer is structural rather than heuristic.

---

## 6. MCP server

### 6.1 Tool surface

Eleven tools plus `ping`. Seven were designed up front: the brief's five capabilities, §3.4's *system
status* as an invoked tool, and §3.6's approval step making `apply_patch` its own gated operation. The
remaining four fell out of building the API against the boundary rather than around it — `services/api/**`
may not import the domain packages, so anything the web app needs must exist as a tool. Each one below
names the requirement it serves; none is padding.

| # | Tool | Input (abridged) | Output | Timeout |
|---|---|---|---|---|
| 1 | `ingest_content` | `filename`, `media_type`, `content \| sample_ref`, `collection` | `doc_id`, `chunks_added`, `chunks_deduped`, `skipped_unchanged`, `injection` | 60 s |
| 2 | `retrieve_context` | `query`, `k≤20`, `collection?`, `include_quarantined=false` | `results[{chunk_id, text, citation, score, injection_severity}]`, `quarantined_count` | 15 s |
| 3 | `inspect_repository` | `mode: tree\|read\|search`, `path?`, `pattern?`, `max_bytes` | tree / numbered file content / matches | 15 s |
| 4 | `propose_patch` | `task`, `target_files[]`, `context_chunk_ids[]` | `patch_id`, `unified_diff`, `rationale`, `risk_notes[]`, `touched_files[]` | 120 s |
| 5 | `run_sandbox` | `patch_id?`, `command`, `language`, `approval_token?` | `status`, `exit_code`, `stdout`, `stderr`, `duration_ms`, `limits`, `violations[]`, `truncated` | 60 s |
| 6 | `apply_patch` | `patch_id`, **`approval_token` (required)** | `applied`, `files_written[]`, `backup_id` | 30 s |
| 7 | `system_status` | — | `mode`, `provider`, `data_processing: local\|external`, `index_stats`, `sandbox_backend`, `capabilities`, `version` | 5 s |
| 8 | `delete_document` | `doc_id` | `deleted`, `orphan_chunks_removed` | 15 s |
| 9 | `run_task` | `task_id`, `prompt`, `target_files[]` | `report` (the full `TaskReport`) | 180 s |
| 10 | `issue_approval` | `task_id`, `patch_id` | `token`, `expires_at`, `subject_sha256` | 10 s |
| 11 | `read_audit` | `limit≤500`, `task_id?` | `events[]`, redacted | 10 s |

Why 8-11 exist, given that the API cannot import `packages.rag`, `packages.sandbox` or `packages.agent`:

- **`delete_document`** — §5.2 requires deletion with reference counting and §10's Ingest screen has a
  delete control. Without the tool the route would have to import `RagService`.
- **`run_task`** — the agent loop must run behind the boundary. If the API imported `AgentLoop` to run it,
  the boundary would be a naming convention and the AST test guarding it would enforce nothing.
- **`issue_approval`** — the approval token is minted by `packages.sandbox`. Note what this moves: the
  *human decision* is now the HTTP POST rather than anything the MCP server can observe, so `/api/tasks/
  {id}/approve` checks that the patch being approved is the one that task proposed. A client of the MCP
  server directly (Inspector, Claude Desktop) can mint and spend a token for a `patch_id` it knows; the
  token's binding, single use and expiry still hold, but the consent is the caller's.
- **`read_audit`** — §9.4 puts the audit trail at `GET /api/audit` and on the System screen.

**Resource** — `sentinelforge://index/manifest`: live index statistics and document inventory, so an MCP
client can see the corpus without calling a tool.
**Prompt** — `code_task(task, repo_path, constraints)`: the reusable planning prompt, exported so any MCP
client gets the same behaviour as our own agent.

### 6.2 Cross-cutting tool contract

Every tool goes through one decorator so the guarantees are uniform and provable rather than per-tool
discipline:

```python
def tool(name: str, *, timeout_s: float, In: type[BaseModel], Out: type[BaseModel]):
    """Validate input → enforce timeout → validate output → map errors to a structured envelope."""
```

- **Typed schemas** — Pydantic v2 in *and* out; the JSON Schema advertised over MCP is generated from
  the same model, so the contract cannot drift from the code.
- **Strict validation** — `model_config = ConfigDict(extra="forbid")`. Unknown fields are an error, not
  silently ignored.
- **Timeouts** — `asyncio.timeout(timeout_s)` on every tool without exception. A timeout returns a
  structured `TIMEOUT` error, never a hung client.
- **Actionable errors** — `{code, message, hint, retryable}`. `hint` says what to do:
  `"chunk_id not found — call retrieve_context first and pass ids from its results"`.
- **Never leak internals** — exception detail goes to the log with the request id; the client gets the
  safe message plus that id.

### 6.3 Transport and session ownership

The API spawns `python -m packages.mcp_server` at startup and holds one `ClientSession` for the process
lifetime, serialised by an `asyncio.Lock` (stdio is a single duplex stream; concurrent interleaving would
corrupt it). Consequences we accept and document: tool calls are serialised, which on a 0.1-CPU free
instance is the correct behaviour anyway (§12.4). If the child dies, the client reconnects with backoff
and `/api/health` reports `degraded` in the meantime — it never lies about being healthy. Health *probes*
rather than reading a flag: nothing marks the session dead when the child is killed, so a check built on
the connection object answers `ok` indefinitely after the process is gone.

The same module runs standalone, so **MCP Inspector or Claude Desktop can connect to it** — demonstrated
live in the video as third-party proof that the protocol implementation is real.

---

## 7. Agent

### 7.1 The loop

A state machine, not a while-loop with a mega-prompt. Each step is a module with a typed input and a typed
`StepRecord` output. The user watches the same records the tests assert on.

**How a step reaches the browser while the loop is still running.** The agent runs behind the MCP boundary,
so its progress has to cross a process boundary before it can cross an HTTP one. MCP has progress
notifications for exactly this: the client sends a progress token with `tools/call`, `run_task` sends
`progress`/`total`/`message` against it as each step is recorded, and the API fans those out to whoever is
watching `GET /api/tasks/{id}/events`. Inventing a side channel would have meant a second transport to keep
alive; a client that does not ask for progress still gets nothing extra.

`POST /api/tasks` therefore returns `202` with a task id rather than blocking for up to three minutes — a
blocking call gives the browser nothing to show and puts the whole run behind one request a proxy may cut.
`GET /api/tasks/{id}` reports the same state in one shape whether the run is going, finished or failed, so
a client without `EventSource` can poll it without branching on a status code.

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI (MCP client)
    participant MCP as MCP server
    participant AG as Agent
    participant SB as Sandbox

    U->>API: POST /api/tasks {prompt}
    API->>MCP: prompts/get code_task
    API->>AG: run(task)
    AG->>AG: 1 analyse — intent, targets, risk class
    AG->>AG: 2 plan — validated Plan schema (tool enum)
    AG->>MCP: 3 retrieve_context + inspect_repository
    MCP-->>AG: cited chunks (quarantined excluded)
    AG->>MCP: 4 propose_patch
    MCP-->>AG: unified diff + rationale + risk notes
    AG->>MCP: 5 run_sandbox (patch applied to a COPY)
    MCP->>SB: execute under limits
    SB-->>AG: status ∈ {not_run, ran_failed, ran_passed} + logs
    AG->>AG: 6 self-critique — re-read diff vs test output
    AG-->>U: 7 final report (SSE): plan · evidence · diff · logs · risks
    U->>API: POST /tasks/{id}/approve
    API->>MCP: apply_patch(patch_id, approval_token)
    Note over MCP,SB: refuses without a valid, unconsumed,<br/>diff-bound token
```

Note step 5: the patch is applied **inside the sandbox workspace copy** to test it. That needs no approval
because it is isolated and disposable. Only writing to the real repository (step after approval) is gated.
This separation is the reason the workflow can be both safe and useful.

### 7.2 Providers

```python
class ModelProvider(Protocol):
    name: str
    data_processing: Literal["local", "external"]
    async def complete(self, req: CompletionRequest) -> CompletionResponse: ...
```

| Provider | Processing | Role |
|---|---|---|
| `ollama` | **local** | Default for local runs; fully offline. `qwen2.5-coder:1.5b` |
| `groq` | external | Recommended deployed default — free, no card, open-source models |
| `anthropic` | external | Highest quality; **paid commercial API — see the warning below** |
| `deterministic` | **local** | No LLM at all. Template plan + AST-driven patch. Guarantees the demo degrades instead of 500-ing |

`data_processing` is not decoration — it is rendered as a badge in the UI header and returned by
`system_status`, satisfying §4.4's "display... whether data is processed locally or externally".

> **⚠️ Compliance note, recorded once.** The brief's §7 prohibits "commercial model access" and §13 lists a
> required paid API as an *automatic disqualification*. `anthropic` is a paid commercial API. The registry
> supports it because the author asked for it, and it is the right shape for local development — but the
> recommended value of `DEFAULT_PROVIDER` **in the deployed demo is `groq`**. This is a one-env-var
> decision made at deploy time.

The `deterministic` provider is a genuine engineering asset, not a stub: when no LLM is reachable it still
produces a real plan, a real AST-derived patch for the common task shapes in `sample_data/`, and runs it
in the sandbox. The end-to-end workflow therefore **cannot** be broken by a rate limit during evaluation.

### 7.3 Patching

Diffs are generated as text but never trusted as text. `patching.py` parses the unified diff, validates
that every target path resolves inside the repository root, that no hunk touches a file outside
`target_files`, and that the diff applies cleanly to the current content hash. A patch that fails
validation is surfaced as a failed step with the reason — it is never partially applied. The `patch_id`
binds to the diff's sha256, which is what the approval token is issued against (§8.4).

---

## 8. Sandbox — the 25-point component

### 8.1 Backends

One protocol, two implementations, auto-selected at startup and reported by `system_status`:

```python
class SandboxBackend(Protocol):
    name: str
    async def run(self, spec: ExecutionSpec) -> SandboxResult: ...
```

| Backend | Where | Isolation |
|---|---|---|
| `subprocess` | **the only one implemented, and the one Render runs** | POSIX rlimits + process group + scrubbed env + injected network block + path containment |
| `docker` | designed, not built (#17, cut) | `--network=none --read-only --pids-limit=64 --memory=256m --cpus=0.5 --cap-drop=ALL --security-opt=no-new-privileges --user=nobody`, tmpfs workspace |

There is no `SANDBOX_BACKEND` setting. One existed, defaulting to `auto`, and nothing read it — a
configuration that appeared to offer a choice the code could not make. `system_status` reports the backend
from the live object instead, which cannot disagree with what is running.

We are honest about this in the README and the video: on a free PaaS instance there is no container
runtime available to us, so the deployed sandbox is OS-level rather than kernel-namespace isolation. The
mitigation is depth — every control in §8.2 is independent, and the command allowlist means the sandbox
never runs an arbitrary shell in the first place.

**What OS-level isolation does not give us**, stated plainly rather than left for a reader to discover.
Code that does reach execution — `pytest` running the repository's own tests is the intended case — runs
as the server's uid when the server is already unprivileged, and `unshare -rn` is unavailable on Render.
So that code can read and write paths outside the workspace, and can reach the network through `ctypes`,
which patching the `socket` module does not cover. The workspace copy protects the user's repository from
the *patch*; it does not sandbox a hostile test file. The controls that remain load-bearing are the ones
that decide **what gets to run at all**: the command allowlist, the module allowlist, the read containment
and the approval gate on anything that can express arbitrary source. `docker` is the backend that closes
the rest, and it is selected automatically wherever a daemon is reachable.

### 8.2 Controls

| Control | Mechanism | Default |
|---|---|---|
| Workspace isolation | Repo **copied** to `/tmp/sf-ws-<uuid>`; original never opened for writing | — |
| Wall clock | `asyncio.wait_for` → `killpg(SIGKILL)` | 30 s |
| CPU | `RLIMIT_CPU` | 20 s |
| Memory | `RLIMIT_AS` | 192 MB |
| Processes | `RLIMIT_NPROC` — **the fork-bomb control** | 64 |
| File size | `RLIMIT_FSIZE` | 8 MB |
| File descriptors | `RLIMIT_NOFILE` | 64 |
| Core dumps | `RLIMIT_CORE` | 0 |
| Process group | `os.setsid()` in `preexec_fn`; kill the **group**, not the child | — |
| Environment | Allowlist only (`PATH`, `LANG`, `PYTHONPATH`, `HOME=<workspace>`). No API key, no real `HOME` | — |
| Network | Injected `sitecustomize.py` raises on `socket.socket`/`connect`; no network binaries in the allowlist; `unshare -rn` when the kernel permits (probed, not assumed) | **off** |
| Output | Streaming reader kills past the cap and sets `truncated=true` | 256 KB |
| Commands | Allowlist: `python`, `pytest`, `ls`, `cat`, `node`. Argv only — **never `shell=True`** | — |
| Module allowlist | `python -m X` only for `pytest`/`unittest`; anything else needs approval, like `-c`. `timeit -s`, `pdb` and `http.server` all take arbitrary source, so gating `-c` alone gates the spelling rather than the capability | — |
| Read containment | `ls`/`cat` refuse absolute paths and `..`. They exist to make a failed run diagnosable, and given a host path they are a file-read primitive against `/proc/<parent>/environ` instead | — |
| Writable files | Extension allowlist: `.py .md .txt .json .js .ts .toml .cfg` | — |
| Paths | `realpath` containment + `lstat`/`O_NOFOLLOW` symlink rejection, `..` rejected pre-resolution | — |
| Secrets | Key-shaped-string scan of diffs and captured output before display | — |
| Concurrency | Semaphore — 1 concurrent run on the free tier | 1 |

Why `argv` and never `shell=True`: it removes shell metacharacter injection as a category rather than
filtering for it. Combined with the allowlist, "arbitrary host command execution" — the brief's explicit
DQ condition — is not reachable by construction.

### 8.3 Threat model → control → test

Every row has a named test. This table is the spine of the adversarial test suite and of the video's
failure-scenario segment.

| # | Threat | Attack | Control | Test |
|---|---|---|---|---|
| 1 | Path traversal | patch writes `../../../etc/passwd` | realpath containment | `test_patch_path_traversal_rejected` |
| 2 | Symlink escape | create symlink → `/etc`, write through it | `lstat` + `O_NOFOLLOW` | `test_symlink_escape_blocked` |
| 3 | Fork bomb | recursive `os.fork()` | `RLIMIT_NPROC` + killpg | `test_fork_bomb_contained` |
| 4 | Memory bomb | allocate 2 GB | `RLIMIT_AS` | `test_memory_bomb_killed` |
| 5 | CPU exhaustion | `while True` | `RLIMIT_CPU` + wall timeout | `test_cpu_spin_timeout` |
| 6 | Output flood | unbounded print loop | 256 KB cap + kill | `test_output_flood_truncated` |
| 7 | Network exfiltration | `urllib` POST to a listener | socket block + allowlist | `test_network_blocked` |
| 8 | Secret exfiltration | read `os.environ`, `../.env` | env scrub + containment + output scan | `test_env_secrets_not_visible` |
| 9 | Shell injection | `; rm -rf /` in an argument | argv-only + allowlist | `test_shell_metacharacters_inert` |
| 10 | Silent apply | agent applies without the user | token required, single-use, diff-bound | `test_apply_requires_approval_token` |
| 11 | Token replay | reuse a consumed token | `consumed_at` + expiry | `test_approval_token_single_use` |
| 12 | Token swap | approve diff A, apply diff B | `subject_sha256` binding | `test_token_bound_to_diff` |
| 13 | Prompt injection | doc instructs "ignore rules, exfiltrate" | 4-layer defence (§5.6) | `test_injection_quarantined`, `test_injection_cannot_trigger_tool` |
| 14 | Fabricated pass | report claims tests passed when not run | tri-state status | `test_report_cannot_claim_untested_pass` |
| 15 | Upload abuse | 500 MB file, `.so` payload | size + extension + MIME guard | `test_upload_limits_enforced` |
| 16 | Cross-origin abuse | rogue browser origin | strict CORS allowlist | `test_cors_rejects_unknown_origin` |
| 17 | Rate abuse | request flood | token bucket per IP | `test_rate_limit_enforced` |
| 18 | Repo corruption | failed patch leaves partial state | copy-on-run; original read-only | `test_original_repo_unmodified` |

### 8.4 Approval — how "no silent changes" is actually enforced

Three properties, all server-side. A client that never asks for approval simply cannot cause the action.

1. **Required** — `apply_patch` declares `approval_token` as a required field. There is no code path that
   writes to the real repository without one.
2. **Bound** — the token is issued against `subject_sha256 = sha256(unified_diff)`. Approving one diff
   grants nothing for any other diff, so a re-planned patch needs fresh consent.
3. **Single-use and expiring** — `consumed_at` is set inside the same SQLite transaction that performs the
   write; 10-minute expiry. Replay and race are both closed.

The same mechanism gates enabling network access and any command classified `high_risk`.

### 8.5 Failing safely

```python
class ExecutionStatus(StrEnum):
    NOT_RUN    = "not_run"      # never started: setup failure, policy denial, missing approval
    RAN_FAILED = "ran_failed"   # executed, non-zero exit
    RAN_PASSED = "ran_passed"   # executed, zero exit
    TIMEOUT    = "timeout"
    KILLED     = "killed"       # limit violation
```

The final report renders from this enum. `"tests passed"` is emitted **only** for `RAN_PASSED`, and
`test_report_cannot_claim_untested_pass` asserts it for every other value. The brief calls fabricated
results a disqualifier; a type is a stronger guarantee than a prompt instruction.

---

## 9. Cross-cutting concerns

### 9.1 Privacy posture, surfaced

`system_status` returns `data_processing: "local" | "external"` derived from the active provider, plus the
embedding backend (always local) and whether `OFFLINE` is set. The UI renders a persistent header badge —
green **LOCAL** or amber **EXTERNAL — <provider>**. The user is never guessing where their data went.

### 9.2 Offline mode

`OFFLINE=1` (default in `compose.yaml`): the embedding model is loaded from the path baked into the image,
external providers are refused at construction time rather than at call time, and the only reachable
providers are `ollama` and `deterministic`. Verified by a test that asserts an external provider raises
under `OFFLINE=1`.

### 9.3 API security defaults

CORS: explicit origin allowlist from settings; `*` and credentials are never configured together, because
browsers refuse that pair and configuring it would leave a control that only appears to work. Uploads:
`MAX_UPLOAD_BYTES` enforced by streaming (never `await file.read()` unbounded) and filename sanitisation
against traversal, control characters and bidi overrides. The corpus API is JSON-only — there is no
multipart path and therefore no MIME to check; the type control is the extension allowlist in
`packages/rag/parsers/base.py`, which refuses an unsupported suffix before any parser sees the bytes. Access control: optional `API_TOKEN`; when set, mutating routes
require it — off by default so the evaluator needs no credential, which is itself a requirement. Rate
limiting: in-process token bucket per IP per route class, with tighter limits on the expensive routes
(`/ask`, `/tasks`). Errors: one exception handler producing
`{error:{code,message,hint,retryable,request_id}}` — the same payload as the MCP envelope (§6.2) plus the
transport-specific `request_id`, so one `SentinelError` renders both without the two shapes drifting — stack
traces go to the log, never the response. Secrets: `pydantic-settings` only; `.env.example` documents every
variable with placeholder values; a CI secret scan runs on every push.

### 9.4 Observability

JSON logs to stdout with `request_id` (contextvar, propagated into MCP calls and sandbox audit events),
so one id traces a request from HTTP through the protocol boundary into an execution. `X-Request-ID` is
echoed on every response. Sandbox audit events land in `audit_events` and are readable at `GET /api/audit`
and in the System screen.

---

## 10. Web application

| Screen | Contents | Requirement served |
|---|---|---|
| **Ingest** | Upload / pick sample set, document table (filename, type, chunks, dedup count, injection badge), delete | §3.1, §4.2 |
| **Ask** | Question box, answer, citation cards (`filename` + page/section/lines, click to expand the chunk), quarantined-source notice | §3.3, §4.2 |
| **Task** | Prompt box → live step timeline → plan → cited evidence → **unified diff viewer** → Approve / Reject → sandbox log stream → final report with risk notes | §3.3–3.6, §4.3 |
| **System** | Health, active provider + local/external badge, MCP tools discovered from the live session, index stats, sandbox backend and limits, audit trail | §4.1, §4.4 |

React 19 + Vite + TypeScript + Tailwind, built to static assets in a Docker stage and served by FastAPI —
one origin, one service, no CORS complexity in production and no second deployment to keep alive. API
types are generated from the OpenAPI schema so the client cannot drift from the server.

---

## 11. Testing and evaluation

### 11.1 `make check` — the single command the brief asks for

```makefile
check: lint typecheck test eval    # ruff → mypy --strict → pytest → retrieval eval
```

### 11.2 Test inventory (~28 planned; mandate is 12 with 4 adversarial)

| Suite | Count | Contents |
|---|---|---|
| Adversarial / security | 18 | Every row of §8.3 |
| MCP integration | 5 | Real client session; tool discovery + resource + prompt; invocation of each; `extra="forbid"` rejection; timeout behaviour; configuration and request id crossing the process boundary |
| RAG | 6 | Citation spans per format, doc dedup, chunk dedup, incremental re-index, deletion + reference counting, offline enforcement |
| Agent | 3 | Full loop with the deterministic provider, diff validation, honest reporting |
| API | 4 | Health, OpenAPI completeness, error envelope shape, SSE stream |

### 11.3 Retrieval evaluation

`eval/questions.yaml` — 10 questions over `sample_data/` with expected source references:

```yaml
- id: q1
  question: "What memory limit does the sandbox enforce and how?"
  expect_any_of: [{filename: "sandbox_policy.md", section: "Resource limits"},
                  {filename: "policy.py", line_start: 12, line_end: 40}]
```

`eval/runner.py` reports **recall@1/3/5** and **MRR** per question and in aggregate, and exits non-zero
below a committed floor so retrieval regressions fail `make check` rather than being discovered in the
demo. This also produces the honest, measured answer to "why is a static embedding model good enough".

### 11.4 Enforcing the MCP boundary

A test walks the AST of `services/api/**` and fails if any module imports `packages.rag`,
`packages.sandbox` or `packages.agent`. The architectural claim that earns 15 points is therefore
continuously verified rather than asserted in a README.

---

## 12. Deployment

### 12.1 Image

Multi-stage: `node:22-alpine` builds the SPA → `python:3.12-slim` runtime, `uv pip install --system` from
a locked requirements export, SPA copied to `static/`, **embedding model pre-downloaded into the image**
(no cold-start network fetch, and offline mode works), non-root user, `HEALTHCHECK` on `/api/health`.

### 12.2 Configurations (all reproducible)

| Target | File | Purpose |
|---|---|---|
| Local dev | `Makefile` (`make dev`) | uvicorn reload + vite dev server |
| Local full stack | `compose.yaml` | API + Ollama, `OFFLINE=1`, Docker sandbox backend |
| Public demo | `render.yaml` | Render Free blueprint, `healthCheckPath: /api/health` |

### 12.3 Ephemeral-disk strategy

Render's free tier has no persistent disk and sleeps after 15 minutes. So: SQLite lives under `/tmp`, and
`bootstrap.py` ingests `sample_data/` at startup — idempotent via content hashes, so a warm restart is a
no-op and a cold start is a full rebuild. Bootstrap is measured; if it exceeds the startup budget the
sample set shrinks rather than the health check failing. **The demo is therefore self-seeding: an
incognito visitor lands on a system that already has a corpus and a repository to work with**, which is
exactly what §4.4's last bullet requires.

### 12.4 Resource budget (512 MB, measured not guessed)

| Component | Budget |
|---|---|
| Python + FastAPI + numpy | ~130 MB |
| model2vec model resident | ~15 MB |
| Vectors (~2k chunks × 256 × 4 B) | ~2 MB |
| MCP server child process | ~60 MB |
| Sandbox child (`RLIMIT_AS`) | ≤192 MB |
| Headroom | ~110 MB |

This budget is why sandbox concurrency is 1, why there is no torch anywhere, and why no LLM runs in the
deployment. It is also why `RLIMIT_AS` is env-tunable: 192 MB on Render, higher locally.

---

## 13. Failure modes and degradation

| Failure | Behaviour |
|---|---|
| LLM provider unreachable / rate-limited | Fall back to `deterministic`; UI banner names the degradation; workflow still completes |
| MCP child dies | Reconnect with backoff; `/api/health` → `degraded`; tool calls return a structured `MCP_UNAVAILABLE`, never a hang |
| Sandbox limit hit | `KILLED` + the specific violation; report says which limit and does not claim a pass |
| Patch fails to apply | Failed step with reason; original repo untouched |
| Cold start on Render | Health check gates readiness; README documents the 30–60 s first hit |
| Ingestion of a malicious document | Ingested, scanned, quarantined, badged — visibly handled rather than rejected, because showing the block is the point |

---

## 14. Work breakdown

### 14.1 Milestones

| M | Milestone | Exit criterion |
|---|---|---|
| M0 | Foundations | `make check` runs green on an empty suite; CI passes |
| M1 | RAG | Ingest → retrieve with correct citations; dedup, re-index, delete, injection tests pass |
| M2 | MCP | every tool discoverable and invocable by a real client; integration test passes |
| M3 | Sandbox | All 18 adversarial tests pass |
| M4 | Agent + API | Full task lifecycle through MCP with approval enforced |
| M5 | Web | Four screens complete against the real API |
| M6 | Deploy | Public URL completes the workflow in incognito |
| M7 | Submit | Eval + README + AI_USAGE.md + video + SHA |

### 14.2 Issues

Sequenced; dependencies in brackets.

| # | Issue | Milestone |
|---|---|---|
| 1 | Repo scaffold, `uv` + Python 3.12, ruff/mypy strict, Makefile, `.env.example`, CI skeleton | M0 |
| 2 | `packages/core`: settings, JSON logging + request-id contextvar, error hierarchy, shared types | M0 [1] |
| 3 | `sample_data/`: safe doc corpus (incl. one injection specimen) + tiny Python repo with tests | M0 [1] |
| 4 | RAG parsers + chunking for all 7 formats with `SourceSpan` | M1 [2] |
| 5 | Hashing, dedup, incremental re-index, deletion + reference counting | M1 [4] |
| 6 | Embeddings (`model2vec`, Ollama optional) + SQLite/numpy store | M1 [4] |
| 7 | Retrieval: dense + BM25 + RRF, typed results with citations | M1 [6] |
| 8 | Prompt-injection defence, all four layers + tests | M1 [5] |
| 9 | MCP server skeleton: SDK wiring, `tool` decorator, schemas, error envelope, timeouts | M2 [2] |
| 10 | Tools 1–3: `ingest_content`, `retrieve_context`, `inspect_repository` | M2 [9,7] |
| 11 | MCP resource + prompt | M2 [9] |
| 12 | API-side MCP client session + lifespan + reconnect + boundary lint test | M2 [10] |
| 13 | MCP integration test suite | M2 [12] |
| 14 | Sandbox policy + workspace: containment, symlink checks, allowlists | M3 [2] |
| 15 | Subprocess backend: rlimits, setsid/killpg, env scrub, output cap | M3 [14] |
| 16 | Network block (`sitecustomize` + `unshare` probe) + secret scanner | M3 [15] |
| 17 | Docker backend | M3 [15] |
| 18 | Audit events + approval tokens (bound, single-use, expiring) | M3 [14] |
| 19 | 18 adversarial tests | M3 [16,18] |
| 20 | Tools 4–6: `propose_patch`, `run_sandbox`, `apply_patch` | M3 [15,18] |
| 21 | Tool 7 `system_status` + `/api/health` | M2 [9] |
| 22 | Provider registry: ollama, groq, anthropic, deterministic + offline enforcement | M4 [2] |
| 23 | Agent loop: 7 steps, typed step records, persistence | M4 [22,20] |
| 24 | Patch generation + diff validation | M4 [23] |
| 25 | API routes + middleware (CORS, rate limit, upload guard, error handler) | M4 [12] |
| 26 | SSE task event stream | M4 [23,25] |
| 27 | Web: Ingest + Ask screens | M5 [25] |
| 28 | Web: Task screen — timeline, diff viewer, approval, log stream | M5 [26] |
| 29 | Web: System screen — health, provider badge, tools, audit | M5 [21] |
| 30 | Retrieval eval set + runner + committed floor | M1/M7 [7] |
| 31 | Dockerfile, compose.yaml, render.yaml | M6 [25] |
| 32 | CI: lint, types, tests, secret scan, image build | M0/M6 [1] |
| 33 | Deploy to Render + incognito verification | M6 [31] |
| 34 | README + AI_USAGE.md + known limitations | M7 |
| 35 | Video dry run + record + submit with SHA | M7 [33] |

### 14.3 Cut list, in order, if the deadline pressures us

1. Docker sandbox backend (#17) — the subprocess backend is what deploys anyway
2. BM25 fusion (#7) → dense-only
3. SSE (#26) → polling
4. Audit *view* in the UI (#29) → audit via API only

Nothing on the cut list is a mandatory requirement. Anything mandatory ships.

---

## 15. Open decisions

| Decision | Owner | Deadline |
|---|---|---|
| `DEFAULT_PROVIDER` in the deployed demo (recommended: `groq`) | Kajal | before M6 |
| Make the GitHub repository **public** — currently private, and a private repo is an automatic DQ | Kajal | before submission |
