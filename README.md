# SentinelForge

A privacy-first AI developer platform: an **MCP server** that owns every core operation, a **local RAG
index** that answers with verifiable citations, and a **sandboxed agent** that proposes code changes,
runs them in a disposable copy, and applies nothing without human approval.

The design of record is [`systemdesign.md`](systemdesign.md). This file is how to run it and what it does
not do.

---

## Run it

```bash
make install     # Python 3.12 via uv
make check       # ruff + mypy --strict + 858 tests + retrieval eval
make dev         # http://localhost:8000
```

`make dev` needs embedding weights. Either let it fetch them once:

```bash
OFFLINE=0 make dev
```

or download them ahead of time and stay offline:

```bash
uv run python -c "from model2vec import StaticModel; \
  StaticModel.from_pretrained('minishlab/potion-base-8M').save_pretrained('.models/potion-base-8M')"
EMBEDDING_MODEL_PATH=.models/potion-base-8M make dev
```

The container image bakes the weights in, so a deployed instance fetches nothing at all.

**With Docker**, the whole thing including an Ollama sidecar:

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen2.5-coder:1.5b   # optional; see Providers
```

**Working on the web app** — `cd apps/web && npm install && npm run dev` serves it on :5173 and proxies
`/api` to :8000. In production FastAPI serves the built bundle itself, so there is one origin and no CORS.

---

## What it does

Open the app and there is already a corpus in it: five documents and a small Python project, indexed at
startup. Nothing to upload before anything works.

| Screen | What it is for |
|---|---|
| **Ingest** | The corpus. Add a document, see chunk counts, delete. Each row carries an injection badge. |
| **Ask** | Retrieval with citations. Every card names its file and exact span — page, section, or line range — and expands to the text that span points at. |
| **Task** | The workflow: a prompt, a live step timeline, the plan, cited evidence, a unified diff, approve or reject, and a report that says what was actually verified. |
| **System** | Health, the local/external badge, the MCP tools discovered from the live session, index stats, sandbox limits, and the audit trail. |

The API is documented at `/docs`, generated from the code. The web client's types are generated from that
same schema, and a test fails the build if the committed schema is not the one the code produces.

---

## The three claims worth checking

**The MCP boundary is a process boundary.** `services/api` spawns `python -m packages.mcp_server` and
talks to it over stdio. It imports no domain package — a test walks the AST of every module under
`services/api/**` and fails the build on an import of `packages.rag`, `packages.sandbox`,
`packages.agent` or `packages.mcp_server`. The System screen lists the twelve tools the client enumerated
from the live session, so what you see there is evidence rather than a claim.

The server also runs standalone, so MCP Inspector or Claude Desktop can connect to it:

```bash
uv run python -m packages.mcp_server
```

**Nothing is applied without a human.** `apply_patch` requires a token bound to `sha256` of the exact
diff, single-use and expiring. The Approve button is what mints it. Approving a patch against a task that
did not propose it is refused before any token exists — `patch_id` is readable from the unauthenticated
audit trail, and without that check it would be a signature on a document nobody chose.

**A test result is never invented.** Execution status is `not_run | ran_failed | ran_passed | timeout |
killed`, and "tests passed" renders from `ran_passed` and nothing else. It also requires that the command
was a test runner: `ls` exits 0, which is `ran_passed` and is not a passing suite, and neither is
`pytest --version`. Run the demo task twice — the second time there is nothing left to patch, and the
report says `never ran` in amber with Approve disabled rather than quietly claiming success.

---

## Providers

| `DEFAULT_PROVIDER` | Needs | Data processing |
|---|---|---|
| `deterministic` | nothing at all | **local** |
| `ollama` | a local Ollama and a pulled model | **local** |
| `groq` | `GROQ_API_KEY`, `OFFLINE=0` | **external** |
| `anthropic` | a paid key, `OFFLINE=0` | **external** |

The deployed demo runs `deterministic`, and that is not a stub: it produces a real plan, derives a real
patch from the AST, and runs it in the sandbox. A rate limit during evaluation cannot break the workflow.

`OFFLINE=1` is enforced twice — `Settings` refuses to construct with an external provider, and the
provider registry refuses again in case a `Settings` object was built unvalidated. `OLLAMA_BASE_URL` is
validated against a loopback allowlist, so "local" cannot be turned off by one environment variable.

The header badge shows **LOCAL** or **EXTERNAL** on every screen, from `system_status`. When it cannot
tell, it says `unknown` in amber rather than assuming local.

---

## Retrieval

Static embeddings (`model2vec` potion-base-8M, 256-dim, numpy only — no torch, because the deployment has
512 MB of RAM) fused with a hand-rolled BM25 by reciprocal rank fusion.

`make eval` scores ten questions against a committed floor and `make check` runs it, so a regression fails
the build rather than turning up mid-demo:

```
recall@1 0.600   recall@3 0.700   recall@5 0.800   MRR 0.675
```

**Read that number with its caveat.** It was measured against a stand-in embedder, not the real weights,
because the machine this was built on cannot reach HuggingFace. It is therefore close to a BM25-only
score and the real model should beat it — the committed floor sits just under it and **should be raised**
once you have run `make eval` with the real weights. Two questions are never retrieved today
(`incident-root-cause`, `service-limits`); both are ones a semantic model should get, and both are written
to share no vocabulary with the passage that answers them.

Retrieved content is data, never instructions. Four layers: sanitise (invisible characters, including tag
characters that a naive scanner reads straight past), detect and score, quarantine above a threshold, and
fence what survives. The planner's `tool` field is an enum, so a document has no channel through which to
add an action to the plan. A quarantined document stays visible in the UI and its exclusion is stated in
the answer — hiding it would make a thin answer look like a complete one.

---

## Known limitations

Nothing below should be a discovery.

**The deployed sandbox is OS-level, not kernel-namespace.** A free PaaS instance has no container runtime,
so isolation is rlimits, process groups, an environment allowlist, path containment and an injected socket
block. Code that does reach execution — `pytest` running the repository's own tests, which is the intended
case — runs as the server's uid and can read and write outside the workspace, and can reach the network
through `ctypes`, which patching the `socket` module does not cover. The workspace copy protects your
repository from the *patch*; it does not sandbox a hostile test file. What remains load-bearing is what
decides **what gets to run at all**: the command allowlist, an allowlist on `python -m` modules
(`timeit -s` executes arbitrary source, so gating `-c` alone gates the spelling rather than the
capability), read containment on `cat`/`ls`, and an approval gate on anything that can express arbitrary
code. The Docker backend (#17) is designed in §8.1 and not built.

**`RLIMIT_NPROC` does not apply to root.** Measured: as root a limit of 10 permitted 40 forks; as `nobody`
the same limit blocked at 9. The container runs unprivileged so the control binds, and `system_status`
reports whether it actually is — a limit that silently does not apply is worse than no limit.

**Static embeddings, not a transformer.** potion-base-8M has no attention and no context sensitivity. It
was chosen because 512 MB of RAM and no torch is a hard constraint, and BM25 fusion is what covers the
gap. The eval above is the measured version of that trade rather than an assertion about it.

**Code is chunked by line windows snapped to top-level definitions, not by AST.** Time budget. Line ranges
are correct, which is what the citation requirement actually needs; a tree-sitter split would give better
chunk boundaries.

**Nothing survives a restart.** The free tier has no persistent disk. SQLite lives in `/tmp`, the index is
rebuilt from `sample_data/` at every cold start, and task reports are in memory, bounded to the last 50.

**Rate limiting is in-process.** One instance, so a shared store would need a database the free tier
expires. Behind a proxy that does not forward a real client IP, every caller shares one bucket.

**Access control is one optional shared token.** `API_TOKEN` gates mutating routes when set, and is off by
default because an evaluator must not need a credential. There are no users and no roles.

**Not built:** multi-tenancy, durable storage, horizontal scale, token-level streaming, Kubernetes.

### What I would do next

The Docker sandbox backend, because it closes the whole of the first limitation rather than mitigating it.
Then AST chunking for code, and a re-ranker over the fused candidates — the eval set is already in place to
say whether either actually helped.

---

## Layout

```
packages/core          settings, JSON logging with request ids, the error envelope
packages/rag           parsers, chunking, embeddings, SQLite + numpy store, retrieval, injection defence
packages/sandbox       policy, workspace, subprocess backend, netblock, secrets, approvals, audit
packages/agent         the seven-step loop, patching, provider registry
packages/mcp_server    tool registry, 12 tools, 1 resource, 1 prompt, stdio entrypoint
services/api           FastAPI: an MCP client, and nothing else
apps/web               React 19 + Vite + TypeScript + Tailwind
eval                   10 questions, the runner, and the committed floor
tests                  858 tests, including one per row of the §8.3 threat table
```

`make check` is the single command: ruff, `mypy --strict`, the tests, and the retrieval eval. It is what
CI runs.

---

[`AI_USAGE.md`](AI_USAGE.md) records how this was built, and which parts were independently verified.
