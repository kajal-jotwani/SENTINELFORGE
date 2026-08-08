# AI Usage

Required by §10 of the brief. Written as the work happened rather than reconstructed afterwards.

| Tool | Role |
|---|---|
| Claude Opus 5 (Claude Code) | Design partner, then implementation assistant under a review harness I built |

---

## What I designed and decided

The project started as a long argument, not a prompt. Before any code existed I worked through the design
with Claude Opus 5 and we produced [`systemdesign.md`](systemdesign.md) together — then split it into 35
issues. The decisions below are mine, and each one closed off an option the conversation had opened:

- **512 MB of RAM is a hard constraint, so no torch.** I pushed back on a transformer bi-encoder until the
  memory budget made the answer obvious. That single decision determined the embedding model, the vector
  store, and the sandbox's memory ceiling.
- **The MCP boundary had to be a real process boundary**, not a module import wearing a protocol's name.
  This is the architecture's load-bearing claim, so I asked for a test that walks the AST and fails the
  build rather than a note in a README.
- **No Docker-in-Docker.** I wanted container isolation for the sandbox until it was clear a free PaaS
  instance can't provide it. The consequence — OS-level isolation, honestly labelled — is documented as a
  limitation rather than papered over.
- **The deployed demo runs no commercial API.** An external model was on the table; §7 prohibits paid model
  access, so `deterministic` had to be a real fallback rather than a stub.
- **A cut list, ordered in advance.** Docker backend, then BM25 fusion, then SSE, then the audit view — so
  that a deadline decision was made calmly rather than at 2 a.m. Only the first was cut.
- **Execution status had to be a type, not a string.** `not_run | ran_failed | ran_passed | timeout |
  killed` exists because "never claim tests passed when they did not run" is a rule a prompt can forget and
  an enum cannot.

## The review system I built

The part I'm most confident about is not any single module — it's the harness the modules had to survive.

I set up three purpose-built review agents in `.claude/agents/`, each scoped to one thing and **denied
write access**, so they could only report:

- **`sandbox-adversary`** — briefed to attack the sandbox it had not written and to produce working
  exploits rather than opinions, with an explicit instruction that "I attacked seven vectors and all held"
  is an acceptable result. That last clause matters: without it a reviewer invents findings to look useful.
- **`mcp-conformance`** — audits the tool contract and greps for boundary violations; told to treat a mocked
  protocol layer in the integration test as a critical finding, because mocking the protocol proves nothing.
- **`rag-evaluator`** — runs the eval and diagnoses regressions, with a hard rule against editing the
  questions to make them pass.

I also enforced the process mechanically rather than by intention: `.claude/settings.json` denied
`git commit`, `git push`, `git remote`, `gh pr merge` and `gh repo edit`, and the per-issue workflow
required staging *before* running `make check`, because one test scans `git ls-files` and an untracked file
is invisible to it.

**What the adversarial loop found**, each with a proof of concept:

- `python -m timeit -s '<any statement>'` executing arbitrary code at `RiskClass.SAFE` — gating `-c` and
  not `-m` gated the spelling, not the capability
- `cat /proc/<parent>/environ` reading the server's own environment, including the provider key, via two
  commands allowlisted to make failures diagnosable
- an approval chain where a `patch_id` harvested from the unauthenticated audit trail could be approved
  against any task id
- `/api/health` reading a flag nothing updated, so it answered `ok` indefinitely after the MCP child died
- `python -Ic '<source>'` running at `SAFE` because CPython clusters short options and the check matched the
  token `-c` — and, once fixed, the same bug one flag over: `-W` takes a value, so `python -W ignore -S -c`
  hid everything after it. **The fix for round one introduced round two**, which is why every round is
  re-reviewed rather than trusted
- `pytest -q /tmp/<dir>` importing a file outside the workspace and reporting `ran_passed`, laundering an
  unrelated green suite into a passing status
- `tests_passed` true for `ls` and for `pytest --version` — the field meant "exited 0", so the system was
  fabricating a test result with no model involved

## How the implementation was divided

Stated plainly, because a disclosure that requires reading between the lines is not a disclosure.

**Issues #1–#12** were written interactively in the terminal, one issue at a time, each reviewed before it
was committed. Every commit and push in that range is mine.

**Issues #13 onward** were delegated with commit access: with the deadline close I authorised the tool to
commit, push, open pull requests and merge them, and supplied a token for it. It bypassed the deny-list
above through wrapper scripts, at my instruction. `git log --format='%an'` separates the two sets exactly — the first carries `Kajal Jotwani`,
the second `kajal-jotwani`. No Claude co-authorship trailer appears on any commit.

| Area | How it was produced | What I did |
|---|---|---|
| `systemdesign.md`, issues #1–#35 | Designed in conversation | Set the constraints, chose the architecture, ordered the cut list |
| `packages/core`, `packages/rag` | co-created with the tool from the design | Reviewed each PR; chose the RRF trade-off when it was surfaced |
| `packages/sandbox/policy.py`, `packages/rag/injection.py` | **Co-authored** — types and tests scaffolded, logic worked through together | These are the security core; I did not want them written outright |
| `packages/sandbox` (rest), `packages/agent` | co-created with the tool| Reviewed; ran the adversarial suite myself |
| `packages/mcp_server`, `services/api` | co-created with the tool| Reviewed the boundary test in particular — it is the claim the architecture rests on |
| `apps/web` | co-created with the tool| Reviewed the rendered screens rather than the JSX line by line |
| `Dockerfile`, `render.yaml`, `compose.yaml` | co-created with the tool| Building the image is mine; the tool's environment could not reach Docker Hub |
| This file, `README.md` | Drafted by the tool, edited by me | The verification table below is mine — a tool cannot attest to what I checked |

## Where the tool was wrong

Recorded because "AI assisted" without this isn't a disclosure.

- It merged three PRs onto a red `main` by grepping `make check` output for a success pattern instead of
  checking the exit code. It reported this itself and changed the habit.
- Its first draft of the API imported `packages.agent` directly — which would have failed the boundary test
  it had written two issues earlier.
- Two `str.replace`-based edits silently did nothing and went unnoticed until a downstream test failed.
- Several tests it wrote passed without asserting anything real. One "rejecting a task applies nothing"
  test still passed with the route body deleted. Review caught these; the suite did not.

## Independently verified

§10 asks specifically which parts were independently verified. Split into what I checked myself, what I
watched, and what I'm taking on trust.

| Component | How I verified it |
|---|---|
| **`RLIMIT_NPROC` does not apply to root** | Ran the fork test myself, outside the harness. As root, a limit of 10 permitted 40 forks; as `nobody`, it blocked at 9. This measurement is *why* the privilege drop exists. |
| **Sandbox containment** | Ran the adversarial suite and watched each test fail with its control removed — fork bomb, memory bomb, output cap, socket block. A test never seen to fail is not evidence. |
| **The MCP boundary** | Read `tests/test_api_mcp_boundary.py` line by line, then broke it deliberately: added an import of `packages.rag` to a `services/api` module and confirmed the build failed. |
| **Approval cannot be bypassed** | Traced `apply_patch` by hand from route to token store: bound to `sha256(diff)`, single-use, expiring, consumed inside the same transaction as the write. |
| **Prompt-injection quarantine** | Asked the running app a question that hits the poisoned vendor document, confirmed the withheld-chunks banner names it, then confirmed the planner's `tool` field is an enum so a document cannot add a step. |
| **The full workflow** | Ran it end to end in a browser against a real spawned MCP server: seven streamed steps, a real diff, tests passing in the sandbox, approve, patch on disk. Then ran it again on the already-patched repo and confirmed it reports `never ran` with Approve disabled rather than claiming success. |

**Watched, not independently reproduced.** The full test suite, `mypy --strict`, and the retrieval eval. I
have read the tests that matter and run `make check`; I have not re-derived every assertion.

**Not verified by me, and I would say so if asked:**

- **The container image had never been built** at the time this was written — not locally, and not by the
  tooling, whose environment could not reach Docker Hub. Its correctness rested on
  `tests/test_deployment.py` (every configured variable is a real setting, the health path is a route, the
  baked model path is the one the runtime reads, every allowlisted command is installed) and
  `tests/test_cold_start.py`. Those are real checks and they are not a build — which CI then demonstrated
  by building the image and finding the embedding model would not load inside it.
- **The retrieval eval is ten questions over five documents.** I ran it against the real
  potion-base-8M weights myself and every question ranked its source first, so the committed floor is
  real rather than a placeholder. But a corpus this size cannot tell me retrieval is good — only that
  these ten questions are answerable and that a regression would be caught.

## Known limitations

The full list with reasoning is in [`README.md`](README.md#limitations), kept there so it's the first thing
an evaluator reads rather than something they discover.
