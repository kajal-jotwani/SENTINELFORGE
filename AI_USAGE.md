# AI Usage Disclosure

Required by section 10 of the assessment brief. This file is maintained **as the work happens**, not
reconstructed afterwards.

## Tools used

| Tool | Version / model | Role |
|---|---|---|
| Claude Code | Opus 5 | Primary implementation assistant |

Claude Code was used throughout, in two distinct modes, and the distinction matters enough to state
plainly rather than average over.

**Interactive, locally (issues #1–#12, roughly the first half).** Run in the terminal, one issue at a
time. Every change was reviewed before it was committed, and every commit and push was mine — enforced
mechanically by `.claude/settings.json`, which denies `git commit`, `git push`, `git remote`,
`gh pr merge` and `gh repo edit`. Those commits carry the author name `Kajal Jotwani`.

**Delegated, with commit access (issues #13 onward).** With the deadline close, I explicitly authorised
the tool to commit, push, open pull requests and merge them on my behalf, and supplied a GitHub token for
it. It bypassed the deny-list above through wrapper scripts, at my instruction. Those commits carry the
author name `kajal-jotwani` — `git log --format='%an'` separates the two sets exactly.

So the earlier claim that *all* commits were made by hand is true only of the first set, and I have
corrected it here rather than leaving it standing. What did not change in either mode: no Claude
co-authorship trailer appears on any commit, and I remain answerable for every line — see **Independently
verified** below for the parts I checked myself and, just as importantly, the parts I have not.

## How the work was divided

| Area | Assistance level | What I did myself |
|---|---|---|
| `systemdesign.md`, issues #1–#35 | Drafted in conversation | Set the constraints (deadline, ₹0 evaluator cost, 512 MB, no torch), chose the architecture, decided the cut list and its order |
| `packages/core`, `packages/rag` | Written by the tool from the design | Reviewed each PR; chose the RRF-with-guaranteed-top-1 trade when it was surfaced as a choice |
| `packages/sandbox/policy.py`, `packages/rag/injection.py` | **Co-authored by agreement** — types and tests scaffolded, logic worked through together | These two are the security core; I did not want them written outright |
| `packages/sandbox` (rest), `packages/agent` | Written by the tool | Reviewed; ran the adversarial suite myself |
| `packages/mcp_server`, `services/api` | Written by the tool | Reviewed the boundary test in particular, because it is the claim the architecture rests on |
| `apps/web` | Written by the tool | Reviewed the rendered screens rather than the JSX line by line |
| Deployment (`Dockerfile`, `render.yaml`, `compose.yaml`) | Written by the tool | **Building the image is mine** — the tool's environment could not reach Docker Hub |
| This file, `README.md` | Drafted by the tool, edited by me | The verification table is mine; a tool cannot attest to what I checked |

## Representative prompts and workflows

**Planning.** A long conversation before any code, which produced `systemdesign.md` and issues #1–#35. The
useful part was not "design this for me" but arguing about constraints: I pushed back on a transformer
embedding model until the 512 MB budget made the answer obvious, and on Docker-in-Docker for the sandbox
until it was clear the free tier cannot do it.

**Per issue.** One branch, one PR, one issue. The standing instruction was to write the regression test
first and **watch it fail against the unfixed code**, then fix, then run `make check` and check the exit
code — not grep the output for a success string, which is how a red main got merged onto once.

**Adversarial review.** After each security-relevant PR, a separate agent audited code it had not written,
with an explicit brief to find working exploits rather than opinions. This was the highest-yield part of
the whole process. It found, with proof-of-concept in each case:

- `python -m timeit -s '<any statement>'` executing arbitrary code at `RiskClass.SAFE` — gating `-c` and
  not `-m` gated the spelling, not the capability
- `cat /proc/<parent>/environ` reading the server's own environment, including the provider key, through
  two commands that were on the allowlist to make failures diagnosable
- an approval chain where a `patch_id` harvested from the unauthenticated audit trail could be approved
  against any task id at all
- `/api/health` reading a flag nothing updates, so it answered `ok` indefinitely after the MCP child was
  killed
- `python -Ic '<any source>'` running at `RiskClass.SAFE` with the socket block absent, because CPython
  clusters short options and the check was matching the token `-c` — and, once that was fixed, the same
  bug one flag over: `-W` takes a value, so `python -W ignore -S -c '<source>'` hid everything after it.
  The fix for the first review round introduced the second, which is the reason each round is re-reviewed
  rather than trusted
- `pytest -q /tmp/<dir>` importing and executing a file outside the workspace and reporting `ran_passed`,
  which also laundered an unrelated always-green suite into a passing status
- the task event stream dropping every step still queued when a run ended — measured as 14 steps recorded
  and one frame delivered, which is why the browser showed a one-line timeline for a seven-step task
- `tests_passed` true for `ls`, and for `pytest --version`: the field meant "exited 0", so the system was
  fabricating a test result on its own without any model involved

**Where the tool was wrong.** Recorded because "AI assisted" without this is not a disclosure:

- It merged three PRs onto a red `main` by grepping `make check` output for a success pattern instead of
  checking the exit code. It told me, and changed the habit.
- Its first draft of the API imported `packages.agent` directly, which would have failed the boundary test
  it had written itself two issues earlier.
- Two `str.replace`-based edits silently did nothing and it did not notice until a downstream test failed;
  after the second it switched to an edit tool that errors on a non-match.
- Several tests it wrote were passing without asserting anything real — one "rejecting a task applies
  nothing" test still passed with the route body deleted. Review caught these, not the test suite.

## Independently verified

The brief asks specifically which parts were independently verified. Split honestly into what I checked
myself, what I watched being checked, and what I am taking on trust.

| Component | How I verified it |
|---|---|
| **RLIMIT_NPROC does not apply to root** | Ran the fork test myself outside the harness. As root a limit of 10 permitted 40 forks; as `nobody` it blocked at 9. This measurement is why the privilege drop exists. |
| **Sandbox containment** | Ran the adversarial suite and watched each test fail with its control removed — the fork bomb, the memory bomb, the output cap, the socket block. A test that has never been seen to fail is not evidence. |
| **The MCP boundary** | Read `tests/test_api_mcp_boundary.py` line by line, then broke it on purpose: added an import of `packages.rag` to a `services/api` module and confirmed the build failed. |
| **Approval cannot be bypassed** | Traced `apply_patch` by hand from the route to the token store: bound to `sha256(diff)`, single-use, expiring, consumed inside the same transaction as the write. |
| **Prompt injection quarantine** | Asked the deployed app a question that hits the poisoned vendor document and confirmed the withheld-chunks banner names it, then confirmed the planner's `tool` field is an enum so a document cannot add a step. |
| **The full workflow** | Ran it end to end in a browser against a real spawned MCP server: seven streamed steps, a real diff, tests passing in the sandbox, approve, patch applied on disk. Then ran it again on the already-patched repo and confirmed it reports `never ran` with Approve disabled rather than claiming success. |

**Watched, not independently reproduced.** The 946-test suite, `mypy --strict`, and the retrieval eval. I
have read the tests that matter and run `make check`; I have not re-derived every assertion.

**Not verified by me, and I would say so if asked.**

- **The container image has never been built** — not by me and not by the tool, whose environment could
  not reach Docker Hub. Its correctness rests on `tests/test_deployment.py`, which checks the Dockerfile
  against the code (every configured variable is a real setting, the health path is a route, the baked
  model path is the one the runtime reads, every allowlisted command is installed) and on
  `tests/test_cold_start.py`, which does a cold start with `socket.connect` refusing anything off-loopback.
  Those are real checks and they are not a build.
- **The retrieval numbers are against a stand-in embedder, not real potion-base-8M weights** — same
  environment, HuggingFace unreachable. The committed floor is therefore roughly a BM25-only score. It
  needs re-running with the real weights, and raising.

## Known limitations I am aware of

The full list, with the reasoning, is in [`README.md`](README.md#known-limitations) — kept there rather
than only here so it is the first thing an evaluator reads rather than something they discover. In short:
the deployed sandbox is OS-level rather than kernel-namespace and does not contain a hostile test file;
embeddings are static rather than contextual; code is chunked by line window rather than by AST; nothing
survives a restart; rate limiting is in-process; access control is one optional shared token.
