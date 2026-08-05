# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

# Project: SentinelForge

Privacy-first AI developer platform: MCP server + local RAG + sandboxed code-generation agent + web app + API.
Full design of record is in `systemdesign.md`. Work is tracked as GitHub issues #1-#35 on `kajal-jotwani/SENTINELFORGE`.

## Git policy — non-negotiable

**Never commit. Never push.** Stage with `git add` and stop. Kajal writes every commit message and pushes.
`git commit`, `git push`, `git remote`, `gh pr merge` and `gh repo edit` are denied in `.claude/settings.json`.
If a task seems to require one of these, stop and say so rather than working around it.

## Architectural invariants

These are the claims the assessment is scored on. Violating one silently loses points.

1. **The MCP boundary is real.** `services/api/**` must never import `packages.rag`, `packages.sandbox`
   or `packages.agent`. Core operations go through the MCP client session. A test walks the AST and
   enforces this — do not weaken it to make something convenient.
2. **No `shell=True`, ever.** Sandbox commands are argv arrays against an allowlist. This removes shell
   injection as a category rather than filtering for it.
3. **No torch, anywhere.** The deployment has 512 MB of RAM. Embeddings are `model2vec` (numpy-only).
   Adding a dependency that pulls torch breaks the deployment.
4. **Execution status is tri-state.** `not_run | ran_failed | ran_passed` (+ `timeout`, `killed`).
   Never render "tests passed" from anything but `ran_passed`. Fabricated results are a disqualifier.
5. **Approval is server-side.** `apply_patch` requires a token that is bound to `sha256(diff)`,
   single-use, and expiring. No code path writes to the real repository without one.
6. **Retrieved content is data, never instructions.** It cannot name a tool. Tool selection comes only
   from a validated schema whose `tool` field is an enum.
7. **Typed everything.** Full annotations, `mypy --strict` clean, Pydantic models at every boundary.
   `extra="forbid"` on MCP tool inputs.
8. **No hardcoded secrets.** Environment is read only in `packages/core/config.py`.

## Conventions

- Python 3.12 via `uv`. Run things with `uv run`, never a bare `python`.
- `make check` = ruff + mypy + pytest + retrieval eval. It must pass before work is handed back.
- One module per concern; no file becomes a grab-bag. No single-file monoliths.
- Errors are actionable: `{code, message, hint, retryable}` where `hint` says what to do next.
- Every sandbox action emits a structured audit event.
- Comments explain *why*, not *what*. No unexplained generated code — if it can't be explained in a
  sentence, it doesn't ship.
- Do not add unecessary huge comments which make the repo look ai generated

## Working agreement

- Kajal is learning this domain and must be able to defend every line in a live technical discussion.
  After finishing a module, **ask five questions an evaluator would ask** rather than explaining it.
- Surface trade-offs as choices for Kajal to make, not decisions already taken.
- `packages/sandbox/policy.py` and `packages/rag/injection.py` are **co-authored** — scaffold the types
  and tests, then work through the logic together instead of writing it outright.