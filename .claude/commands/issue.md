---
description: Work a SentinelForge GitHub issue end to end, stopping before commit
argument-hint: <issue-number>
---

Work GitHub issue **#$1** in `kajal-jotwani/SENTINELFORGE`.

## Steps

1. **Read the issue**: `gh issue view $1`. Note its scope, acceptance criteria, and `Depends on:` line.
2. **Check dependencies.** If a dependency issue is still open, say so and ask whether to proceed
   anyway — do not silently build on something that does not exist yet.
3. **Consult `systemdesign.md`** for the section this issue implements. The design doc is the contract;
   if the issue and the design disagree, raise it rather than picking one.
4. **State the plan** before writing code: the files you will create or change, and how you will verify.
   Wait for confirmation if the approach involves a trade-off Kajal has not already decided.
5. **Create the branch**: `git checkout -b feat/issue-$1` from `main`.
6. **Implement**, honouring every architectural invariant in CLAUDE.md.
7. **Stage**: `git add` the relevant paths. **Do not commit. Do not push.**
   Staging comes *before* verification, not after: `tests/test_repo_structure.py` scans `git ls-files`,
   so an untracked file is invisible to the secret scan. A `make check` run before staging can pass on
   a state that fails once staged.
8. **Verify**: run `make check` and report its real output and exit code. If anything fails, fix it,
   `git add` again, and re-run — the authoritative result is the one from the fully staged tree.
   Never describe a pass you did not observe.
9. **Audit** if the issue touches security-sensitive code:
   - `packages/sandbox/**`, `patching.py`, or the approval path → spawn the `sandbox-adversary` agent
   - `packages/mcp_server/**` or `services/api/mcp_client.py` → spawn the `mcp-conformance` agent
   - parsers, chunking, embeddings, retrieval, or injection → spawn the `rag-evaluator` agent
10. **Hand back** with:
    - what changed and why, in a few lines
    - the real `make check` result
    - any audit findings
    - **five questions an evaluator would ask about this code** — ask them, do not answer them
    - a suggested commit message for Kajal to use
    - the line to append to `AI_USAGE.md`

## Reminders

- Never commit, push, or merge. Those are denied and they are Kajal's job.
- Anything above about verification is literal: report what actually happened, including failures.
