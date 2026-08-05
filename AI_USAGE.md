# AI Usage Disclosure

Required by section 10 of the assessment brief. This file is maintained **as the work happens**, not
reconstructed afterwards.

## Tools used

| Tool | Version / model | Role |
|---|---|---|
| Claude Code | Opus 5 | Primary implementation assistant, run locally in the terminal |

Claude Code was used interactively throughout. No autonomous or unattended code generation was accepted
into the repository: every change was reviewed before being committed, and **all commits and pushes were
made by me, not by the tool** — enforced mechanically via `.claude/settings.json`, which denies
`git commit`, `git push`, `git remote`, `gh pr merge` and `gh repo edit`.

## How the work was divided

<!-- Filled in as work proceeds. Be specific and honest. -->

| Area | Assistance level | What I did myself |
|---|---|---|
| | | |

## Representative prompts and workflows

<!--
Record the actual shape of the collaboration, not idealised prompts. Include at least:
- the planning conversation that produced systemdesign.md and issues #1-#35
- the /issue <n> workflow used per issue
- the adversarial review loop (sandbox-adversary agent auditing the sandbox it did not write)
-->

## Independently verified

<!--
The brief asks specifically which parts were independently verified. For each entry state HOW it was
verified, not just that it was. Examples of real verification:
- ran the adversarial test and watched it fail when the control was removed
- traced the code path by hand and confirmed the claimed behaviour
- reproduced the security control manually outside the test harness
-->

| Component | How I verified it |
|---|---|
| | |

## Known limitations I am aware of

<!-- Carried from systemdesign.md; kept here so nothing is discovered by the evaluator first. -->
