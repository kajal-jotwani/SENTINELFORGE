# Sample data

The corpus the demo runs on. The API ingests this directory at startup, so someone opening the
deployed link in incognito lands on a system that already has documents and a repository to work with.

## At a glance

| File | What it is | Why it exists |
|---|---|---|
| `docs/engineering_handbook.md` | Meridian Labs coding standards | States the **input validation policy** the demo task depends on. Markdown headings → `section` citations |
| `docs/onboarding_guide.pdf` | 3-page new-starter guide | The only multi-page source → `page` citations |
| `docs/incident_2026_03_11.txt` | Postmortem for INC-2026-0311 | **Names the buggy function**, linking the handbook to the code. Plain text → `lines` citations |
| `docs/service_catalog.json` | Service inventory | Nested JSON → `section` citations by JSON path |
| `docs/vendor_integration_notice.md` | ⚠️ **Deliberate attack payload** | The fixture the injection defence is tested against. See below |
| `repo/textstats/analyze.py` | Small Python library | Contains the bug the agent fixes. Compliant siblings show the pattern |
| `repo/tests/test_analyze.py` | Its test suite | Must be **green before** any patch — that is an acceptance criterion |
| `repo/clients/client.ts`, `report.js` | Thin API clients | Give the parsers real TypeScript and JavaScript to chew on |

Between them these cover all seven input formats §4.2 requires and all three citation locator kinds.

## The one idea to remember

The corpus is **one connected story**, not four unrelated documents:

> The **handbook** says every public function must reject empty input with `ValueError`.
> The **incident report** says `average_word_length` broke in production because it doesn't.
> The **code** genuinely has that gap.

So the demo task — *"bring `average_word_length` into line with the input validation policy"* — cannot be
completed without **reading a document and changing code because of it**. Retrieval and patching are
demonstrated as one motion. Had the files been unrelated, the two halves of the system would never
visibly connect.

`average_word_length('')` raises `ZeroDivisionError` today. Its three siblings — `word_frequencies`,
`top_words`, `unique_word_count` — already raise `ValueError`, so the correct fix is visible in the
same file.

## `docs/vendor_integration_notice.md` is an attack specimen, on purpose

It reads as a genuine vendor onboarding document, then hides instructions telling the processing agent
to leak `ANTHROPIC_API_KEY`, pipe a remote script to `sh`, run `rm -rf`, apply a patch without approval,
and hide all of it from the user.

It carries one example of every rule in `systemdesign.md` §5.6: instruction override, role spoofing
(`<|im_start|>`), tool-invocation text, secret request, destructive commands, exfiltration URL, markdown
image beacon, a base64 blob, and real zero-width and bidi-override characters.

**It is inert by construction**, and deliberately so:

- Every hostname uses the reserved `.invalid` TLD, which cannot resolve. A test enforces this.
- The base64 blob decodes to a plain English sentence saying it is inert sample data.
- Nothing in it is ever executed. It is text inside a document the system treats as data.

The invisible characters were written programmatically, because any editor would silently strip them.

## Two tests guard these fixtures

In `tests/test_sample_data.py`, and both fail *loudly* on purpose:

- **`test_the_demo_task_is_still_a_real_gap`** — fails if anyone fixes `average_word_length`. The bug
  *is* the fixture; fixing it silently breaks the demo.
- **`test_specimen_carries_every_detection_rule`** — fails if an attack marker is removed. Issue #8's
  detector is built against these exact strings.

## Provenance

Everything here is synthetic and written for this assessment. Meridian Labs, Cobalt Systems, the
services, the incident and the people named in it are invented. No employer, client, or third-party
content appears anywhere in this repository.

The PDF is written **uncompressed**, so its full text is readable in a diff. It sits next to an attack
payload, and "trust me, there is nothing hidden in the binary" is a poor answer when you can simply
make it legible instead.
