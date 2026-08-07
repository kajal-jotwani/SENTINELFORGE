"""Key-shaped strings, found before they reach a screen or a log.

Two different jobs, and they are worth distinguishing:

- Scanning **captured output** stops a secret the sandboxed program printed — deliberately
  or by accident — from being rendered into the UI or written to the audit trail.
- Scanning a **proposed diff** stops a patch that hardcodes a credential from being offered
  for approval at all. The brief lists hardcoded credentials as a disqualifier, and a
  reviewer approving a diff should not be the last line of defence against one.

The patterns are shape-based rather than a list of vendors. `sk-` prefixes and 40-character
hex runs outlive any particular vendor's naming, and a new provider's key still looks like a
key. False positives are acceptable here: a redacted test fixture is a nuisance, a leaked
key is not.
"""

import re
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

REDACTION = "[redacted: {label}]"


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    line: int
    excerpt: str


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("groq key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}")),
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google api key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "json web token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    ("bearer credential", re.compile(r"\b[Bb]earer\s+[A-Za-z0-9._~+/-]{20,}")),
    ("url with credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s:/@]+@")),
    (
        "aws secret access key",
        re.compile(r"(?i)aws.{0,20}secret.{0,24}[:=]\s*[\"']?([A-Za-z0-9/+=]{40})"),
    ),
    # An assignment whose name says secret and whose value is long enough to be one. This is
    # the catch-all that survives a vendor nobody has heard of yet.
    #
    # The prefix and suffix are *bounded and delimited*, which matters twice over. `\b` in
    # front missed the commonest spelling of all — `\b` needs a non-word character before the
    # keyword and `GROQ_API_KEY=` has an underscore — so `api_key=` was caught and
    # `GROQ_API_KEY=`, `MY_API_KEY=`, `DB_PASSWORD=` were not, which is the whole shape a real
    # key arrives in. But replacing it with an unanchored `\w*` made the scan quadratic: the
    # engine retries the alternation from every start position, and a 16,000-character line
    # took 8.8 seconds against 0.2 milliseconds. `redact` runs on sandbox output, so that was
    # a remote CPU exhaustion reachable from an unauthenticated route, after the sandbox's own
    # timeout had already been spent. The lookbehind and the mandatory separator between the
    # prefix and the keyword remove the ambiguity that caused it, and they are also what keeps
    # `tokenizer_config`, `cancellationToken` and `MAX_TOKENS` from being redacted as secrets.
    (
        "credential assignment",
        re.compile(
            r"(?i)(?<![A-Za-z0-9])(?:[A-Za-z0-9]{1,24}[_-])?"
            r"(?:api[_-]?key|secret|token|password|passwd|credential)"
            r"(?:[_-][A-Za-z0-9]{1,24})?"
            # The trailing lookahead forbids a value character *and* an open paren, so
            # `token=secrets.token_urlsafe(32)` cannot match by shortening the value: a call
            # is code, not a credential.
            r"\s*[:=]\s*[\"']?([A-Za-z0-9_\-./+]{16,})[\"']?(?![A-Za-z0-9_\-./+(])"
        ),
    ),
)

# Exactly one pattern here is superlinear in line length: `url with credentials`, whose two
# `[^\s:/@]+` runs backtrack against each other. Measured at 3.6-4x per doubling — a single
# `max_output_bytes` line took 66 seconds, on the server, after the sandbox's own wall clock
# had already been spent. Every other pattern is linear at any length.
#
# So the cap is on *that pattern*, not on the line. Skipping the whole line was the cheap fix
# and the wrong one: it let a real key ride through unredacted on a long line, and made
# `propose` report no risk for a diff that hardcoded one — strictly less coverage than before
# the DoS was fixed, on the control the fix was protecting.
SUPERLINEAR_PATTERNS = frozenset({"url with credentials"})
MAX_SCANNED_LINE = 4_096


def _matches(text: str) -> Iterator[tuple[str, re.Match[str]]]:
    """Every pattern's matches over the whole text, superlinear ones bounded per line.

    Whole text, so `\\s*` can still cross a newline: `api_key:` on one line and its value on
    the next is how a YAML or TOML config holds a key, and running line by line silently
    stopped finding those. Measured at 83 ms for a hostile 256 KB blob, which is the cost of
    keeping that coverage.
    """
    for label, pattern in _PATTERNS:
        if label not in SUPERLINEAR_PATTERNS:
            yield from ((label, match) for match in pattern.finditer(text))
            continue
        offset = 0
        for line in text.split("\n"):
            if len(line) <= MAX_SCANNED_LINE:
                for match in pattern.finditer(line):
                    yield label, _shifted(pattern, text, offset + match.start())
            offset += len(line) + 1


def _shifted(pattern: re.Pattern[str], text: str, position: int) -> re.Match[str]:
    found = pattern.search(text, position)
    assert found is not None  # noqa: S101 — it matched the same bytes a moment ago
    return found


def scan(text: str) -> list[Finding]:
    """Every key-shaped string in `text`, with the line it appeared on."""
    return [
        Finding(
            label=label,
            line=text.count("\n", 0, match.start()) + 1,
            excerpt=_mask(match.group(0)),
        )
        for label, match in _matches(text)
    ]


def redact(text: str) -> str:
    """Replace every key-shaped string with a label saying what was removed.

    Removing it silently would leave a reader wondering whether the tool was working;
    naming the shape tells them what happened without reprinting the secret.

    Applied from the end backwards so an earlier replacement cannot move a later offset.
    """
    for label, match in sorted(_matches(text), key=lambda found: -found[1].start()):
        text = text[: match.start()] + REDACTION.format(label=label) + text[match.end() :]
    return text


def _mask(value: str) -> str:
    """Enough to recognise which key it was, never enough to use it."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-2:]} ({len(value)} chars)"
