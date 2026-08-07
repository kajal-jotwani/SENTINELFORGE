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

# Beyond this, a line is not prose and not an assignment — it is a minified bundle or a
# base64 blob. Scanning it costs more than it can find, and every pattern here is linear only
# because nothing forces it to backtrack across a line this long.
MAX_SCANNED_LINE = 4_096


def scan(text: str) -> list[Finding]:
    """Every key-shaped string in `text`, with the line it appeared on."""
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if len(line) > MAX_SCANNED_LINE:
            continue
        for label, pattern in _PATTERNS:
            for match in pattern.finditer(line):
                value = match.group(0)
                findings.append(
                    Finding(
                        label=label,
                        line=number,
                        excerpt=_mask(value),
                    )
                )
    return findings


def redact(text: str) -> str:
    """Replace every key-shaped string with a label saying what was removed.

    Removing it silently would leave a reader wondering whether the tool was working;
    naming the shape tells them what happened without reprinting the secret.

    Line by line, and lines past `MAX_SCANNED_LINE` are passed through. This runs on sandbox
    output — up to `max_output_bytes` of whatever a hostile program chose to print — so the
    work it does has to be bounded by something other than the attacker's line length.
    """
    return "\n".join(
        line if len(line) > MAX_SCANNED_LINE else _redact_line(line) for line in text.split("\n")
    )


def _redact_line(line: str) -> str:
    for label, pattern in _PATTERNS:
        line = pattern.sub(REDACTION.format(label=label), line)
    return line


def _mask(value: str) -> str:
    """Enough to recognise which key it was, never enough to use it."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-2:]} ({len(value)} chars)"
