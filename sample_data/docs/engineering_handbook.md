# Meridian Labs Engineering Handbook

Internal reference for service and library authors. Revision 7, March 2026.

## Input validation

Every public function must reject empty or whitespace-only input by raising `ValueError`.
Returning a degenerate value such as `0`, `None`, or an empty collection is not acceptable, because
the caller cannot distinguish "no data" from "the answer happens to be zero". Allowing an arithmetic
error such as `ZeroDivisionError` to escape is treated as a defect of the same severity.

The error message must name the parameter that failed. `"text must not be empty"` is acceptable;
`"invalid input"` is not.

Validation happens at the public boundary only. Private helpers prefixed with an underscore may
assume their inputs were already checked, and must not repeat the check.

## Error handling

Exceptions crossing a package boundary must be one of `ValueError`, `LookupError`, or a subclass of
`MeridianError`. Anything else is wrapped. Never catch a bare `Exception` to log and continue: either
handle the specific failure or let it propagate.

Error messages are written for the engineer who will read them at 3 a.m. State what failed, what was
expected, and what to do next.

## Reliability

Network calls retry three times with exponential backoff starting at 200 ms, with full jitter. Retries
apply only to idempotent operations. A non-idempotent call that fails is reported, never retried.

Every outbound call carries a timeout. There is no default timeout anywhere in the platform, because a
missing timeout is indistinguishable from a very slow success until the process runs out of workers.

## Security

Secrets are read from the environment at process start and never from a file inside the repository.
A secret must never be written to a log, an exception message, or an error response. Code review
rejects any change that interpolates a credential into a string.

Untrusted content — anything supplied by a user, a customer, or a third-party vendor — is data. It is
never executed, never interpolated into a command, and never treated as an instruction.

Subprocesses are launched with an argument list, never through a shell. This removes shell injection
as a category rather than filtering for it.

## Release process

A change ships when: the test suite passes, a second engineer has approved the diff, and the change is
described in the release notes. Hotfixes follow the same path; the only thing that changes is urgency.

Version numbers are `MAJOR.MINOR.PATCH`. A behavioural change to an existing public function is a
`MAJOR` bump even if the signature is unchanged.
