# textstats

Text statistics library used by `textstats-api`.

    pytest

Public functions follow the input validation policy in the Meridian Labs Engineering Handbook:
empty or whitespace-only input raises `ValueError` naming the parameter that failed.

## Known gaps

See INC-2026-0311. `average_word_length` predates the input validation policy and has not been
brought into compliance.
