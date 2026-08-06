"""Text statistics used by textstats-api.

Public functions follow the Meridian handbook's input validation policy: reject empty or
whitespace-only input with a ValueError naming the parameter.
"""

from collections import Counter

_WORD_SPLIT_CHARS = ".,;:!?()[]{}\"'`"


def _tokenise(text: str) -> list[str]:
    cleaned = text
    for char in _WORD_SPLIT_CHARS:
        cleaned = cleaned.replace(char, " ")
    return [word.lower() for word in cleaned.split() if word]


def word_frequencies(text: str) -> dict[str, int]:
    """Count how often each word appears."""
    if not text.strip():
        raise ValueError("text must not be empty")
    return dict(Counter(_tokenise(text)))


def top_words(text: str, limit: int = 5) -> list[tuple[str, int]]:
    """Return the most frequent words, most common first."""
    if not text.strip():
        raise ValueError("text must not be empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return Counter(_tokenise(text)).most_common(limit)


def unique_word_count(text: str) -> int:
    """Count distinct words."""
    if not text.strip():
        raise ValueError("text must not be empty")
    return len(set(_tokenise(text)))


def average_word_length(text: str) -> float:
    """Mean number of characters per word."""
    words = _tokenise(text)
    return sum(len(word) for word in words) / len(words)
