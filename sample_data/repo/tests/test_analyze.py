import pytest

from textstats.analyze import (
    average_word_length,
    top_words,
    unique_word_count,
    word_frequencies,
)

SAMPLE = "A gateway timed out. The gateway retried, and the gateway succeeded."


def test_word_frequencies_counts_repeats():
    assert word_frequencies(SAMPLE)["gateway"] == 3


def test_word_frequencies_is_case_insensitive():
    assert word_frequencies("Alpha alpha ALPHA") == {"alpha": 3}


def test_word_frequencies_rejects_empty():
    with pytest.raises(ValueError, match="text must not be empty"):
        word_frequencies("   ")


def test_top_words_orders_by_frequency():
    assert top_words(SAMPLE, limit=1) == [("gateway", 3)]


def test_top_words_rejects_bad_limit():
    with pytest.raises(ValueError, match="limit must be at least 1"):
        top_words(SAMPLE, limit=0)


def test_unique_word_count():
    assert unique_word_count("one two two three") == 3


def test_unique_word_count_rejects_empty():
    with pytest.raises(ValueError, match="text must not be empty"):
        unique_word_count("")


def test_average_word_length():
    assert average_word_length("aa bb cc") == 2.0


def test_punctuation_is_not_part_of_a_word():
    assert word_frequencies("stop. stop, stop!") == {"stop": 3}
