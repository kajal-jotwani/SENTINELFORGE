"""Shared fixtures.

`tiny_model_dir` builds a real `model2vec` artifact rather than mocking the library, so the
tests exercise the actual `from_pretrained` -> `encode` -> numpy path. The vocabulary is
small and the weights are seeded noise: what is under test is the backend contract (shape,
dtype, normalisation, loading from a path without network), not semantic quality. Semantic
quality is what eval/ measures, against the real weights.
"""

from pathlib import Path

import numpy as np
import pytest

VOCAB = [
    "[UNK]",
    "the",
    "sandbox",
    "enforces",
    "a",
    "memory",
    "limit",
    "rlimit_as",
    "rlimit_nproc",
    "fork",
    "bomb",
    "empty",
    "input",
    "valueerror",
    "average_word_length",
    "handbook",
    "public",
    "function",
    "reject",
]


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from model2vec import StaticModel
    from tokenizers import Tokenizer, models, pre_tokenizers

    word_level = models.WordLevel(vocab={w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]")  # noqa: S106
    tokenizer = Tokenizer(word_level)
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(len(VOCAB), 256)).astype(np.float32)

    destination = tmp_path_factory.mktemp("models") / "tiny"
    StaticModel(vectors=vectors, tokenizer=tokenizer, config={"normalize": True}).save_pretrained(
        str(destination)
    )
    return destination


@pytest.fixture
def store_db(tmp_path: Path) -> str:
    return str(tmp_path / "index.db")
