import pytest

from app.services.chunking import chunk_text


def test_empty_text_returns_empty_list():
    assert chunk_text("") == []


def test_text_within_chunk_size_returns_single_chunk():
    text = "This is a simple sentence."

    assert chunk_text(text, chunk_size=100) == [text]


def test_preserves_sentence_boundaries():
    text = "First sentence. Second sentence. Third sentence."

    chunks = chunk_text(text, chunk_size=35)

    assert chunks == [
        "First sentence. Second sentence.",
        "Third sentence.",
    ]


def test_splits_long_sentences_at_word_boundaries():
    text = "This sentence contains several words."

    chunks = chunk_text(text, chunk_size=15)

    assert all(len(chunk) <= 15 for chunk in chunks)
    assert " ".join(chunks) == text


def test_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Some text", chunk_size=0)
