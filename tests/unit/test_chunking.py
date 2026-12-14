from app.services.chunking import chunk_text


class MockTokenizer:
    """A lightweight tokenizer for deterministic chunking tests."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[str]:
        tokens = [
            word[i : i + 4] for word in text.split() for i in range(0, len(word), 4)
        ]

        if add_special_tokens:
            tokens = ["[CLS]", *tokens, "[SEP]"]

        return tokens


def test_returns_empty_list_for_empty_text():
    assert chunk_text("", MockTokenizer()) == []


def test_returns_empty_list_for_whitespace_only_text():
    assert chunk_text("   ", MockTokenizer()) == []


def test_returns_single_chunk_for_small_text():
    text = "This is a short sentence."

    result = chunk_text(text, MockTokenizer(), chunk_size=10)

    assert result == [text]


def test_groups_sentences_within_token_limit():
    text = "One. Two. Three. Four."

    result = chunk_text(text, MockTokenizer(), chunk_size=6)

    assert result == ["One. Two. Three.", "Four."]


def test_splits_oversized_sentences_at_word_boundaries():
    text = "alpha beta gamma delta"

    result = chunk_text(text, MockTokenizer(), chunk_size=6)

    assert result == ["alpha beta", "gamma delta"]


def test_splits_long_words_when_necessary():
    text = "abcdefghij"

    result = chunk_text(text, MockTokenizer(), chunk_size=4)

    assert result == ["abcdefgh", "ij"]


def test_all_chunks_respect_token_limit():
    tokenizer = MockTokenizer()
    text = (
        "This is a sentence with several words. "
        "Another sentence contains an exceptionallylongword."
    )
    chunk_size = 6

    result = chunk_text(text, tokenizer, chunk_size=chunk_size)

    for chunk in result:
        token_count = len(tokenizer.encode(chunk, add_special_tokens=True))
        assert token_count <= chunk_size


def test_raises_error_for_invalid_chunk_size():
    import pytest

    with pytest.raises(ValueError, match="greater than zero"):
        chunk_text("Some text.", MockTokenizer(), chunk_size=0)
