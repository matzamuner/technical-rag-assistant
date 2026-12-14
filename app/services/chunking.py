import re

from transformers import PreTrainedTokenizerBase


def _token_count(text: str, tokenizer: PreTrainedTokenizerBase) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def _split_long_word(
    word: str,
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int,
) -> list[str]:
    """Split a word into pieces that fit within the token limit."""
    pieces = []

    while word:
        low = 1
        high = len(word)
        best_length = 0

        while low <= high:
            middle = (low + high) // 2
            candidate = word[:middle]

            if _token_count(candidate, tokenizer) <= chunk_size:
                best_length = middle
                low = middle + 1
            else:
                high = middle - 1

        if best_length == 0:
            raise ValueError("Unable to split text within the specified token limit.")

        pieces.append(word[:best_length])
        word = word[best_length:]

    return pieces


def chunk_text(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 200,
) -> list[str]:
    """Split text into token-limited chunks while preserving sentences."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    text = text.strip()

    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        candidate = f"{current_chunk} {sentence}".strip() if current_chunk else sentence

        if _token_count(candidate, tokenizer) <= chunk_size:
            current_chunk = candidate
            continue

        if current_chunk:
            chunks.append(current_chunk)
            current_chunk = ""

        if _token_count(sentence, tokenizer) <= chunk_size:
            current_chunk = sentence
            continue

        words = sentence.split()
        word_chunk = ""

        for word in words:
            word_pieces = (
                _split_long_word(word, tokenizer, chunk_size)
                if _token_count(word, tokenizer) > chunk_size
                else [word]
            )

            for piece in word_pieces:
                candidate = f"{word_chunk} {piece}".strip() if word_chunk else piece

                if _token_count(candidate, tokenizer) <= chunk_size:
                    word_chunk = candidate
                else:
                    if word_chunk:
                        chunks.append(word_chunk)

                    word_chunk = piece

        if word_chunk:
            current_chunk = word_chunk

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
