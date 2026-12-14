from transformers import AutoTokenizer

from app.services.chunking import chunk_text


def test_chunks_respect_real_tokenizer_limit():
    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    text = (
        "FastAPI is a modern Python web framework. "
        "It supports asynchronous programming and automatic validation. "
        "Sentence Transformers generate dense vector representations. "
    ) * 20

    chunk_size = 200

    chunks = chunk_text(
        text,
        tokenizer=tokenizer,
        chunk_size=chunk_size,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        token_count = len(
            tokenizer.encode(chunk, add_special_tokens=True)
        )

        assert token_count <= chunk_size