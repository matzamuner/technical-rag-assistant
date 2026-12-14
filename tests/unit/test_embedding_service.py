from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.models.document import Chunk
from app.services.embedding.base import EmbeddingProvider
from app.services.embedding.service import EmbeddingService


@pytest.fixture
def provider():
    return Mock(spec=EmbeddingProvider)


@pytest.fixture
def service(provider):
    return EmbeddingService(provider)


def test_embeds_multiple_chunks(service, provider):
    chunks = [
        Chunk(document_id=uuid4(), index=0, text="First chunk"),
        Chunk(document_id=uuid4(), index=1, text="Second chunk"),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]
    provider.embed_documents.return_value = embeddings

    service.embed_chunks(chunks)

    provider.embed_documents.assert_called_once_with(["First chunk", "Second chunk"])


def test_assigns_embeddings_to_correct_chunks(service, provider):
    chunks = [
        Chunk(document_id=uuid4(), index=0, text="First chunk"),
        Chunk(document_id=uuid4(), index=1, text="Second chunk"),
    ]

    first_chunk_id = chunks[0].id
    second_chunk_id = chunks[1].id

    provider.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    service.embed_chunks(chunks)

    assert chunks[0].embedding == [0.1, 0.2, 0.3]
    assert chunks[1].embedding == [0.4, 0.5, 0.6]
    assert chunks[0].id == first_chunk_id
    assert chunks[1].id == second_chunk_id


def test_does_not_call_provider_for_empty_chunks(service, provider):
    service.embed_chunks([])

    provider.embed_documents.assert_not_called()


def test_raises_error_when_embedding_count_does_not_match(service, provider):
    chunks = [
        Chunk(document_id=uuid4(), index=0, text="First chunk"),
        Chunk(document_id=uuid4(), index=1, text="Second chunk"),
    ]

    provider.embed_documents.return_value = [[0.1, 0.2, 0.3]]

    with pytest.raises(ValueError, match="number of embeddings"):
        service.embed_chunks(chunks)

    assert all(chunk.embedding is None for chunk in chunks)
