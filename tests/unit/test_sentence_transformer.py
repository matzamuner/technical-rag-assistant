from unittest.mock import MagicMock, patch

import numpy as np

from app.services.embedding.sentence_transformer import (
    SentenceTransformerProvider,
)


@patch("app.services.embedding.sentence_transformer.SentenceTransformer")
def test_initializes_model(mock_sentence_transformer):
    SentenceTransformerProvider()

    mock_sentence_transformer.assert_called_once_with(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@patch("app.services.embedding.sentence_transformer.SentenceTransformer")
def test_embeds_documents_in_batch(mock_sentence_transformer):
    mock_model = MagicMock()
    mock_model.encode_document.return_value = np.array(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    )
    mock_sentence_transformer.return_value = mock_model

    provider = SentenceTransformerProvider()
    texts = ["First document chunk", "Second document chunk"]

    result = provider.embed_documents(texts)

    mock_model.encode_document.assert_called_once_with(texts)
    assert result == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@patch("app.services.embedding.sentence_transformer.SentenceTransformer")
def test_embeds_query(mock_sentence_transformer):
    mock_model = MagicMock()
    mock_model.encode_query.return_value = np.array([0.1, 0.2, 0.3])
    mock_sentence_transformer.return_value = mock_model

    provider = SentenceTransformerProvider()
    query = "How does FastAPI handle dependencies?"

    result = provider.embed_query(query)

    mock_model.encode_query.assert_called_once_with(query)
    assert result == [0.1, 0.2, 0.3]
