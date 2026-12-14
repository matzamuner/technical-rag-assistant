from unittest.mock import patch

import pytest

from app.models.document import Chunk, Document
from app.services.extraction.exceptions import UnsupportedEncodingError
from app.services.ingestion import IngestionService
from app.services.ingestion_exceptions import (
    EmptyDocumentError,
    UnsupportedDocumentFormatError,
)


class MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[str]:
        tokens = [
            word[i : i + 4] for word in text.split() for i in range(0, len(word), 4)
        ]

        if add_special_tokens:
            tokens = ["[CLS]", *tokens, "[SEP]"]

        return tokens


@pytest.fixture
def tokenizer():
    return MockTokenizer()


@pytest.fixture
def service(tokenizer):
    return IngestionService(tokenizer=tokenizer)


def test_ingests_txt_document(tmp_path, service):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Python is a programming language.", encoding="utf-8")

    with patch("app.services.ingestion.TXTExtractor") as mock_extractor:
        mock_extractor.return_value.extract.return_value = (
            "Python is a programming language."
        )

        result = service.ingest(file_path)

    mock_extractor.return_value.extract.assert_called_once_with(file_path)

    assert isinstance(result, Document)
    assert result.filename == "document.txt"
    assert result.file_type == "txt"
    assert len(result.chunks) == 1

    chunk = result.chunks[0]

    assert isinstance(chunk, Chunk)
    assert chunk.document_id == result.id
    assert chunk.index == 0
    assert chunk.text == "Python is a programming language."


def test_ingests_pdf_document(tmp_path, service):
    file_path = tmp_path / "document.pdf"
    file_path.touch()

    with patch("app.services.ingestion.PDFExtractor") as mock_extractor:
        mock_extractor.return_value.extract.return_value = (
            "FastAPI is a Python web framework."
        )

        result = service.ingest(file_path)

    mock_extractor.return_value.extract.assert_called_once_with(file_path)

    assert isinstance(result, Document)
    assert result.filename == "document.pdf"
    assert result.file_type == "pdf"
    assert len(result.chunks) == 1

    chunk = result.chunks[0]

    assert isinstance(chunk, Chunk)
    assert chunk.document_id == result.id
    assert chunk.index == 0
    assert chunk.text == "FastAPI is a Python web framework."


def test_rejects_unsupported_document_format(tmp_path, service):
    file_path = tmp_path / "document.docx"

    with (
        patch("app.services.ingestion.PDFExtractor") as mock_pdf,
        patch("app.services.ingestion.TXTExtractor") as mock_txt,
    ):
        with pytest.raises(UnsupportedDocumentFormatError):
            service.ingest(file_path)

    mock_pdf.assert_not_called()
    mock_txt.assert_not_called()


def test_rejects_empty_document(tmp_path, service):
    file_path = tmp_path / "empty.txt"

    with patch("app.services.ingestion.TXTExtractor") as mock_extractor:
        mock_extractor.return_value.extract.return_value = ""

        with pytest.raises(EmptyDocumentError):
            service.ingest(file_path)


def test_rejects_whitespace_only_document(tmp_path, service):
    file_path = tmp_path / "whitespace.txt"

    with patch("app.services.ingestion.TXTExtractor") as mock_extractor:
        mock_extractor.return_value.extract.return_value = "   \n\t"

        with pytest.raises(EmptyDocumentError):
            service.ingest(file_path)


def test_propagates_extraction_errors(tmp_path, service):
    file_path = tmp_path / "document.txt"

    with patch("app.services.ingestion.TXTExtractor") as mock_extractor:
        mock_extractor.return_value.extract.side_effect = UnsupportedEncodingError(
            "File is not valid UTF-8."
        )

        with pytest.raises(UnsupportedEncodingError):
            service.ingest(file_path)


def test_assigns_correct_metadata_to_multiple_chunks(tmp_path, service):
    file_path = tmp_path / "document.txt"
    file_path.touch()

    extracted_text = "Some extracted document text."
    expected_chunks = [
        "First chunk",
        "Second chunk",
        "Third chunk",
    ]

    with (
        patch("app.services.ingestion.TXTExtractor") as mock_extractor,
        patch(
            "app.services.ingestion.chunk_text",
            return_value=expected_chunks,
        ) as mock_chunk_text,
    ):
        mock_extractor.return_value.extract.return_value = extracted_text

        result = service.ingest(file_path)

    mock_chunk_text.assert_called_once_with(
        extracted_text,
        tokenizer=service.tokenizer,
    )

    assert len(result.chunks) == 3

    for index, chunk in enumerate(result.chunks):
        assert chunk.index == index
        assert chunk.document_id == result.id

    assert [chunk.text for chunk in result.chunks] == expected_chunks
