from pathlib import Path
from transformers import PreTrainedTokenizerBase

from app.models.document import Chunk, Document
from app.services.chunking import chunk_text
from app.services.extraction.pdf import PDFExtractor
from app.services.extraction.txt import TXTExtractor
from app.services.ingestion_exceptions import (
    EmptyDocumentError,
    UnsupportedDocumentFormatError,
)


class IngestionService:
    """Coordinate document extraction and chunking."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer

    def ingest(self, file_path: Path) -> list[str]:
        extension = file_path.suffix.lower()

        if extension == ".pdf":
            extractor = PDFExtractor()
        elif extension == ".txt":
            extractor = TXTExtractor()
        else:
            raise UnsupportedDocumentFormatError(
                f"Unsupported document format: '{extension}'."
            )

        extracted_text = extractor.extract(file_path)

        if not extracted_text.strip():
            raise EmptyDocumentError(
                f"Document '{file_path.name}' contains no extractable text."
            )

        document = Document(
            filename=file_path.name,
            file_type=extension.lstrip("."),
        )

        document.chunks = [
            Chunk(
                document_id=document.id,
                index=index,
                text=text,
            )
            for index, text in enumerate(
                chunk_text(
                    extracted_text,
                    tokenizer=self.tokenizer,
                )
            )
        ]

        return document
