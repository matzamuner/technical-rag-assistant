from pathlib import Path

from app.services.chunking import chunk_text
from app.services.extraction.pdf import PDFExtractor
from app.services.extraction.txt import TXTExtractor
from app.services.ingestion_exceptions import (
    EmptyDocumentError,
    UnsupportedDocumentFormatError,
)


class IngestionService:
    """Coordinate document extraction and chunking."""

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

        return chunk_text(extracted_text)