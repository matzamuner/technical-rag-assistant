from pathlib import Path

from pypdf import PdfReader

from app.services.extraction.base import DocumentExtractor


class PDFExtractor(DocumentExtractor):
    """Extract text from PDF documents."""

    def extract(self, file_path: Path) -> str:
        reader = PdfReader(file_path)

        extracted_pages = [page.extract_text() for page in reader.pages]

        return "\n".join(text for text in extracted_pages if text).strip()
