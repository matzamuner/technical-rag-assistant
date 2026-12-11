from pathlib import Path

from app.services.extraction.base import DocumentExtractor
from app.services.extraction.exceptions import UnsupportedEncodingError


class TXTExtractor(DocumentExtractor):
    """Extract text from UTF-8 encoded plain text files."""

    def extract(self, file_path: Path) -> str:
        try:
            return file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise UnsupportedEncodingError(
                f"File '{file_path.name}' is not valid UTF-8."
            ) from error
