from abc import ABC, abstractmethod
from pathlib import Path


class DocumentExtractor(ABC):
    """Common interface for document text extractors."""

    @abstractmethod
    def extract(self, file_path: Path) -> str:
        """Extract text from a document."""
        pass
