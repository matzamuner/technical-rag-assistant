class IngestionError(Exception):
    """Base exception for document ingestion failures."""


class UnsupportedDocumentFormatError(IngestionError):
    """Raised when a document format is not supported."""


class EmptyDocumentError(IngestionError):
    """Raised when a document contains no extractable text."""
