class DocumentExtractionError(Exception):
    """Base exception for document extraction failures."""


class UnsupportedEncodingError(DocumentExtractionError):
    """Raised when a document uses an unsupported text encoding."""
