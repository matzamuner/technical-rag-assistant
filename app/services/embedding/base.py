from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Common interface for embedding providers."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for document chunks."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a user query."""
        pass
