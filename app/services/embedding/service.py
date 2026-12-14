from app.models.document import Chunk
from app.services.embedding.base import EmbeddingProvider


class EmbeddingService:
    """Coordinate embedding generation for document chunks."""

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider

    def embed_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        texts = [chunk.text for chunk in chunks]
        embeddings = self.provider.embed_documents(texts)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "The number of embeddings must match the number of chunks."
            )

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding
