from transformers import PreTrainedTokenizerBase

from sentence_transformers import SentenceTransformer

from app.services.embedding.base import EmbeddingProvider


class SentenceTransformerProvider(EmbeddingProvider):
    """Generate embeddings using a local Sentence Transformer model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model = SentenceTransformer(model_name)

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self.model.tokenizer

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode_document(texts)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode_query(text)
        return embedding.tolist()
