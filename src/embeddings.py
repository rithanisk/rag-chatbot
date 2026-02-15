"""Embedding service using LlamaIndex with HuggingFace models."""

from typing import List, Optional
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from src.config import Config


class EmbeddingService:
    """Service for generating embeddings using LlamaIndex."""

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the embedding service.

        Args:
            model_name: Name of the HuggingFace model to use
        """
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self._embedder = None

    @property
    def embedder(self) -> HuggingFaceEmbedding:
        """Lazy initialization of the embedder."""
        if self._embedder is None:
            # Auto-detect best device
            import torch

            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"  # Apple Silicon GPU
            else:
                device = "cpu"

            self._embedder = HuggingFaceEmbedding(
                model_name=self.model_name,
                device=device,
            )
        return self._embedder

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            List of float values representing the embedding vector
        """
        embedding = self.embedder.get_text_embedding(text)
        return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        embeddings = self.embedder.get_text_embedding_batch(texts)
        return [
            emb.tolist() if hasattr(emb, "tolist") else list(emb) for emb in embeddings
        ]

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors."""
        # Get dimension by embedding a dummy text
        dummy_embedding = self.embed_text("test")
        return len(dummy_embedding)
