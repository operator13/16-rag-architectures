"""Embedding utilities for RAG systems."""

import hashlib
from typing import List, Optional
import numpy as np


class EmbeddingModel:
    """
    Embedding model wrapper supporting multiple backends.

    Supports:
    - OpenAI embeddings
    - Sentence Transformers (local)
    - Mock embeddings (for testing)
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        backend: str = "openai",
        dimension: int = 1536
    ):
        self.model_name = model_name
        self.backend = backend
        self.dimension = dimension
        self._model = None

    def _init_model(self):
        """Lazy initialization of the embedding model."""
        if self._model is not None:
            return

        if self.backend == "openai":
            try:
                from openai import OpenAI
                self._model = OpenAI()
            except ImportError:
                raise ImportError("OpenAI package required: pip install openai")

        elif self.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self.dimension = self._model.get_sentence_embedding_dimension()
            except ImportError:
                raise ImportError(
                    "Sentence Transformers required: pip install sentence-transformers"
                )

        elif self.backend == "mock":
            self._model = "mock"

        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def embed(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings
        """
        self._init_model()

        if self.backend == "openai":
            response = self._model.embeddings.create(
                model=self.model_name,
                input=texts
            )
            return [item.embedding for item in response.data]

        elif self.backend == "sentence_transformers":
            embeddings = self._model.encode(texts)
            return embeddings.tolist()

        elif self.backend == "mock":
            return [self._mock_embedding(text) for text in texts]

        raise ValueError(f"Unknown backend: {self.backend}")

    def _mock_embedding(self, text: str) -> List[float]:
        """Generate deterministic mock embedding for testing."""
        # Create deterministic embedding from text hash
        hash_bytes = hashlib.sha256(text.encode()).digest()
        np.random.seed(int.from_bytes(hash_bytes[:4], 'big'))
        return np.random.randn(self.dimension).tolist()

    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    @staticmethod
    def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
        """Calculate Euclidean distance between two vectors."""
        return float(np.linalg.norm(np.array(vec1) - np.array(vec2)))


class SparseEmbedding:
    """
    Sparse embedding using TF-IDF or BM25 for hybrid retrieval.
    """

    def __init__(self, method: str = "tfidf"):
        self.method = method
        self._vectorizer = None
        self._fitted = False

    def fit(self, documents: List[str]):
        """Fit the sparse embedding model on documents."""
        if self.method == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer()
            self._vectorizer.fit(documents)
            self._fitted = True
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def embed(self, text: str) -> np.ndarray:
        """Generate sparse embedding for text."""
        if not self._fitted:
            raise RuntimeError("Must call fit() before embed()")
        return self._vectorizer.transform([text]).toarray()[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate sparse embeddings for multiple texts."""
        if not self._fitted:
            raise RuntimeError("Must call fit() before embed_batch()")
        return self._vectorizer.transform(texts).toarray()
