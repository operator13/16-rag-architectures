"""Base RAG class that all implementations extend."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class Document:
    """Represents a document in the RAG system."""
    content: str
    metadata: Dict[str, Any] = None
    embedding: List[float] = None
    id: str = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""
    documents: List[Document]
    scores: List[float]
    metadata: Dict[str, Any] = None


@dataclass
class GenerationResult:
    """Result from a generation operation."""
    response: str
    sources: List[Document]
    metadata: Dict[str, Any] = None


class BaseRAG(ABC):
    """
    Abstract base class for all RAG implementations.

    Each RAG variant must implement:
    - ingest(): Add documents to the knowledge base
    - retrieve(): Find relevant documents for a query
    - generate(): Generate a response using retrieved context
    - query(): End-to-end RAG pipeline
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.documents: List[Document] = []

    @abstractmethod
    def ingest(self, documents: List[str], metadata: Optional[List[Dict]] = None) -> None:
        """
        Ingest documents into the knowledge base.

        Args:
            documents: List of document strings to ingest
            metadata: Optional metadata for each document
        """
        pass

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """
        Retrieve relevant documents for a query.

        Args:
            query: The search query
            top_k: Number of documents to retrieve

        Returns:
            RetrievalResult containing relevant documents and scores
        """
        pass

    @abstractmethod
    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """
        Generate a response using the query and retrieved context.

        Args:
            query: The user's question
            context: Retrieved documents to use as context

        Returns:
            GenerationResult containing the response and sources
        """
        pass

    def query(self, question: str, top_k: int = 5) -> GenerationResult:
        """
        End-to-end RAG pipeline: retrieve then generate.

        Args:
            question: The user's question
            top_k: Number of documents to retrieve

        Returns:
            GenerationResult containing the answer and sources
        """
        retrieval_result = self.retrieve(question, top_k)
        return self.generate(question, retrieval_result.documents)

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"
