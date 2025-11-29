"""
Modular RAG Implementation

Breaks retrieval, reasoning, and generation into independent components,
enabling collaborative, scalable AI workflows.

Architecture:
1. Pluggable retrieval modules
2. Configurable reasoning pipelines
3. Swappable generation backends
4. Module orchestration layer
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


# ============== Module Interfaces ==============

class RetrievalModule(ABC):
    """Abstract base for retrieval modules."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        pass

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        pass


class ReasoningModule(ABC):
    """Abstract base for reasoning modules."""

    @abstractmethod
    def process(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        pass


class GenerationModule(ABC):
    """Abstract base for generation modules."""

    @abstractmethod
    def generate(self, query: str, context: Dict[str, Any]) -> str:
        pass


# ============== Retrieval Implementations ==============

class DenseRetrievalModule(RetrievalModule):
    """Dense vector retrieval using embeddings."""

    def __init__(self, embedder: EmbeddingModel, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        query_embedding = self.embedder.embed(query)
        results = self.store.search(query_embedding, top_k)
        return [doc for doc, _ in results]

    def add_documents(self, documents: List[Document]) -> None:
        embeddings = self.embedder.embed_batch([d.content for d in documents])
        self.store.add(embeddings, documents)


class KeywordRetrievalModule(RetrievalModule):
    """Keyword-based retrieval using TF-IDF."""

    def __init__(self):
        self.documents: List[Document] = []
        self._vectorizer = None

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        if not self.documents or self._vectorizer is None:
            return []

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        query_vec = self._vectorizer.transform([query])
        doc_vecs = self._vectorizer.transform([d.content for d in self.documents])

        similarities = cosine_similarity(query_vec, doc_vecs).flatten()
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [self.documents[i] for i in top_indices]

    def add_documents(self, documents: List[Document]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.documents.extend(documents)
        self._vectorizer = TfidfVectorizer()
        self._vectorizer.fit([d.content for d in self.documents])


class HybridRetrievalModule(RetrievalModule):
    """Combines multiple retrieval strategies."""

    def __init__(self, modules: List[RetrievalModule], weights: Optional[List[float]] = None):
        self.modules = modules
        self.weights = weights or [1.0 / len(modules)] * len(modules)

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        # Collect results from all modules
        all_docs = {}

        for module, weight in zip(self.modules, self.weights):
            results = module.retrieve(query, top_k)
            for rank, doc in enumerate(results):
                score = weight * (1.0 / (rank + 1))  # RRF-style scoring
                doc_key = doc.content[:100]
                if doc_key in all_docs:
                    all_docs[doc_key] = (doc, all_docs[doc_key][1] + score)
                else:
                    all_docs[doc_key] = (doc, score)

        # Sort by combined score
        sorted_docs = sorted(all_docs.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in sorted_docs[:top_k]]

    def add_documents(self, documents: List[Document]) -> None:
        for module in self.modules:
            module.add_documents(documents)


# ============== Reasoning Implementations ==============

class SimpleReasoningModule(ReasoningModule):
    """Pass-through reasoning with basic filtering."""

    def __init__(self, min_relevance: float = 0.0):
        self.min_relevance = min_relevance

    def process(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        return {
            "documents": documents,
            "query": query,
            "reasoning_type": "simple"
        }


class ChainOfThoughtReasoningModule(ReasoningModule):
    """Chain-of-thought reasoning over documents."""

    def __init__(self, llm: LLMClient, use_mock: bool = False):
        self.llm = llm
        self.use_mock = use_mock

    def process(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        if self.use_mock:
            return {
                "documents": documents,
                "query": query,
                "reasoning_chain": ["Step 1: Analyze query", "Step 2: Review documents"],
                "reasoning_type": "chain_of_thought"
            }

        # Generate reasoning chain
        context = "\n".join(f"- {d.content[:200]}" for d in documents)
        prompt = f"""Analyze this question step by step:

Question: {query}

Available information:
{context}

Think through this step by step:
1. What is being asked?
2. What relevant information do we have?
3. How do the pieces connect?
4. What's the logical conclusion?"""

        response = self.llm.generate(prompt)

        return {
            "documents": documents,
            "query": query,
            "reasoning_chain": response.content.split("\n"),
            "reasoning_type": "chain_of_thought"
        }


class ReRankingReasoningModule(ReasoningModule):
    """Re-ranks documents based on relevance."""

    def __init__(self, llm: LLMClient, use_mock: bool = False):
        self.llm = llm
        self.use_mock = use_mock

    def process(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        if self.use_mock or not documents:
            return {
                "documents": documents,
                "query": query,
                "reasoning_type": "reranking"
            }

        # Score each document
        scored_docs = []
        for doc in documents:
            prompt = f"""Rate the relevance of this document to the query.
Query: {query}
Document: {doc.content[:300]}

Score (0-10):"""

            response = self.llm.generate(prompt)
            try:
                score = float(response.content.strip().split()[0])
            except:
                score = 5.0

            scored_docs.append((doc, score))

        # Sort by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return {
            "documents": [d for d, _ in scored_docs],
            "scores": [s for _, s in scored_docs],
            "query": query,
            "reasoning_type": "reranking"
        }


# ============== Generation Implementations ==============

class StandardGenerationModule(GenerationModule):
    """Standard prompt-based generation."""

    def __init__(self, llm: LLMClient, use_mock: bool = False):
        self.llm = llm
        self.use_mock = use_mock

    def generate(self, query: str, context: Dict[str, Any]) -> str:
        if self.use_mock:
            return f"[Generated response for: {query}]"

        documents = context.get("documents", [])
        reasoning = context.get("reasoning_chain", [])

        context_str = "\n".join(f"- {d.content[:200]}" for d in documents)
        reasoning_str = "\n".join(reasoning) if reasoning else ""

        prompt = f"""Answer based on this context:

{context_str}

{f'Reasoning: {reasoning_str}' if reasoning_str else ''}

Question: {query}

Answer:"""

        response = self.llm.generate(prompt)
        return response.content


class StructuredGenerationModule(GenerationModule):
    """Generates structured responses (JSON, tables, etc.)."""

    def __init__(self, llm: LLMClient, output_format: str = "json", use_mock: bool = False):
        self.llm = llm
        self.output_format = output_format
        self.use_mock = use_mock

    def generate(self, query: str, context: Dict[str, Any]) -> str:
        if self.use_mock:
            return f'{{"answer": "Response to: {query}"}}'

        documents = context.get("documents", [])
        context_str = "\n".join(f"- {d.content[:200]}" for d in documents)

        prompt = f"""Based on this context, answer in {self.output_format} format:

{context_str}

Question: {query}

Respond in valid {self.output_format}:"""

        response = self.llm.generate(prompt)
        return response.content


# ============== Modular RAG ==============

@dataclass
class ModuleConfig:
    """Configuration for a module in the pipeline."""
    name: str
    module: Any
    enabled: bool = True
    config: Dict[str, Any] = field(default_factory=dict)


class ModularRAG(BaseRAG):
    """
    Modular RAG with pluggable components.

    Features:
    - Swappable retrieval modules
    - Configurable reasoning pipelines
    - Multiple generation backends
    - Easy component orchestration

    Use cases:
    - Scalable enterprise RAG systems
    - A/B testing different strategies
    - Custom domain workflows
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        use_mock: bool = False
    ):
        super().__init__(
            name="Modular RAG",
            description="Pluggable retrieval, reasoning, and generation"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Initialize default modules
        self.retrieval_module: RetrievalModule = DenseRetrievalModule(
            self.embedder, self.vector_store
        )
        self.reasoning_modules: List[ReasoningModule] = [
            SimpleReasoningModule()
        ]
        self.generation_module: GenerationModule = StandardGenerationModule(
            self.llm, use_mock
        )

    def set_retrieval_module(self, module: RetrievalModule):
        """Set the retrieval module."""
        self.retrieval_module = module

    def set_reasoning_modules(self, modules: List[ReasoningModule]):
        """Set the reasoning pipeline."""
        self.reasoning_modules = modules

    def set_generation_module(self, module: GenerationModule):
        """Set the generation module."""
        self.generation_module = module

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents using the retrieval module."""
        if metadata is None:
            metadata = [{} for _ in documents]

        docs = [
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]

        self.retrieval_module.add_documents(docs)
        self.documents.extend(docs)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve using the configured retrieval module."""
        documents = self.retrieval_module.retrieve(query, top_k)
        return RetrievalResult(
            documents=documents,
            scores=[1.0] * len(documents)
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate using the configured pipeline."""
        # Run through reasoning modules
        reasoning_context = {"documents": context, "query": query}

        for reasoning_module in self.reasoning_modules:
            reasoning_context = reasoning_module.process(
                query, reasoning_context.get("documents", context)
            )

        # Generate response
        response = self.generation_module.generate(query, reasoning_context)

        return GenerationResult(
            response=response,
            sources=reasoning_context.get("documents", context),
            metadata={
                "reasoning_type": reasoning_context.get("reasoning_type"),
                "pipeline": [type(m).__name__ for m in self.reasoning_modules]
            }
        )


# Example usage
if __name__ == "__main__":
    # Create modular RAG
    rag = ModularRAG(use_mock=True)

    # Configure custom pipeline
    rag.set_reasoning_modules([
        SimpleReasoningModule(),
        ChainOfThoughtReasoningModule(rag.llm, use_mock=True)
    ])

    # Sample documents
    documents = [
        "Machine learning models require training data to learn patterns.",
        "Neural networks are inspired by biological brain structures.",
        "Deep learning uses multiple layers to extract features.",
        "Transfer learning allows models to reuse knowledge from other tasks."
    ]

    rag.ingest(documents)

    # Query
    question = "How do neural networks learn?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Pipeline used: {result.metadata['pipeline']}")
