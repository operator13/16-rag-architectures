"""
Hybrid RAG Implementation

Combines multiple retrieval approaches, bridging structured and
unstructured data for high precision.

Architecture:
1. Dense retrieval (embeddings)
2. Sparse retrieval (BM25/TF-IDF)
3. Structured query (SQL/GraphQL)
4. Reciprocal Rank Fusion
5. Adaptive weighting
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class RetrievalMethod:
    """Configuration for a retrieval method."""
    name: str
    weight: float = 1.0
    enabled: bool = True


class SparseRetriever:
    """BM25-style sparse retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: List[Document] = []
        self.doc_freqs: Dict[str, int] = defaultdict(int)
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return text.lower().split()

    def add_documents(self, documents: List[Document]):
        """Index documents for sparse retrieval."""
        start_idx = len(self.documents)
        self.documents.extend(documents)

        for i, doc in enumerate(documents):
            doc_idx = start_idx + i
            tokens = self._tokenize(doc.content)
            self.doc_lengths.append(len(tokens))

            # Count term frequencies
            term_freqs = defaultdict(int)
            for token in tokens:
                term_freqs[token] += 1

            # Update inverted index
            for token, freq in term_freqs.items():
                self.inverted_index[token].append((doc_idx, freq))

            # Update document frequencies
            for token in set(tokens):
                self.doc_freqs[token] += 1

        # Update average document length
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """BM25 search."""
        if not self.documents:
            return []

        query_tokens = self._tokenize(query)
        scores = defaultdict(float)
        N = len(self.documents)

        for token in query_tokens:
            if token not in self.inverted_index:
                continue

            # IDF component
            df = self.doc_freqs[token]
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1)

            for doc_idx, tf in self.inverted_index[token]:
                # BM25 score
                doc_len = self.doc_lengths[doc_idx]
                tf_component = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
                )
                scores[doc_idx] += idf * tf_component

        # Sort by score
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [
            (self.documents[doc_idx], score)
            for doc_idx, score in sorted_results[:top_k]
        ]


class StructuredRetriever:
    """Retrieval from structured data sources."""

    def __init__(self):
        self.tables: Dict[str, List[Dict]] = {}

    def add_table(self, name: str, data: List[Dict]):
        """Add a structured table."""
        self.tables[name] = data

    def query(
        self,
        table: str,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 10
    ) -> List[Document]:
        """Query structured data."""
        if table not in self.tables:
            return []

        results = self.tables[table]

        # Apply filters
        if filters:
            filtered = []
            for row in results:
                match = all(
                    row.get(k) == v for k, v in filters.items()
                )
                if match:
                    filtered.append(row)
            results = filtered

        # Convert to documents
        documents = []
        for row in results[:limit]:
            content = " | ".join(f"{k}: {v}" for k, v in row.items())
            documents.append(Document(
                content=content,
                metadata={"source": "structured", "table": table, **row}
            ))

        return documents


class HybridRAG(BaseRAG):
    """
    Hybrid RAG combining multiple retrieval strategies.

    Features:
    - Dense vector retrieval
    - Sparse BM25 retrieval
    - Structured data queries
    - Reciprocal Rank Fusion
    - Adaptive method weighting

    Use cases:
    - Enterprise search
    - E-commerce product search
    - Knowledge base with structured metadata
    - Multi-source information retrieval
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        dense_weight: float = 0.5,
        sparse_weight: float = 0.3,
        structured_weight: float = 0.2,
        fusion_k: int = 60,
        use_mock: bool = False
    ):
        super().__init__(
            name="Hybrid RAG",
            description="Multiple retrieval approaches combined"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Retrieval components
        self.dense_store = VectorStore(dimension=self.embedder.dimension)
        self.sparse_retriever = SparseRetriever()
        self.structured_retriever = StructuredRetriever()

        # Method configuration
        self.methods = {
            "dense": RetrievalMethod(name="dense", weight=dense_weight),
            "sparse": RetrievalMethod(name="sparse", weight=sparse_weight),
            "structured": RetrievalMethod(name="structured", weight=structured_weight)
        }
        self.fusion_k = fusion_k

    def set_method_weight(self, method: str, weight: float):
        """Adjust weight for a retrieval method."""
        if method in self.methods:
            self.methods[method].weight = weight

    def enable_method(self, method: str, enabled: bool = True):
        """Enable or disable a retrieval method."""
        if method in self.methods:
            self.methods[method].enabled = enabled

    def add_structured_data(self, table_name: str, data: List[Dict]):
        """Add structured data for hybrid retrieval."""
        self.structured_retriever.add_table(table_name, data)

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents into both dense and sparse indexes."""
        if metadata is None:
            metadata = [{} for _ in documents]

        # Create document objects
        docs = [
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]

        # Dense indexing
        embeddings = self.embedder.embed_batch(documents)
        self.dense_store.add(embeddings, docs)

        # Sparse indexing
        self.sparse_retriever.add_documents(docs)

        self.documents.extend(docs)

    def _reciprocal_rank_fusion(
        self,
        result_lists: List[List[Tuple[Document, float]]],
        weights: List[float]
    ) -> List[Tuple[Document, float]]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF score = sum(weight / (k + rank)) for each result list
        """
        doc_scores: Dict[str, Tuple[Document, float]] = {}

        for results, weight in zip(result_lists, weights):
            for rank, (doc, _) in enumerate(results):
                doc_key = doc.content[:100]  # Use content prefix as key
                rrf_score = weight / (self.fusion_k + rank + 1)

                if doc_key in doc_scores:
                    existing_doc, existing_score = doc_scores[doc_key]
                    doc_scores[doc_key] = (existing_doc, existing_score + rrf_score)
                else:
                    doc_scores[doc_key] = (doc, rrf_score)

        # Sort by fused score
        sorted_results = sorted(
            doc_scores.values(),
            key=lambda x: x[1],
            reverse=True
        )

        return sorted_results

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        structured_filters: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """
        Hybrid retrieval using multiple methods.

        Combines dense, sparse, and structured retrieval with RRF.
        """
        result_lists = []
        weights = []

        # Dense retrieval
        if self.methods["dense"].enabled:
            query_embedding = self.embedder.embed(query)
            dense_results = self.dense_store.search(query_embedding, top_k * 2)
            result_lists.append(dense_results)
            weights.append(self.methods["dense"].weight)

        # Sparse retrieval
        if self.methods["sparse"].enabled:
            sparse_results = self.sparse_retriever.search(query, top_k * 2)
            result_lists.append(sparse_results)
            weights.append(self.methods["sparse"].weight)

        # Structured retrieval
        if self.methods["structured"].enabled and self.structured_retriever.tables:
            # Simple keyword extraction for structured query
            keywords = [w for w in query.lower().split() if len(w) > 3]

            structured_docs = []
            for table_name in self.structured_retriever.tables:
                docs = self.structured_retriever.query(
                    table_name,
                    filters=structured_filters,
                    limit=top_k
                )
                for doc in docs:
                    # Score based on keyword matches
                    content_lower = doc.content.lower()
                    score = sum(1 for kw in keywords if kw in content_lower)
                    structured_docs.append((doc, score))

            structured_docs.sort(key=lambda x: x[1], reverse=True)
            result_lists.append(structured_docs[:top_k * 2])
            weights.append(self.methods["structured"].weight)

        # Fuse results
        if result_lists:
            fused_results = self._reciprocal_rank_fusion(result_lists, weights)
        else:
            fused_results = []

        documents = [doc for doc, _ in fused_results[:top_k]]
        scores = [score for _, score in fused_results[:top_k]]

        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={
                "methods_used": [m.name for m in self.methods.values() if m.enabled],
                "fusion_method": "reciprocal_rank_fusion"
            }
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response from hybrid context."""
        # Separate structured and unstructured context
        structured_context = []
        unstructured_context = []

        for doc in context:
            if doc.metadata.get("source") == "structured":
                structured_context.append(doc.content)
            else:
                unstructured_context.append(doc.content)

        prompt_parts = ["Based on the following information:\n"]

        if structured_context:
            prompt_parts.append("Structured Data:")
            for ctx in structured_context:
                prompt_parts.append(f"  {ctx}")

        if unstructured_context:
            prompt_parts.append("\nText Documents:")
            for ctx in unstructured_context[:5]:
                prompt_parts.append(f"  - {ctx[:200]}")

        prompt_parts.append(f"\nQuestion: {query}")
        prompt_parts.append("\nProvide a comprehensive answer using both structured and unstructured information.")

        prompt = "\n".join(prompt_parts)

        system_prompt = """You are an assistant that combines information from
multiple sources including structured data and text documents. Synthesize
information accurately and cite sources when relevant."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={
                "structured_sources": len(structured_context),
                "unstructured_sources": len(unstructured_context)
            }
        )


# Example usage
if __name__ == "__main__":
    rag = HybridRAG(use_mock=True)

    # Add unstructured documents
    documents = [
        "The iPhone 15 Pro features a titanium design and A17 Pro chip.",
        "Samsung Galaxy S24 Ultra has a 200MP camera and Snapdragon 8 Gen 3.",
        "Google Pixel 8 Pro excels in computational photography with its Tensor G3 chip.",
        "OnePlus 12 offers fast 100W charging and Hasselblad camera tuning."
    ]
    rag.ingest(documents)

    # Add structured product data
    products = [
        {"name": "iPhone 15 Pro", "brand": "Apple", "price": 999, "storage": "256GB"},
        {"name": "Galaxy S24 Ultra", "brand": "Samsung", "price": 1199, "storage": "512GB"},
        {"name": "Pixel 8 Pro", "brand": "Google", "price": 899, "storage": "256GB"},
        {"name": "OnePlus 12", "brand": "OnePlus", "price": 799, "storage": "256GB"}
    ]
    rag.add_structured_data("products", products)

    # Hybrid query
    question = "Which phone has the best camera under $1000?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Methods used: {result.metadata}")
