"""
HyDE RAG Implementation (Hypothetical Document Embeddings)

Generates hypothetical documents to guide retrieval, excellent for
complex or niche query contexts.

Architecture:
1. Query analysis
2. Hypothetical document generation
3. Multi-embedding retrieval
4. Result fusion
5. Enhanced generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
import numpy as np
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class HypotheticalDocument:
    """A generated hypothetical document."""
    content: str
    embedding: List[float] = None
    generation_prompt: str = ""


class HyDERAG(BaseRAG):
    """
    HyDE RAG using hypothetical document embeddings.

    Features:
    - Generates hypothetical answers before retrieval
    - Uses hypothetical embeddings for better semantic matching
    - Handles complex and abstract queries
    - Multiple hypothesis generation for robustness

    Use cases:
    - Complex question answering
    - Abstract concept search
    - Niche domain queries
    - Zero-shot retrieval improvement
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        num_hypotheses: int = 3,
        use_query_embedding: bool = True,
        use_mock: bool = False
    ):
        super().__init__(
            name="HyDE RAG",
            description="Hypothetical document embeddings for retrieval"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        self.num_hypotheses = num_hypotheses
        self.use_query_embedding = use_query_embedding

    def _generate_hypothetical_document(
        self,
        query: str,
        style: str = "informative"
    ) -> HypotheticalDocument:
        """
        Generate a hypothetical document that would answer the query.

        Args:
            query: The user's query
            style: Style of document (informative, technical, conversational)
        """
        if self.use_mock:
            content = f"[Hypothetical document answering: {query}]"
            return HypotheticalDocument(
                content=content,
                generation_prompt=f"Generated for: {query}"
            )

        prompts = {
            "informative": f"""Write a detailed, informative passage that would
perfectly answer this question. Write as if you're creating an ideal source document.

Question: {query}

Passage:""",

            "technical": f"""Write a technical document section that would contain
the information needed to answer this question. Use precise terminology.

Question: {query}

Technical passage:""",

            "conversational": f"""Write an explanation that would naturally answer
this question, as if explaining to a colleague.

Question: {query}

Explanation:"""
        }

        prompt = prompts.get(style, prompts["informative"])
        response = self.llm.generate(prompt)

        return HypotheticalDocument(
            content=response.content,
            generation_prompt=prompt
        )

    def _generate_multiple_hypotheses(self, query: str) -> List[HypotheticalDocument]:
        """Generate multiple diverse hypothetical documents."""
        styles = ["informative", "technical", "conversational"]
        hypotheses = []

        for i in range(self.num_hypotheses):
            style = styles[i % len(styles)]
            hypo = self._generate_hypothetical_document(query, style)
            hypo.embedding = self.embedder.embed(hypo.content)
            hypotheses.append(hypo)

        return hypotheses

    def _fuse_embeddings(
        self,
        embeddings: List[List[float]],
        weights: Optional[List[float]] = None
    ) -> List[float]:
        """Fuse multiple embeddings into one."""
        if weights is None:
            weights = [1.0 / len(embeddings)] * len(embeddings)

        fused = np.zeros(len(embeddings[0]))
        for emb, weight in zip(embeddings, weights):
            fused += np.array(emb) * weight

        # Normalize
        norm = np.linalg.norm(fused)
        if norm > 0:
            fused = fused / norm

        return fused.tolist()

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents."""
        if metadata is None:
            metadata = [{} for _ in documents]

        embeddings = self.embedder.embed_batch(documents)
        docs = [
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]
        self.vector_store.add(embeddings, docs)
        self.documents.extend(docs)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_hyde: bool = True
    ) -> RetrievalResult:
        """
        Retrieve using HyDE or standard approach.

        Args:
            query: Search query
            top_k: Number of results
            use_hyde: Whether to use hypothetical document embeddings
        """
        if not use_hyde:
            # Standard retrieval
            query_embedding = self.embedder.embed(query)
            results = self.vector_store.search(query_embedding, top_k)
            return RetrievalResult(
                documents=[doc for doc, _ in results],
                scores=[score for _, score in results],
                metadata={"method": "standard"}
            )

        # Generate hypothetical documents
        hypotheses = self._generate_multiple_hypotheses(query)

        # Collect all embeddings to use
        all_embeddings = [h.embedding for h in hypotheses]

        # Optionally include original query embedding
        if self.use_query_embedding:
            query_embedding = self.embedder.embed(query)
            all_embeddings.append(query_embedding)

        # Fuse embeddings
        fused_embedding = self._fuse_embeddings(all_embeddings)

        # Search with fused embedding
        results = self.vector_store.search(fused_embedding, top_k)

        return RetrievalResult(
            documents=[doc for doc, _ in results],
            scores=[score for _, score in results],
            metadata={
                "method": "hyde",
                "num_hypotheses": len(hypotheses),
                "hypotheses_preview": [h.content[:100] for h in hypotheses]
            }
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response from retrieved context."""
        context_str = "\n".join(f"- {doc.content[:300]}" for doc in context)

        prompt = f"""Based on the following retrieved information, answer the question.

Retrieved Context:
{context_str}

Question: {query}

Provide a comprehensive, accurate answer based on the context:"""

        system_prompt = """You are a knowledgeable assistant. Answer questions
based on the provided context. Be accurate and cite relevant information."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context
        )

    def compare_retrieval_methods(
        self,
        query: str,
        top_k: int = 5
    ) -> Dict[str, RetrievalResult]:
        """
        Compare standard vs HyDE retrieval.

        Useful for evaluating HyDE effectiveness.
        """
        standard_result = self.retrieve(query, top_k, use_hyde=False)
        hyde_result = self.retrieve(query, top_k, use_hyde=True)

        return {
            "standard": standard_result,
            "hyde": hyde_result
        }


# Example usage
if __name__ == "__main__":
    rag = HyDERAG(use_mock=True, num_hypotheses=2)

    # Add knowledge about abstract concepts
    documents = [
        "Quantum entanglement is a phenomenon where two particles become correlated such that the quantum state of each particle cannot be described independently.",
        "In machine learning, gradient descent is an optimization algorithm that iteratively adjusts parameters to minimize a loss function.",
        "The butterfly effect in chaos theory suggests that small changes in initial conditions can lead to vastly different outcomes.",
        "Cognitive load theory explains how the brain processes and stores information, with implications for instructional design.",
        "Network effects occur when a product or service becomes more valuable as more people use it."
    ]
    rag.ingest(documents)

    # Query with abstract/complex question
    question = "How do small changes lead to big outcomes?"
    print(f"\nQuestion: {question}\n")

    # Compare methods
    comparison = rag.compare_retrieval_methods(question)

    print("Standard Retrieval Results:")
    for doc in comparison["standard"].documents[:2]:
        print(f"  - {doc.content[:100]}...")

    print("\nHyDE Retrieval Results:")
    for doc in comparison["hyde"].documents[:2]:
        print(f"  - {doc.content[:100]}...")

    # Generate answer using HyDE
    result = rag.query(question)
    print(f"\nFinal Answer: {result.response}")
