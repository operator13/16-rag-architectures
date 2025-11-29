"""
Standard RAG Implementation

The foundation of all RAG systems - combines retrieval and generation for
question answering and knowledge synthesis.

Architecture:
1. Document ingestion with chunking
2. Embedding generation
3. Vector storage
4. Semantic similarity retrieval
5. Context-augmented generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient, create_rag_prompt


class StandardRAG(BaseRAG):
    """
    Standard RAG implementation.

    This is the classic RAG architecture that serves as the foundation
    for more advanced variants. It implements:

    - Document chunking and embedding
    - Dense vector retrieval
    - Context-augmented generation

    Use cases:
    - Question answering over documents
    - Knowledge base queries
    - Document summarization
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        use_mock: bool = False
    ):
        super().__init__(
            name="Standard RAG",
            description="Foundation RAG combining retrieval and generation"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(
            model_name=embedding_model,
            backend=backend
        )
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(
            provider=provider,
            model=llm_model
        )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)

                if break_point > self.chunk_size // 2:
                    chunk = text[start:start + break_point + 1]
                    end = start + break_point + 1

            chunks.append(chunk.strip())
            start = end - self.chunk_overlap

        return [c for c in chunks if c]  # Remove empty chunks

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """
        Ingest documents into the knowledge base.

        Documents are chunked, embedded, and stored in the vector store.

        Args:
            documents: List of document strings
            metadata: Optional metadata for each document
        """
        if metadata is None:
            metadata = [{} for _ in documents]

        all_chunks = []
        all_metadata = []

        for doc, meta in zip(documents, metadata):
            chunks = self._chunk_text(doc)
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_meta = {**meta, "chunk_index": i, "total_chunks": len(chunks)}
                all_metadata.append(chunk_meta)

        # Generate embeddings
        embeddings = self.embedder.embed_batch(all_chunks)

        # Create Document objects
        docs = [
            Document(content=chunk, metadata=meta)
            for chunk, meta in zip(all_chunks, all_metadata)
        ]

        # Store in vector store
        self.vector_store.add(embeddings, docs)
        self.documents.extend(docs)

        print(f"Ingested {len(documents)} documents as {len(all_chunks)} chunks")

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """
        Retrieve relevant document chunks for a query.

        Uses dense vector similarity search.

        Args:
            query: Search query
            top_k: Number of chunks to retrieve

        Returns:
            RetrievalResult with relevant chunks and scores
        """
        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, top_k)

        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]

        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={"query": query, "top_k": top_k}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """
        Generate a response using retrieved context.

        Args:
            query: User's question
            context: Retrieved documents

        Returns:
            GenerationResult with answer and sources
        """
        context_texts = [doc.content for doc in context]
        prompt = create_rag_prompt(query, context_texts)

        system_prompt = """You are a helpful assistant that answers questions based on
the provided context. If the context doesn't contain enough information to answer
the question, say so. Always cite which parts of the context support your answer."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"model": self.llm.model, "usage": response.usage}
        )


# Example usage and demonstration
if __name__ == "__main__":
    # Create RAG instance (using mock for demo)
    rag = StandardRAG(use_mock=True)

    # Sample documents about AI
    documents = [
        """Artificial Intelligence (AI) is the simulation of human intelligence
        processes by machines, especially computer systems. These processes include
        learning, reasoning, and self-correction. AI can be categorized as narrow AI
        (designed for specific tasks) or general AI (hypothetical human-level intelligence).""",

        """Machine Learning is a subset of AI that enables systems to learn and improve
        from experience without being explicitly programmed. It focuses on developing
        algorithms that can access data and use it to learn for themselves. Deep learning
        is a subset of machine learning using neural networks with many layers.""",

        """Natural Language Processing (NLP) is a branch of AI that helps computers
        understand, interpret and manipulate human language. NLP draws from many
        disciplines including linguistics and computer science. Applications include
        translation, sentiment analysis, and chatbots.""",

        """Retrieval-Augmented Generation (RAG) combines information retrieval with
        text generation. It retrieves relevant documents from a knowledge base and
        uses them to generate more accurate, grounded responses. This helps reduce
        hallucinations and keeps AI responses factual."""
    ]

    # Ingest documents
    rag.ingest(documents, metadata=[
        {"source": "AI Overview"},
        {"source": "ML Guide"},
        {"source": "NLP Introduction"},
        {"source": "RAG Explanation"}
    ])

    # Query the system
    question = "What is RAG and how does it help with AI accuracy?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question, top_k=3)
    print(f"Answer: {result.response}\n")
    print("Sources used:")
    for doc in result.sources:
        print(f"  - {doc.metadata.get('source', 'Unknown')}: {doc.content[:100]}...")
