"""
ODQA RAG Implementation (Open-Domain Question Answering)

Handles large, diverse datasets - ideal for search engines
and intelligent virtual assistants.

Architecture:
1. Large-scale document processing
2. Two-stage retrieval (sparse + dense)
3. Passage ranking
4. Answer extraction
5. Confidence scoring
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel, SparseEmbedding
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class Passage:
    """A passage from a document."""
    content: str
    document_id: str
    passage_index: int
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    """An extracted answer with confidence."""
    text: str
    confidence: float
    source_passage: Passage
    evidence: str = ""


class PassageRetriever:
    """Two-stage passage retrieval for ODQA."""

    def __init__(
        self,
        dense_embedder: EmbeddingModel,
        use_sparse: bool = True
    ):
        self.dense_embedder = dense_embedder
        self.dense_store = VectorStore(dimension=dense_embedder.dimension)
        self.use_sparse = use_sparse
        self.passages: List[Passage] = []

        if use_sparse:
            self.sparse_embedder = SparseEmbedding(method="tfidf")
            self._sparse_fitted = False

    def add_passages(self, passages: List[Passage]):
        """Add passages to the retriever."""
        self.passages.extend(passages)

        # Dense embeddings
        contents = [p.content for p in passages]
        dense_embeddings = self.dense_embedder.embed_batch(contents)

        docs = [
            Document(content=p.content, metadata={"passage_idx": i + len(self.passages) - len(passages)})
            for i, p in enumerate(passages)
        ]
        self.dense_store.add(dense_embeddings, docs)

        # Sparse embeddings
        if self.use_sparse:
            all_contents = [p.content for p in self.passages]
            self.sparse_embedder.fit(all_contents)
            self._sparse_fitted = True

    def retrieve(self, query: str, top_k: int = 20) -> List[Passage]:
        """
        Two-stage retrieval:
        1. Initial retrieval with sparse/dense
        2. Re-ranking with cross-encoder (simplified)
        """
        # Dense retrieval
        query_embedding = self.dense_embedder.embed(query)
        dense_results = self.dense_store.search(query_embedding, top_k * 2)

        # Collect passage indices
        retrieved_indices = set()
        passage_scores: Dict[int, float] = {}

        for doc, score in dense_results:
            idx = doc.metadata.get("passage_idx")
            if idx is not None:
                retrieved_indices.add(idx)
                passage_scores[idx] = passage_scores.get(idx, 0) + score

        # Sparse retrieval (if enabled)
        if self.use_sparse and self._sparse_fitted:
            # Simple keyword overlap scoring
            query_words = set(query.lower().split())
            for idx, passage in enumerate(self.passages):
                passage_words = set(passage.content.lower().split())
                overlap = len(query_words & passage_words) / max(len(query_words), 1)
                if overlap > 0.1:
                    retrieved_indices.add(idx)
                    passage_scores[idx] = passage_scores.get(idx, 0) + overlap * 0.5

        # Sort by combined score
        sorted_indices = sorted(
            passage_scores.keys(),
            key=lambda x: passage_scores[x],
            reverse=True
        )

        # Return top passages
        results = []
        for idx in sorted_indices[:top_k]:
            passage = self.passages[idx]
            passage.score = passage_scores[idx]
            results.append(passage)

        return results


class ODQARAG(BaseRAG):
    """
    Open-Domain Question Answering RAG.

    Features:
    - Large-scale document handling
    - Two-stage retrieval (sparse + dense)
    - Passage-level granularity
    - Answer extraction with confidence

    Use cases:
    - Search engines
    - Virtual assistants
    - Knowledge base Q&A
    - Enterprise search
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        passage_size: int = 300,
        passage_overlap: int = 50,
        use_mock: bool = False
    ):
        super().__init__(
            name="ODQA RAG",
            description="Open-domain question answering at scale"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        self.passage_size = passage_size
        self.passage_overlap = passage_overlap

        self.retriever = PassageRetriever(self.embedder, use_sparse=True)
        self._doc_counter = 0

    def _split_into_passages(
        self,
        document: str,
        document_id: str,
        metadata: Dict
    ) -> List[Passage]:
        """Split a document into passages."""
        passages = []
        start = 0
        index = 0

        while start < len(document):
            end = start + self.passage_size

            # Try to break at sentence boundary
            if end < len(document):
                for char in ['.', '!', '?', '\n']:
                    last_break = document[start:end].rfind(char)
                    if last_break > self.passage_size // 2:
                        end = start + last_break + 1
                        break

            passage_text = document[start:end].strip()
            if passage_text:
                passages.append(Passage(
                    content=passage_text,
                    document_id=document_id,
                    passage_index=index,
                    metadata=metadata
                ))
                index += 1

            start = end - self.passage_overlap

        return passages

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents and split into passages."""
        if metadata is None:
            metadata = [{} for _ in documents]

        all_passages = []

        for doc, meta in zip(documents, metadata):
            self._doc_counter += 1
            doc_id = f"doc_{self._doc_counter}"

            passages = self._split_into_passages(doc, doc_id, meta)
            all_passages.extend(passages)

        self.retriever.add_passages(all_passages)
        print(f"Ingested {len(documents)} documents as {len(all_passages)} passages")

    def retrieve(self, query: str, top_k: int = 10) -> RetrievalResult:
        """Retrieve relevant passages."""
        passages = self.retriever.retrieve(query, top_k)

        documents = [
            Document(
                content=p.content,
                metadata={
                    "document_id": p.document_id,
                    "passage_index": p.passage_index,
                    **p.metadata
                }
            )
            for p in passages
        ]
        scores = [p.score for p in passages]

        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={"total_passages": len(self.retriever.passages)}
        )

    def _extract_answer(
        self,
        query: str,
        passage: Passage
    ) -> Optional[Answer]:
        """Extract a specific answer from a passage."""
        if self.use_mock:
            return Answer(
                text=f"[Answer from passage {passage.passage_index}]",
                confidence=passage.score,
                source_passage=passage,
                evidence=passage.content[:100]
            )

        prompt = f"""Extract the specific answer to this question from the passage.

Question: {query}

Passage: {passage.content}

If the passage contains the answer, respond with:
ANSWER: <the extracted answer>
CONFIDENCE: <0.0 to 1.0>

If no answer is found, respond with:
ANSWER: NOT_FOUND
CONFIDENCE: 0.0"""

        response = self.llm.generate(prompt)

        # Parse response
        lines = response.content.strip().split('\n')
        answer_text = None
        confidence = 0.0

        for line in lines:
            if line.startswith("ANSWER:"):
                answer_text = line[7:].strip()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line[11:].strip())
                except ValueError:
                    confidence = 0.0

        if answer_text and answer_text != "NOT_FOUND":
            return Answer(
                text=answer_text,
                confidence=confidence * passage.score,
                source_passage=passage,
                evidence=passage.content[:200]
            )

        return None

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate comprehensive answer from passages."""
        # Format context
        context_parts = []
        for i, doc in enumerate(context[:5]):
            context_parts.append(f"[{i+1}] {doc.content}")

        context_str = "\n\n".join(context_parts)

        prompt = f"""Based on the following passages, provide a comprehensive answer.

Passages:
{context_str}

Question: {query}

Instructions:
1. Synthesize information from multiple passages if relevant
2. Cite passage numbers [1], [2], etc. when using information
3. If the passages don't contain the answer, say so
4. Be concise but thorough"""

        system_prompt = """You are an expert question-answering system. Provide
accurate, well-sourced answers based on the given passages. Always cite your sources."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"passages_used": len(context)}
        )

    def answer_question(
        self,
        question: str,
        top_k_passages: int = 10,
        extract_answers: bool = True
    ) -> Dict[str, Any]:
        """
        Full ODQA pipeline with answer extraction.

        Returns both extracted answers and generated response.
        """
        # Retrieve passages
        retrieval_result = self.retrieve(question, top_k_passages)
        passages = [
            Passage(
                content=doc.content,
                document_id=doc.metadata.get("document_id", ""),
                passage_index=doc.metadata.get("passage_index", 0),
                score=score,
                metadata=doc.metadata
            )
            for doc, score in zip(retrieval_result.documents, retrieval_result.scores)
        ]

        result = {
            "question": question,
            "passages_retrieved": len(passages)
        }

        # Extract answers from top passages
        if extract_answers:
            answers = []
            for passage in passages[:3]:  # Top 3 for extraction
                answer = self._extract_answer(question, passage)
                if answer:
                    answers.append({
                        "text": answer.text,
                        "confidence": answer.confidence,
                        "evidence": answer.evidence
                    })

            result["extracted_answers"] = answers

        # Generate comprehensive response
        generation_result = self.generate(question, retrieval_result.documents)
        result["generated_answer"] = generation_result.response

        return result


# Example usage
if __name__ == "__main__":
    rag = ODQARAG(use_mock=True)

    # Sample knowledge base
    documents = [
        """The Great Wall of China is a series of fortifications made of stone, brick,
        tamped earth, and other materials. It was built along the historical northern
        borders of China to protect against various nomadic groups. The wall spans
        approximately 13,171 miles (21,196 kilometers).""",

        """The Pyramids of Giza are ancient pyramid structures located in Egypt.
        The Great Pyramid of Giza is the oldest and largest of the three pyramids.
        It was built as a tomb for the Pharaoh Khufu around 2560 BCE.""",

        """Machu Picchu is a 15th-century Inca citadel situated in Peru. It is
        located 2,430 meters (7,970 ft) above sea level. The site was built as
        an estate for the Inca emperor Pachacuti around 1450 CE.""",

        """The Colosseum in Rome, Italy, is an ancient amphitheater built of
        concrete and sand. It is the largest amphitheater ever built, with a
        capacity of 50,000 to 80,000 spectators. Construction began in 72 CE."""
    ]

    rag.ingest(documents, metadata=[
        {"source": "World Wonders", "topic": "China"},
        {"source": "World Wonders", "topic": "Egypt"},
        {"source": "World Wonders", "topic": "Peru"},
        {"source": "World Wonders", "topic": "Italy"}
    ])

    # Ask questions
    questions = [
        "How long is the Great Wall of China?",
        "When was the Colosseum built?"
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        result = rag.answer_question(question)

        if result.get("extracted_answers"):
            print(f"Extracted Answer: {result['extracted_answers'][0]['text']}")

        print(f"Generated Answer: {result['generated_answer'][:200]}...")
