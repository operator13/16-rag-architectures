"""
Self-RAG Implementation

Introduces self-reflection to refine its own answers, enabling AI models
to fact-check and improve reasoning autonomously.

Architecture:
1. Initial retrieval and generation
2. Self-critique evaluation
3. Relevance assessment
4. Factual grounding check
5. Iterative refinement
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


class RetrievalDecision(Enum):
    """Whether retrieval is needed."""
    RETRIEVE = "retrieve"
    NO_RETRIEVE = "no_retrieve"


class RelevanceScore(Enum):
    """Relevance of retrieved documents."""
    RELEVANT = "relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    IRRELEVANT = "irrelevant"


class SupportScore(Enum):
    """How well the response is supported by evidence."""
    FULLY_SUPPORTED = "fully_supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    NOT_SUPPORTED = "not_supported"


class UsefulnessScore(Enum):
    """Overall usefulness of the response."""
    USEFUL = "useful"
    SOMEWHAT_USEFUL = "somewhat_useful"
    NOT_USEFUL = "not_useful"


@dataclass
class CritiqueResult:
    """Result of self-critique."""
    relevance: RelevanceScore
    support: SupportScore
    usefulness: UsefulnessScore
    critique_text: str
    suggestions: List[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class RefinementStep:
    """A step in the refinement process."""
    iteration: int
    response: str
    critique: CritiqueResult
    improved: bool


class SelfRAG(BaseRAG):
    """
    Self-RAG with autonomous self-reflection.

    Features:
    - Adaptive retrieval decisions
    - Self-critique of responses
    - Factual grounding verification
    - Iterative refinement
    - Confidence calibration

    Use cases:
    - High-stakes question answering
    - Fact-checking systems
    - Research assistants
    - Educational tutoring
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        max_refinements: int = 3,
        confidence_threshold: float = 0.7,
        use_mock: bool = False
    ):
        super().__init__(
            name="Self-RAG",
            description="Self-reflection for answer refinement"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        self.max_refinements = max_refinements
        self.confidence_threshold = confidence_threshold

    def _decide_retrieval(self, query: str) -> RetrievalDecision:
        """Decide whether retrieval is needed for this query."""
        if self.use_mock:
            # Mock: always retrieve for demonstration
            return RetrievalDecision.RETRIEVE

        prompt = f"""Determine if external retrieval is needed to answer this query.

Query: {query}

Consider:
- Is this a factual question requiring specific information?
- Can this be answered with general knowledge?
- Is accuracy critical?

Respond with either RETRIEVE or NO_RETRIEVE:"""

        response = self.llm.generate(prompt)
        content = response.content.strip().upper()

        if "NO_RETRIEVE" in content:
            return RetrievalDecision.NO_RETRIEVE
        return RetrievalDecision.RETRIEVE

    def _assess_relevance(
        self,
        query: str,
        documents: List[Document]
    ) -> List[Tuple[Document, RelevanceScore]]:
        """Assess relevance of retrieved documents."""
        if self.use_mock:
            return [(doc, RelevanceScore.RELEVANT) for doc in documents]

        assessed = []
        for doc in documents:
            prompt = f"""Rate the relevance of this document to the query.

Query: {query}
Document: {doc.content[:500]}

Respond with one of: RELEVANT, PARTIALLY_RELEVANT, IRRELEVANT"""

            response = self.llm.generate(prompt)
            content = response.content.strip().upper()

            if "IRRELEVANT" in content:
                score = RelevanceScore.IRRELEVANT
            elif "PARTIALLY" in content:
                score = RelevanceScore.PARTIALLY_RELEVANT
            else:
                score = RelevanceScore.RELEVANT

            assessed.append((doc, score))

        return assessed

    def _critique_response(
        self,
        query: str,
        response: str,
        context: List[Document]
    ) -> CritiqueResult:
        """Self-critique the generated response."""
        if self.use_mock:
            return CritiqueResult(
                relevance=RelevanceScore.RELEVANT,
                support=SupportScore.PARTIALLY_SUPPORTED,
                usefulness=UsefulnessScore.USEFUL,
                critique_text="[Mock critique]",
                suggestions=["Consider adding more detail"],
                confidence=0.75
            )

        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        prompt = f"""Critique this response for quality and accuracy.

Query: {query}

Response: {response}

Supporting Context:
{context_str}

Evaluate:
1. RELEVANCE: Is the response relevant to the query? (RELEVANT/PARTIALLY_RELEVANT/IRRELEVANT)
2. SUPPORT: Is the response supported by the context? (FULLY_SUPPORTED/PARTIALLY_SUPPORTED/NOT_SUPPORTED)
3. USEFULNESS: Is the response useful? (USEFUL/SOMEWHAT_USEFUL/NOT_USEFUL)
4. CONFIDENCE: Rate confidence 0.0-1.0
5. SUGGESTIONS: What improvements could be made?

Format your response as:
RELEVANCE: <score>
SUPPORT: <score>
USEFULNESS: <score>
CONFIDENCE: <score>
CRITIQUE: <your critique>
SUGGESTIONS: <improvement suggestions>"""

        critique_response = self.llm.generate(prompt)
        content = critique_response.content

        # Parse critique (simplified parsing)
        relevance = RelevanceScore.RELEVANT
        support = SupportScore.PARTIALLY_SUPPORTED
        usefulness = UsefulnessScore.USEFUL
        confidence = 0.5
        suggestions = []

        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("RELEVANCE:"):
                val = line[10:].strip().upper()
                if "IRRELEVANT" in val:
                    relevance = RelevanceScore.IRRELEVANT
                elif "PARTIALLY" in val:
                    relevance = RelevanceScore.PARTIALLY_RELEVANT

            elif line.startswith("SUPPORT:"):
                val = line[8:].strip().upper()
                if "NOT_" in val or "NOT " in val:
                    support = SupportScore.NOT_SUPPORTED
                elif "PARTIALLY" in val:
                    support = SupportScore.PARTIALLY_SUPPORTED
                else:
                    support = SupportScore.FULLY_SUPPORTED

            elif line.startswith("USEFULNESS:"):
                val = line[11:].strip().upper()
                if "NOT" in val:
                    usefulness = UsefulnessScore.NOT_USEFUL
                elif "SOMEWHAT" in val:
                    usefulness = UsefulnessScore.SOMEWHAT_USEFUL

            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line[11:].strip())
                except ValueError:
                    confidence = 0.5

            elif line.startswith("SUGGESTIONS:"):
                suggestions.append(line[12:].strip())

        return CritiqueResult(
            relevance=relevance,
            support=support,
            usefulness=usefulness,
            critique_text=content,
            suggestions=suggestions,
            confidence=confidence
        )

    def _refine_response(
        self,
        query: str,
        original_response: str,
        critique: CritiqueResult,
        context: List[Document]
    ) -> str:
        """Refine the response based on critique."""
        if self.use_mock:
            return f"{original_response} [Refined based on feedback]"

        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        prompt = f"""Improve this response based on the critique.

Query: {query}

Original Response: {original_response}

Critique: {critique.critique_text}

Suggestions: {', '.join(critique.suggestions)}

Context:
{context_str}

Provide an improved response that addresses the critique:"""

        response = self.llm.generate(prompt)
        return response.content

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

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve with relevance assessment."""
        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, top_k * 2)

        # Assess relevance
        assessed = self._assess_relevance(query, [doc for doc, _ in results])

        # Filter and re-rank by relevance
        relevant_docs = []
        scores = []
        for (doc, orig_score), (_, relevance) in zip(results, assessed):
            if relevance != RelevanceScore.IRRELEVANT:
                relevance_boost = 1.0 if relevance == RelevanceScore.RELEVANT else 0.7
                relevant_docs.append(doc)
                scores.append(orig_score * relevance_boost)

        return RetrievalResult(
            documents=relevant_docs[:top_k],
            scores=scores[:top_k],
            metadata={"relevance_filtered": True}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate with self-reflection and refinement."""
        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        # Initial generation
        prompt = f"""Answer based on the following context:

{context_str}

Question: {query}

Provide a comprehensive, accurate answer:"""

        response = self.llm.generate(prompt)
        current_response = response.content

        # Self-critique and refine loop
        refinement_history: List[RefinementStep] = []

        for iteration in range(self.max_refinements):
            critique = self._critique_response(query, current_response, context)

            step = RefinementStep(
                iteration=iteration,
                response=current_response,
                critique=critique,
                improved=False
            )
            refinement_history.append(step)

            # Check if good enough
            if (critique.confidence >= self.confidence_threshold and
                critique.support != SupportScore.NOT_SUPPORTED and
                critique.usefulness == UsefulnessScore.USEFUL):
                break

            # Refine
            refined = self._refine_response(query, current_response, critique, context)
            if refined != current_response:
                current_response = refined
                step.improved = True
            else:
                break

        return GenerationResult(
            response=current_response,
            sources=context,
            metadata={
                "refinement_iterations": len(refinement_history),
                "final_confidence": refinement_history[-1].critique.confidence if refinement_history else 0,
                "self_critiqued": True
            }
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        adaptive_retrieval: bool = True
    ) -> GenerationResult:
        """
        Full Self-RAG pipeline with adaptive retrieval.

        Args:
            question: The query
            top_k: Number of documents to retrieve
            adaptive_retrieval: Whether to decide if retrieval is needed
        """
        # Decide if retrieval is needed
        if adaptive_retrieval:
            decision = self._decide_retrieval(question)
        else:
            decision = RetrievalDecision.RETRIEVE

        if decision == RetrievalDecision.RETRIEVE:
            retrieval_result = self.retrieve(question, top_k)
            context = retrieval_result.documents
        else:
            context = []

        return self.generate(question, context)


# Example usage
if __name__ == "__main__":
    rag = SelfRAG(use_mock=True)

    # Add knowledge
    documents = [
        "The speed of light in a vacuum is approximately 299,792,458 meters per second.",
        "Albert Einstein developed the theory of special relativity in 1905.",
        "E=mc² shows the relationship between energy (E), mass (m), and the speed of light (c).",
        "Nothing can travel faster than the speed of light according to special relativity."
    ]
    rag.ingest(documents)

    # Query with self-reflection
    question = "What is the speed of light and why is it important?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Refinement iterations: {result.metadata['refinement_iterations']}")
    print(f"Final confidence: {result.metadata['final_confidence']}")
