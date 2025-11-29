"""
Recursive/Multi-Step RAG Implementation

Performs multiple retrieval-generation loops, enabling advanced
problem-solving and reasoning chains.

Architecture:
1. Query decomposition
2. Sub-query processing
3. Intermediate reasoning
4. Progressive context building
5. Final synthesis
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class ReasoningStep:
    """A single step in the reasoning chain."""
    step_number: int
    query: str
    retrieved_docs: List[Document]
    reasoning: str
    answer: str
    confidence: float = 0.5


@dataclass
class ReasoningChain:
    """Complete chain of reasoning steps."""
    original_query: str
    sub_queries: List[str]
    steps: List[ReasoningStep] = field(default_factory=list)
    final_answer: str = ""
    total_documents_used: int = 0


class RecursiveRAG(BaseRAG):
    """
    Recursive/Multi-Step RAG for complex reasoning.

    Features:
    - Automatic query decomposition
    - Multi-hop retrieval
    - Chain-of-thought reasoning
    - Progressive answer building
    - Adaptive depth control

    Use cases:
    - Complex research questions
    - Multi-part queries
    - Reasoning-heavy tasks
    - Deep knowledge exploration
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        max_steps: int = 5,
        confidence_threshold: float = 0.8,
        use_mock: bool = False
    ):
        super().__init__(
            name="Recursive RAG",
            description="Multi-step retrieval-generation loops"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        self.max_steps = max_steps
        self.confidence_threshold = confidence_threshold

    def _decompose_query(self, query: str) -> List[str]:
        """Decompose a complex query into sub-queries."""
        if self.use_mock:
            # Simple mock decomposition
            if " and " in query.lower():
                parts = query.lower().split(" and ")
                return [p.strip() + "?" for p in parts]
            return [query]

        prompt = f"""Break down this complex question into simpler sub-questions
that can be answered independently.

Complex Question: {query}

Generate 2-4 sub-questions that, when answered, will help answer the main question.
Return each sub-question on a new line, numbered.

Sub-questions:"""

        response = self.llm.generate(prompt)

        # Parse sub-questions
        sub_queries = []
        for line in response.content.split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                # Remove numbering
                clean = line.lstrip("0123456789.-) ").strip()
                if clean and len(clean) > 10:
                    sub_queries.append(clean)

        return sub_queries if sub_queries else [query]

    def _should_continue(
        self,
        chain: ReasoningChain,
        current_answer: str
    ) -> Tuple[bool, float]:
        """Decide if more reasoning steps are needed."""
        if len(chain.steps) >= self.max_steps:
            return False, 0.9

        if self.use_mock:
            return len(chain.steps) < 2, 0.6

        prompt = f"""Evaluate if this answer sufficiently addresses the original question.

Original Question: {chain.original_query}

Current Answer: {current_answer}

Previous reasoning steps: {len(chain.steps)}

Rate confidence (0.0-1.0) that the answer is complete and accurate.
Should we continue gathering more information?

Respond with:
CONFIDENCE: <0.0-1.0>
CONTINUE: <yes/no>
REASON: <brief explanation>"""

        response = self.llm.generate(prompt)

        # Parse response
        confidence = 0.5
        should_continue = True

        for line in response.content.split("\n"):
            line = line.strip().upper()
            if line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line[11:].strip())
                except ValueError:
                    confidence = 0.5
            elif line.startswith("CONTINUE:"):
                should_continue = "YES" in line

        return should_continue and confidence < self.confidence_threshold, confidence

    def _generate_follow_up_query(
        self,
        chain: ReasoningChain,
        current_answer: str
    ) -> Optional[str]:
        """Generate a follow-up query based on current progress."""
        if self.use_mock:
            return f"More details about {chain.original_query}"

        steps_summary = "\n".join([
            f"Step {s.step_number}: {s.query} -> {s.answer[:100]}"
            for s in chain.steps
        ])

        prompt = f"""Based on the reasoning so far, generate a follow-up question
to gather missing information.

Original Question: {chain.original_query}

Progress so far:
{steps_summary}

Current answer: {current_answer}

Generate a specific follow-up question to fill gaps in our knowledge:"""

        response = self.llm.generate(prompt)
        return response.content.strip()

    def _reason_over_documents(
        self,
        query: str,
        documents: List[Document],
        previous_context: str = ""
    ) -> Tuple[str, str]:
        """Generate reasoning and answer for a query given documents."""
        if self.use_mock:
            reasoning = f"[Reasoning about: {query}]"
            answer = f"[Answer based on {len(documents)} documents]"
            return reasoning, answer

        context_str = "\n".join(f"- {doc.content[:200]}" for doc in documents)

        prompt = f"""Answer this question using the provided information.

{f'Previous context: {previous_context}' if previous_context else ''}

Question: {query}

Information:
{context_str}

First, reason through the information step by step.
Then provide a clear answer.

REASONING:
<your step-by-step reasoning>

ANSWER:
<your answer>"""

        response = self.llm.generate(prompt)
        content = response.content

        # Parse reasoning and answer
        reasoning = ""
        answer = ""

        if "REASONING:" in content and "ANSWER:" in content:
            parts = content.split("ANSWER:")
            reasoning = parts[0].replace("REASONING:", "").strip()
            answer = parts[1].strip() if len(parts) > 1 else ""
        else:
            answer = content

        return reasoning, answer

    def _synthesize_final_answer(self, chain: ReasoningChain) -> str:
        """Synthesize final answer from all reasoning steps."""
        if self.use_mock:
            return f"[Final synthesized answer for: {chain.original_query}]"

        steps_summary = "\n".join([
            f"Sub-question {s.step_number}: {s.query}\n"
            f"Reasoning: {s.reasoning[:200]}\n"
            f"Finding: {s.answer[:200]}\n"
            for s in chain.steps
        ])

        prompt = f"""Synthesize a comprehensive final answer from the reasoning steps.

Original Question: {chain.original_query}

Reasoning Steps:
{steps_summary}

Provide a clear, comprehensive final answer that synthesizes all the findings:"""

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
        """Standard retrieval."""
        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, top_k)

        return RetrievalResult(
            documents=[doc for doc, _ in results],
            scores=[score for _, score in results]
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Simple generation (used internally)."""
        reasoning, answer = self._reason_over_documents(query, context)

        return GenerationResult(
            response=answer,
            sources=context,
            metadata={"reasoning": reasoning}
        )

    def recursive_query(
        self,
        question: str,
        top_k: int = 5
    ) -> Tuple[str, ReasoningChain]:
        """
        Execute recursive retrieval and reasoning.

        Args:
            question: The complex question to answer
            top_k: Documents per retrieval step

        Returns:
            Tuple of (final_answer, reasoning_chain)
        """
        # Initialize chain
        chain = ReasoningChain(original_query=question, sub_queries=[])

        # Decompose query
        sub_queries = self._decompose_query(question)
        chain.sub_queries = sub_queries

        # Process each sub-query
        accumulated_context = ""

        for i, sub_query in enumerate(sub_queries):
            # Retrieve for sub-query
            retrieval = self.retrieve(sub_query, top_k)

            # Reason over documents
            reasoning, answer = self._reason_over_documents(
                sub_query,
                retrieval.documents,
                accumulated_context
            )

            step = ReasoningStep(
                step_number=i + 1,
                query=sub_query,
                retrieved_docs=retrieval.documents,
                reasoning=reasoning,
                answer=answer
            )
            chain.steps.append(step)
            chain.total_documents_used += len(retrieval.documents)

            accumulated_context += f"\n{answer}"

            # Check if we should continue
            should_continue, confidence = self._should_continue(chain, accumulated_context)
            step.confidence = confidence

            if not should_continue:
                break

        # Generate follow-up queries if needed
        while len(chain.steps) < self.max_steps:
            should_continue, _ = self._should_continue(chain, accumulated_context)
            if not should_continue:
                break

            follow_up = self._generate_follow_up_query(chain, accumulated_context)
            if not follow_up:
                break

            retrieval = self.retrieve(follow_up, top_k)
            reasoning, answer = self._reason_over_documents(
                follow_up,
                retrieval.documents,
                accumulated_context
            )

            step = ReasoningStep(
                step_number=len(chain.steps) + 1,
                query=follow_up,
                retrieved_docs=retrieval.documents,
                reasoning=reasoning,
                answer=answer
            )
            chain.steps.append(step)
            chain.total_documents_used += len(retrieval.documents)
            accumulated_context += f"\n{answer}"

        # Synthesize final answer
        chain.final_answer = self._synthesize_final_answer(chain)

        return chain.final_answer, chain

    def query(self, question: str, top_k: int = 5) -> GenerationResult:
        """Standard query interface using recursive approach."""
        answer, chain = self.recursive_query(question, top_k)

        # Collect all source documents
        all_sources = []
        for step in chain.steps:
            all_sources.extend(step.retrieved_docs)

        return GenerationResult(
            response=answer,
            sources=all_sources[:10],  # Limit sources
            metadata={
                "reasoning_steps": len(chain.steps),
                "sub_queries": chain.sub_queries,
                "total_documents": chain.total_documents_used
            }
        )


# Example usage
if __name__ == "__main__":
    rag = RecursiveRAG(use_mock=True, max_steps=3)

    # Add knowledge base
    documents = [
        "The French Revolution began in 1789 with the storming of the Bastille.",
        "Napoleon Bonaparte rose to power after the French Revolution, becoming Emperor in 1804.",
        "The Industrial Revolution started in Britain in the late 18th century.",
        "The American Revolution (1775-1783) influenced the French Revolution.",
        "The Enlightenment provided philosophical foundations for both revolutions.",
        "Steam power was a key technology of the Industrial Revolution.",
        "The French Revolution led to significant social and political changes across Europe."
    ]
    rag.ingest(documents)

    # Complex multi-part question
    question = "How did the Enlightenment influence both the French and American Revolutions, and what were the lasting effects?"
    print(f"\nComplex Question: {question}\n")

    answer, chain = rag.recursive_query(question)

    print(f"Sub-queries identified: {chain.sub_queries}\n")
    print("Reasoning Steps:")
    for step in chain.steps:
        print(f"  Step {step.step_number}: {step.query}")
        print(f"    -> {step.answer[:100]}...\n")

    print(f"Final Answer: {chain.final_answer}")
    print(f"\nTotal documents used: {chain.total_documents_used}")
