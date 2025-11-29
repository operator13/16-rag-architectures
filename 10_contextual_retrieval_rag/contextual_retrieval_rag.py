"""
Contextual Retrieval RAG Implementation

Maintains session-level awareness, great for conversational AI
and customer support chatbots.

Architecture:
1. Conversation state tracking
2. Query rewriting with context
3. Context-aware retrieval
4. Coherent response generation
5. Follow-up handling
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from collections import deque
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient, Message


@dataclass
class ConversationTurn:
    """A single turn in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: float = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationState:
    """State of an ongoing conversation."""
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    current_topic: str = ""
    entities_mentioned: List[str] = field(default_factory=list)
    context_window: int = 5


class QueryRewriter:
    """Rewrites queries to include conversational context."""

    def __init__(self, llm: LLMClient, use_mock: bool = False):
        self.llm = llm
        self.use_mock = use_mock

    def rewrite(
        self,
        query: str,
        conversation_history: List[ConversationTurn]
    ) -> str:
        """
        Rewrite a query to be self-contained using conversation history.

        Handles pronouns, references, and implicit context.
        """
        if not conversation_history:
            return query

        if self.use_mock:
            # Simple mock: just return original if no obvious references
            pronouns = ["it", "they", "this", "that", "he", "she", "them"]
            if any(p in query.lower().split() for p in pronouns):
                # Add context from last exchange
                last_content = conversation_history[-1].content
                return f"{query} (regarding: {last_content[:50]})"
            return query

        # Build conversation context
        history_str = "\n".join([
            f"{turn.role}: {turn.content}"
            for turn in conversation_history[-3:]
        ])

        prompt = f"""Given this conversation history:

{history_str}

Rewrite the following query to be self-contained, resolving any pronouns or references:

Query: {query}

Rewritten query (just the query, no explanation):"""

        response = self.llm.generate(prompt)
        return response.content.strip()


class ContextualRetrievalRAG(BaseRAG):
    """
    Contextual Retrieval RAG with conversation awareness.

    Features:
    - Conversation state tracking
    - Automatic query rewriting
    - Context-aware retrieval
    - Coherent multi-turn responses

    Use cases:
    - Customer support chatbots
    - Conversational AI assistants
    - Interactive knowledge systems
    - Help desk automation
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        context_window: int = 5,
        use_mock: bool = False
    ):
        super().__init__(
            name="Contextual Retrieval RAG",
            description="Session-level awareness for conversations"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock
        self.context_window = context_window

        self.query_rewriter = QueryRewriter(self.llm, use_mock)
        self.sessions: Dict[str, ConversationState] = {}

    def start_session(self, session_id: str) -> ConversationState:
        """Start a new conversation session."""
        state = ConversationState(
            session_id=session_id,
            context_window=self.context_window
        )
        self.sessions[session_id] = state
        return state

    def get_session(self, session_id: str) -> Optional[ConversationState]:
        """Get an existing session."""
        return self.sessions.get(session_id)

    def end_session(self, session_id: str):
        """End a conversation session."""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def _add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ):
        """Add a turn to the conversation."""
        if session_id not in self.sessions:
            self.start_session(session_id)

        import time
        turn = ConversationTurn(
            role=role,
            content=content,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        self.sessions[session_id].turns.append(turn)

    def _get_recent_context(self, session_id: str) -> List[ConversationTurn]:
        """Get recent conversation context."""
        if session_id not in self.sessions:
            return []

        state = self.sessions[session_id]
        return state.turns[-state.context_window:]

    def _extract_entities(self, text: str) -> List[str]:
        """Simple entity extraction."""
        # Simplified: extract capitalized words
        words = text.split()
        entities = [w for w in words if w[0].isupper() and len(w) > 1]
        return entities

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents into the knowledge base."""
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
        session_id: Optional[str] = None
    ) -> RetrievalResult:
        """
        Context-aware retrieval.

        If session_id is provided, rewrites query with conversation context.
        """
        rewritten_query = query

        if session_id:
            history = self._get_recent_context(session_id)
            if history:
                rewritten_query = self.query_rewriter.rewrite(query, history)

        query_embedding = self.embedder.embed(rewritten_query)
        results = self.vector_store.search(query_embedding, top_k)

        return RetrievalResult(
            documents=[doc for doc, _ in results],
            scores=[score for _, score in results],
            metadata={
                "original_query": query,
                "rewritten_query": rewritten_query,
                "session_id": session_id
            }
        )

    def generate(
        self,
        query: str,
        context: List[Document],
        session_id: Optional[str] = None
    ) -> GenerationResult:
        """Generate a contextually appropriate response."""
        # Build messages with conversation history
        messages = []

        system_prompt = """You are a helpful conversational assistant. Use the provided
context to answer questions. Maintain coherence with the conversation history.
Be concise but thorough. Reference previous parts of the conversation when relevant."""

        messages.append(Message(role="system", content=system_prompt))

        # Add conversation history
        if session_id:
            history = self._get_recent_context(session_id)
            for turn in history:
                messages.append(Message(role=turn.role, content=turn.content))

        # Add context and current query
        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        user_message = f"""Relevant information:
{context_str}

Question: {query}"""

        messages.append(Message(role="user", content=user_message))

        response = self.llm.chat(messages)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"session_id": session_id}
        )

    def chat(
        self,
        message: str,
        session_id: str,
        top_k: int = 5
    ) -> str:
        """
        Main chat interface with full conversational RAG.

        Args:
            message: User's message
            session_id: Conversation session ID
            top_k: Number of documents to retrieve

        Returns:
            Assistant's response
        """
        # Ensure session exists
        if session_id not in self.sessions:
            self.start_session(session_id)

        # Add user message to history
        self._add_turn(session_id, "user", message)

        # Extract and track entities
        entities = self._extract_entities(message)
        self.sessions[session_id].entities_mentioned.extend(entities)

        # Retrieve with context
        retrieval_result = self.retrieve(message, top_k, session_id)

        # Generate response
        generation_result = self.generate(
            message,
            retrieval_result.documents,
            session_id
        )

        # Add assistant response to history
        self._add_turn(session_id, "assistant", generation_result.response)

        return generation_result.response

    def get_conversation_summary(self, session_id: str) -> str:
        """Get a summary of the conversation."""
        if session_id not in self.sessions:
            return "No conversation found."

        state = self.sessions[session_id]
        turns = len(state.turns)
        entities = list(set(state.entities_mentioned))

        return f"Session {session_id}: {turns} turns, entities: {', '.join(entities[:5])}"


# Example usage
if __name__ == "__main__":
    rag = ContextualRetrievalRAG(use_mock=True)

    # Add knowledge base
    documents = [
        "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "Python supports multiple programming paradigms including procedural, object-oriented, and functional.",
        "Popular Python frameworks include Django for web development and TensorFlow for machine learning.",
        "Python's syntax emphasizes readability with significant whitespace.",
        "The Python Package Index (PyPI) hosts over 400,000 packages."
    ]
    rag.ingest(documents)

    # Simulated conversation
    session_id = "user_123"

    print("Starting conversation...\n")

    # Turn 1
    response1 = rag.chat("What is Python?", session_id)
    print(f"User: What is Python?")
    print(f"Assistant: {response1}\n")

    # Turn 2 - uses context (pronouns)
    response2 = rag.chat("Who created it?", session_id)
    print(f"User: Who created it?")
    print(f"Assistant: {response2}\n")

    # Turn 3 - another follow-up
    response3 = rag.chat("What frameworks does it have?", session_id)
    print(f"User: What frameworks does it have?")
    print(f"Assistant: {response3}\n")

    # Show conversation summary
    print(rag.get_conversation_summary(session_id))
