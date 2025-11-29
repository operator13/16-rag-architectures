"""
Memory-Augmented RAG Implementation

Adds persistent external memory for context retention, powering long-term
chatbots and personalized experiences.

Architecture:
1. Short-term memory (conversation buffer)
2. Long-term memory (persistent storage)
3. Working memory (current context)
4. Memory consolidation
5. Memory-aware generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from collections import deque
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class MemoryEntry:
    """A single memory entry."""
    content: str
    memory_type: str  # "episodic", "semantic", "procedural"
    timestamp: float
    importance: float = 0.5
    access_count: int = 0
    last_accessed: float = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: List[float] = None

    def __post_init__(self):
        if self.last_accessed is None:
            self.last_accessed = self.timestamp


class MemoryStore:
    """
    Multi-tier memory system with consolidation.

    Memory types:
    - Episodic: Specific events/interactions
    - Semantic: General facts and knowledge
    - Procedural: How-to knowledge and patterns
    """

    def __init__(
        self,
        short_term_capacity: int = 10,
        embedder: EmbeddingModel = None
    ):
        self.short_term: deque = deque(maxlen=short_term_capacity)
        self.long_term: Dict[str, MemoryEntry] = {}
        self.embedder = embedder
        self.vector_store = VectorStore() if embedder else None
        self._memory_counter = 0

    def add_to_short_term(self, content: str, memory_type: str = "episodic", **kwargs):
        """Add a memory to short-term storage."""
        entry = MemoryEntry(
            content=content,
            memory_type=memory_type,
            timestamp=time.time(),
            **kwargs
        )
        self.short_term.append(entry)
        return entry

    def consolidate_to_long_term(self, entry: MemoryEntry) -> str:
        """Move a memory to long-term storage."""
        self._memory_counter += 1
        memory_id = f"mem_{self._memory_counter}"

        if self.embedder:
            entry.embedding = self.embedder.embed(entry.content)
            self.vector_store.add(
                [entry.embedding],
                [Document(content=entry.content, metadata={"memory_id": memory_id})]
            )

        self.long_term[memory_id] = entry
        return memory_id

    def search_long_term(
        self,
        query: str,
        top_k: int = 5,
        memory_type: Optional[str] = None
    ) -> List[MemoryEntry]:
        """Search long-term memory."""
        if not self.embedder or not self.long_term:
            return []

        query_embedding = self.embedder.embed(query)
        results = self.vector_store.search(query_embedding, top_k * 2)

        memories = []
        for doc, score in results:
            memory_id = doc.metadata.get("memory_id")
            if memory_id and memory_id in self.long_term:
                entry = self.long_term[memory_id]
                if memory_type is None or entry.memory_type == memory_type:
                    entry.access_count += 1
                    entry.last_accessed = time.time()
                    memories.append(entry)

        return memories[:top_k]

    def get_recent_short_term(self, n: int = 5) -> List[MemoryEntry]:
        """Get most recent short-term memories."""
        return list(self.short_term)[-n:]

    def get_important_memories(self, top_k: int = 5) -> List[MemoryEntry]:
        """Get most important long-term memories."""
        sorted_memories = sorted(
            self.long_term.values(),
            key=lambda m: m.importance * (1 + m.access_count * 0.1),
            reverse=True
        )
        return sorted_memories[:top_k]

    def decay_memories(self, decay_factor: float = 0.99):
        """Apply time-based decay to memory importance."""
        current_time = time.time()
        for entry in self.long_term.values():
            time_diff = current_time - entry.last_accessed
            hours_passed = time_diff / 3600
            entry.importance *= (decay_factor ** hours_passed)


class MemoryAugmentedRAG(BaseRAG):
    """
    Memory-Augmented RAG with persistent context.

    Features:
    - Short-term conversation memory
    - Long-term knowledge retention
    - Memory consolidation and decay
    - Personalized context retrieval

    Use cases:
    - Long-running chatbots
    - Personal AI assistants
    - Customer support with history
    - Educational tutoring systems
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        short_term_capacity: int = 10,
        use_mock: bool = False
    ):
        super().__init__(
            name="Memory-Augmented RAG",
            description="Persistent memory for context retention"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.knowledge_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Memory system
        self.memory = MemoryStore(
            short_term_capacity=short_term_capacity,
            embedder=self.embedder
        )

        # User context
        self.user_profile: Dict[str, Any] = {}
        self.session_id: str = None

    def start_session(self, session_id: str, user_profile: Optional[Dict] = None):
        """Start a new conversation session."""
        self.session_id = session_id
        if user_profile:
            self.user_profile = user_profile

        # Add session start to memory
        self.memory.add_to_short_term(
            f"Session started: {session_id}",
            memory_type="episodic",
            metadata={"event": "session_start", "profile": user_profile}
        )

    def remember(
        self,
        content: str,
        memory_type: str = "semantic",
        importance: float = 0.5,
        consolidate: bool = True
    ) -> str:
        """
        Add something to memory.

        Args:
            content: What to remember
            memory_type: episodic, semantic, or procedural
            importance: How important (0-1)
            consolidate: Whether to move to long-term immediately

        Returns:
            Memory ID if consolidated
        """
        entry = self.memory.add_to_short_term(
            content,
            memory_type=memory_type,
            importance=importance
        )

        if consolidate:
            return self.memory.consolidate_to_long_term(entry)
        return None

    def recall(
        self,
        query: str,
        include_short_term: bool = True,
        include_long_term: bool = True,
        top_k: int = 5
    ) -> List[MemoryEntry]:
        """
        Recall relevant memories.

        Combines short-term and long-term memory search.
        """
        memories = []

        if include_short_term:
            recent = self.memory.get_recent_short_term(top_k)
            memories.extend(recent)

        if include_long_term:
            long_term = self.memory.search_long_term(query, top_k)
            memories.extend(long_term)

        # Sort by relevance (recency + importance)
        current_time = time.time()
        memories.sort(
            key=lambda m: m.importance + (1 / (1 + (current_time - m.timestamp) / 3600)),
            reverse=True
        )

        return memories[:top_k]

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents into knowledge base."""
        if metadata is None:
            metadata = [{} for _ in documents]

        embeddings = self.embedder.embed_batch(documents)
        docs = [
            Document(content=doc, metadata=meta)
            for doc, meta in zip(documents, metadata)
        ]
        self.knowledge_store.add(embeddings, docs)
        self.documents.extend(docs)

        # Also add to semantic memory
        for doc in documents[:3]:  # Limit initial memories
            self.remember(doc[:200], memory_type="semantic", importance=0.3)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve from both knowledge base and memory."""
        # Knowledge base retrieval
        query_embedding = self.embedder.embed(query)
        kb_results = self.knowledge_store.search(query_embedding, top_k)

        # Memory retrieval
        memories = self.recall(query, top_k=top_k)

        # Combine results
        documents = []
        scores = []

        for doc, score in kb_results:
            documents.append(doc)
            scores.append(score)

        for memory in memories:
            documents.append(Document(
                content=f"[Memory] {memory.content}",
                metadata={"memory_type": memory.memory_type, "importance": memory.importance}
            ))
            scores.append(memory.importance)

        return RetrievalResult(
            documents=documents[:top_k * 2],
            scores=scores[:top_k * 2],
            metadata={"memories_used": len(memories)}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response with memory context."""
        # Separate knowledge and memories
        knowledge_context = []
        memory_context = []

        for doc in context:
            if doc.content.startswith("[Memory]"):
                memory_context.append(doc.content)
            else:
                knowledge_context.append(doc.content)

        # Build prompt
        prompt_parts = []

        if self.user_profile:
            prompt_parts.append(f"User profile: {json.dumps(self.user_profile)}")

        if memory_context:
            prompt_parts.append("Relevant memories from previous interactions:")
            prompt_parts.extend(f"  - {m}" for m in memory_context)

        if knowledge_context:
            prompt_parts.append("\nKnowledge base context:")
            prompt_parts.extend(f"  - {k[:200]}" for k in knowledge_context)

        prompt_parts.append(f"\nUser question: {query}")
        prompt_parts.append("\nProvide a personalized response based on the context and memories.")

        prompt = "\n".join(prompt_parts)

        system_prompt = """You are a helpful assistant with memory of past interactions.
Use your memories to provide personalized, contextually relevant responses.
Reference past interactions when appropriate to show continuity."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        # Remember this interaction
        self.memory.add_to_short_term(
            f"Q: {query[:100]} | A: {response.content[:100]}",
            memory_type="episodic",
            importance=0.6
        )

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={
                "session_id": self.session_id,
                "memories_in_context": len(memory_context)
            }
        )


# Example usage
if __name__ == "__main__":
    rag = MemoryAugmentedRAG(use_mock=True)

    # Start a session
    rag.start_session("user_123", {"name": "Alice", "preferences": ["Python", "AI"]})

    # Add some knowledge
    documents = [
        "Python is great for data science and machine learning.",
        "TensorFlow and PyTorch are popular deep learning frameworks.",
        "Scikit-learn provides simple machine learning algorithms."
    ]
    rag.ingest(documents)

    # Remember some interactions
    rag.remember("User prefers practical examples over theory", importance=0.8)
    rag.remember("User is working on a classification project", importance=0.7)

    # Query with memory context
    question = "What framework should I use for my project?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Memories used: {result.metadata.get('memories_in_context', 0)}")
