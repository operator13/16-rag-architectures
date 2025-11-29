"""
Streaming RAG Implementation

Performs real-time retrieval and generation, ideal for financial
dashboards, live feeds, and social media monitoring.

Architecture:
1. Streaming data ingestion
2. Real-time index updates
3. Streaming retrieval
4. Progressive generation
5. Live output
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import asyncio
import time
from typing import Any, AsyncGenerator, Callable, Dict, Generator, List, Optional
from dataclasses import dataclass, field
from collections import deque
from threading import Lock
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class StreamEvent:
    """A streaming event."""
    event_type: str  # "document", "query", "response", "error"
    data: Any
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


class StreamBuffer:
    """Thread-safe buffer for streaming data."""

    def __init__(self, max_size: int = 1000):
        self.buffer: deque = deque(maxlen=max_size)
        self.lock = Lock()
        self.subscribers: List[Callable] = []

    def push(self, event: StreamEvent):
        """Push an event to the buffer."""
        with self.lock:
            self.buffer.append(event)
            for subscriber in self.subscribers:
                try:
                    subscriber(event)
                except Exception:
                    pass

    def subscribe(self, callback: Callable[[StreamEvent], None]):
        """Subscribe to buffer events."""
        self.subscribers.append(callback)

    def get_recent(self, n: int = 10) -> List[StreamEvent]:
        """Get recent events."""
        with self.lock:
            return list(self.buffer)[-n:]


class RealTimeIndex:
    """Real-time updatable index."""

    def __init__(self, embedder: EmbeddingModel, max_documents: int = 10000):
        self.embedder = embedder
        self.vector_store = VectorStore(dimension=embedder.dimension)
        self.max_documents = max_documents
        self.document_count = 0
        self.lock = Lock()

    def add_document(self, content: str, metadata: Optional[Dict] = None) -> str:
        """Add a single document in real-time."""
        with self.lock:
            embedding = self.embedder.embed(content)
            doc = Document(content=content, metadata=metadata or {})
            ids = self.vector_store.add([embedding], [doc])
            self.document_count += 1
            return ids[0]

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[tuple]:
        """Search the index."""
        with self.lock:
            return self.vector_store.search(query_embedding, top_k)


class StreamingRAG(BaseRAG):
    """
    Streaming RAG for real-time applications.

    Features:
    - Real-time document ingestion
    - Streaming retrieval
    - Progressive response generation
    - Event-driven architecture

    Use cases:
    - Financial news analysis
    - Social media monitoring
    - Live customer support
    - Real-time dashboards
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        buffer_size: int = 1000,
        use_mock: bool = False
    ):
        super().__init__(
            name="Streaming RAG",
            description="Real-time retrieval and generation"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Streaming components
        self.index = RealTimeIndex(self.embedder)
        self.event_buffer = StreamBuffer(max_size=buffer_size)
        self._running = False

    def start_stream(self):
        """Start the streaming pipeline."""
        self._running = True
        self.event_buffer.push(StreamEvent(
            event_type="system",
            data="Streaming pipeline started"
        ))

    def stop_stream(self):
        """Stop the streaming pipeline."""
        self._running = False
        self.event_buffer.push(StreamEvent(
            event_type="system",
            data="Streaming pipeline stopped"
        ))

    def ingest_stream(self, document: str, metadata: Optional[Dict] = None) -> str:
        """
        Ingest a single document in real-time.

        Returns the document ID.
        """
        doc_id = self.index.add_document(document, metadata)

        self.event_buffer.push(StreamEvent(
            event_type="document",
            data={"id": doc_id, "content": document[:100]},
            metadata=metadata or {}
        ))

        return doc_id

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Batch ingest documents."""
        if metadata is None:
            metadata = [{} for _ in documents]

        for doc, meta in zip(documents, metadata):
            self.ingest_stream(doc, meta)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve relevant documents."""
        query_embedding = self.embedder.embed(query)
        results = self.index.search(query_embedding, top_k)

        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]

        self.event_buffer.push(StreamEvent(
            event_type="query",
            data={"query": query, "results_count": len(documents)}
        ))

        return RetrievalResult(
            documents=documents,
            scores=scores,
            metadata={"timestamp": time.time()}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response (non-streaming)."""
        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        prompt = f"""Real-time context:
{context_str}

Query: {query}

Provide a concise, up-to-date response."""

        response = self.llm.generate(prompt)

        return GenerationResult(
            response=response.content,
            sources=context
        )

    def stream_generate(
        self,
        query: str,
        context: List[Document]
    ) -> Generator[str, None, None]:
        """
        Generate response with streaming output.

        Yields response chunks as they're generated.
        """
        context_str = "\n".join(f"- {doc.content[:200]}" for doc in context)

        prompt = f"""Real-time context:
{context_str}

Query: {query}

Provide a concise response."""

        system_prompt = "You are a real-time assistant providing immediate, accurate responses."

        self.event_buffer.push(StreamEvent(
            event_type="generation_start",
            data={"query": query}
        ))

        if self.use_mock:
            # Mock streaming
            response = f"[Streaming response for: {query}]"
            for char in response:
                yield char
                time.sleep(0.01)
        else:
            for chunk in self.llm.stream(prompt, system_prompt=system_prompt):
                yield chunk

        self.event_buffer.push(StreamEvent(
            event_type="generation_complete",
            data={"query": query}
        ))

    async def async_stream_generate(
        self,
        query: str,
        context: List[Document]
    ) -> AsyncGenerator[str, None]:
        """
        Async streaming generation.

        For use with async frameworks like FastAPI.
        """
        for chunk in self.stream_generate(query, context):
            yield chunk
            await asyncio.sleep(0)  # Yield control

    def stream_query(
        self,
        question: str,
        top_k: int = 5
    ) -> Generator[str, None, None]:
        """
        Full streaming RAG pipeline.

        Yields response chunks with retrieval happening first.
        """
        # Retrieve
        retrieval_result = self.retrieve(question, top_k)

        # Stream generate
        yield from self.stream_generate(question, retrieval_result.documents)

    def subscribe_to_events(self, callback: Callable[[StreamEvent], None]):
        """Subscribe to all streaming events."""
        self.event_buffer.subscribe(callback)

    def get_recent_events(self, n: int = 10) -> List[StreamEvent]:
        """Get recent events from the buffer."""
        return self.event_buffer.get_recent(n)


# Example usage
if __name__ == "__main__":
    rag = StreamingRAG(use_mock=True)

    # Start streaming
    rag.start_stream()

    # Subscribe to events
    def event_handler(event: StreamEvent):
        print(f"[Event] {event.event_type}: {event.data}")

    rag.subscribe_to_events(event_handler)

    # Simulate real-time data ingestion
    live_updates = [
        "Breaking: Tech stocks surge 5% in early trading.",
        "Federal Reserve announces interest rate decision at 2pm.",
        "Major acquisition announced in the semiconductor industry.",
        "Oil prices drop amid supply concerns."
    ]

    for update in live_updates:
        rag.ingest_stream(update, {"source": "live_feed"})
        time.sleep(0.1)  # Simulate real-time delay

    # Streaming query
    question = "What's happening in the markets today?"
    print(f"\nStreaming response for: {question}\n")

    print("Response: ", end="", flush=True)
    for chunk in rag.stream_query(question):
        print(chunk, end="", flush=True)
    print("\n")

    # Stop streaming
    rag.stop_stream()
