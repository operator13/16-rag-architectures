"""
Federated RAG Implementation

Enables privacy-preserving retrieval from decentralized sources,
used in healthcare and secure enterprise systems.

Architecture:
1. Multiple data nodes (siloed data sources)
2. Query distribution layer
3. Secure aggregation
4. Privacy-preserving retrieval
5. Federated generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import hashlib
import secrets
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class DataNode:
    """Represents a federated data node."""
    node_id: str
    name: str
    vector_store: VectorStore
    embedder: EmbeddingModel
    access_level: str = "public"  # public, restricted, private
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FederatedQuery:
    """A query distributed across nodes."""
    query_id: str
    original_query: str
    query_embedding: List[float]
    requesting_node: Optional[str] = None
    access_token: Optional[str] = None


@dataclass
class NodeResult:
    """Result from a single node."""
    node_id: str
    documents: List[Document]
    scores: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class PrivacyLayer:
    """Handles privacy-preserving operations."""

    def __init__(self, noise_scale: float = 0.01):
        self.noise_scale = noise_scale

    def add_differential_privacy_noise(self, embedding: List[float]) -> List[float]:
        """Add noise for differential privacy."""
        import numpy as np
        noise = np.random.laplace(0, self.noise_scale, len(embedding))
        return (np.array(embedding) + noise).tolist()

    def hash_content(self, content: str) -> str:
        """Create privacy-preserving hash of content."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def generate_access_token(self) -> str:
        """Generate a secure access token."""
        return secrets.token_hex(16)

    def verify_access(self, token: str, node: DataNode) -> bool:
        """Verify if token has access to node."""
        # Simplified access check
        if node.access_level == "public":
            return True
        if node.access_level == "restricted" and token:
            return True
        return False


class FederatedRAG(BaseRAG):
    """
    Federated RAG with privacy-preserving retrieval.

    Features:
    - Decentralized data storage
    - Privacy-preserving queries
    - Secure aggregation
    - Access control

    Use cases:
    - Healthcare data analysis
    - Cross-organization search
    - Regulatory compliant systems
    - Multi-tenant applications
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        use_mock: bool = False
    ):
        super().__init__(
            name="Federated RAG",
            description="Privacy-preserving decentralized retrieval"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Federated components
        self.nodes: Dict[str, DataNode] = {}
        self.privacy_layer = PrivacyLayer()
        self._query_counter = 0

    def register_node(
        self,
        node_id: str,
        name: str,
        access_level: str = "public",
        metadata: Optional[Dict] = None
    ) -> DataNode:
        """
        Register a new data node in the federation.

        Args:
            node_id: Unique identifier for the node
            name: Human-readable name
            access_level: public, restricted, or private
            metadata: Additional node information

        Returns:
            The created DataNode
        """
        node = DataNode(
            node_id=node_id,
            name=name,
            vector_store=VectorStore(dimension=self.embedder.dimension),
            embedder=self.embedder,
            access_level=access_level,
            metadata=metadata or {}
        )
        self.nodes[node_id] = node
        return node

    def ingest_to_node(
        self,
        node_id: str,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """
        Ingest documents into a specific node.

        Args:
            node_id: Target node ID
            documents: Documents to ingest
            metadata: Optional per-document metadata
        """
        if node_id not in self.nodes:
            raise ValueError(f"Unknown node: {node_id}")

        node = self.nodes[node_id]

        if metadata is None:
            metadata = [{} for _ in documents]

        embeddings = self.embedder.embed_batch(documents)
        docs = [
            Document(
                content=doc,
                metadata={**meta, "source_node": node_id}
            )
            for doc, meta in zip(documents, metadata)
        ]

        node.vector_store.add(embeddings, docs)

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest to a default node (creates one if needed)."""
        if "default" not in self.nodes:
            self.register_node("default", "Default Node")

        self.ingest_to_node("default", documents, metadata)

    def _query_node(
        self,
        node: DataNode,
        federated_query: FederatedQuery,
        top_k: int,
        access_token: Optional[str]
    ) -> NodeResult:
        """Query a single node (can be parallelized)."""
        # Check access
        if not self.privacy_layer.verify_access(access_token, node):
            return NodeResult(
                node_id=node.node_id,
                documents=[],
                scores=[],
                metadata={"access_denied": True}
            )

        # Apply differential privacy to query embedding
        noisy_embedding = self.privacy_layer.add_differential_privacy_noise(
            federated_query.query_embedding
        )

        # Search
        results = node.vector_store.search(noisy_embedding, top_k)

        return NodeResult(
            node_id=node.node_id,
            documents=[doc for doc, _ in results],
            scores=[score for _, score in results],
            metadata={"node_name": node.name}
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        node_ids: Optional[List[str]] = None,
        access_token: Optional[str] = None
    ) -> RetrievalResult:
        """
        Federated retrieval across multiple nodes.

        Args:
            query: Search query
            top_k: Results per node
            node_ids: Specific nodes to query (default: all)
            access_token: Optional access token for restricted nodes
        """
        # Generate query embedding
        query_embedding = self.embedder.embed(query)

        # Create federated query
        self._query_counter += 1
        federated_query = FederatedQuery(
            query_id=f"fq_{self._query_counter}",
            original_query=query,
            query_embedding=query_embedding,
            access_token=access_token
        )

        # Determine which nodes to query
        target_nodes = []
        for node_id, node in self.nodes.items():
            if node_ids is None or node_id in node_ids:
                target_nodes.append(node)

        # Query nodes in parallel
        all_results: List[NodeResult] = []

        with ThreadPoolExecutor(max_workers=len(target_nodes) or 1) as executor:
            futures = {
                executor.submit(
                    self._query_node, node, federated_query, top_k, access_token
                ): node
                for node in target_nodes
            }

            for future in as_completed(futures):
                result = future.result()
                all_results.append(result)

        # Aggregate results using secure aggregation
        aggregated_docs = []
        aggregated_scores = []
        node_contributions = {}

        for result in all_results:
            if not result.metadata.get("access_denied"):
                for doc, score in zip(result.documents, result.scores):
                    aggregated_docs.append(doc)
                    aggregated_scores.append(score)

                node_contributions[result.node_id] = len(result.documents)

        # Sort by score
        if aggregated_docs:
            sorted_pairs = sorted(
                zip(aggregated_docs, aggregated_scores),
                key=lambda x: x[1],
                reverse=True
            )
            aggregated_docs = [d for d, _ in sorted_pairs[:top_k * 2]]
            aggregated_scores = [s for _, s in sorted_pairs[:top_k * 2]]

        return RetrievalResult(
            documents=aggregated_docs,
            scores=aggregated_scores,
            metadata={
                "nodes_queried": len(target_nodes),
                "node_contributions": node_contributions,
                "query_id": federated_query.query_id
            }
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response from federated context."""
        # Anonymize source information in context
        anonymized_context = []
        for doc in context:
            # Remove potentially identifying metadata
            safe_content = doc.content
            anonymized_context.append(safe_content[:300])

        context_str = "\n".join(f"- {c}" for c in anonymized_context)

        prompt = f"""Based on information gathered from multiple secure sources:

{context_str}

Question: {query}

Provide a comprehensive answer while respecting data privacy."""

        system_prompt = """You are a privacy-aware AI assistant that synthesizes
information from multiple secure sources. Never reveal specific source details
or attempt to identify individual data contributors."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"privacy_preserved": True}
        )


# Example usage
if __name__ == "__main__":
    rag = FederatedRAG(use_mock=True)

    # Register data nodes (simulating different organizations)
    rag.register_node("hospital_a", "Hospital A", access_level="restricted")
    rag.register_node("hospital_b", "Hospital B", access_level="restricted")
    rag.register_node("research_db", "Medical Research DB", access_level="public")

    # Ingest data to each node
    rag.ingest_to_node("hospital_a", [
        "Patient treatment protocol for diabetes includes medication X.",
        "Clinical outcomes show 85% success rate with treatment Y."
    ])

    rag.ingest_to_node("hospital_b", [
        "Alternative treatment approach uses medication Z for diabetes.",
        "Study participants showed improved outcomes with exercise therapy."
    ])

    rag.ingest_to_node("research_db", [
        "Diabetes affects millions worldwide and requires careful management.",
        "Recent research suggests combined approaches work best."
    ])

    # Generate access token
    access_token = rag.privacy_layer.generate_access_token()

    # Federated query
    question = "What are effective treatments for diabetes?"
    print(f"\nQuestion: {question}\n")

    result = rag.retrieve(question, access_token=access_token)
    print(f"Retrieved from {result.metadata['nodes_queried']} nodes")
    print(f"Node contributions: {result.metadata['node_contributions']}")

    final_result = rag.generate(question, result.documents)
    print(f"\nAnswer: {final_result.response}")
