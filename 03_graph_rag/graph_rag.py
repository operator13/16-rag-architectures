"""
Graph RAG Implementation

Uses knowledge graphs for relational reasoning - ideal for expert systems
in law, medicine, and semantic search.

Architecture:
1. Entity extraction from documents
2. Relationship identification
3. Knowledge graph construction
4. Graph-based retrieval
5. Context-aware generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class Entity:
    """Represents an entity in the knowledge graph."""
    id: str
    name: str
    entity_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    embedding: List[float] = None


@dataclass
class Relationship:
    """Represents a relationship between entities."""
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    weight: float = 1.0


class KnowledgeGraph:
    """In-memory knowledge graph implementation."""

    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
        self.adjacency: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.reverse_adjacency: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def add_entity(self, entity: Entity) -> str:
        """Add an entity to the graph."""
        self.entities[entity.id] = entity
        return entity.id

    def add_relationship(self, relationship: Relationship):
        """Add a relationship between entities."""
        self.relationships.append(relationship)
        self.adjacency[relationship.source_id].append(
            (relationship.target_id, relationship.relation_type)
        )
        self.reverse_adjacency[relationship.target_id].append(
            (relationship.source_id, relationship.relation_type)
        )

    def get_neighbors(
        self,
        entity_id: str,
        relation_type: Optional[str] = None,
        max_hops: int = 1
    ) -> Set[str]:
        """Get neighboring entities within max_hops."""
        visited = set()
        current_level = {entity_id}

        for _ in range(max_hops):
            next_level = set()
            for eid in current_level:
                for neighbor_id, rel_type in self.adjacency.get(eid, []):
                    if relation_type is None or rel_type == relation_type:
                        if neighbor_id not in visited:
                            next_level.add(neighbor_id)

                for neighbor_id, rel_type in self.reverse_adjacency.get(eid, []):
                    if relation_type is None or rel_type == relation_type:
                        if neighbor_id not in visited:
                            next_level.add(neighbor_id)

            visited.update(current_level)
            current_level = next_level

        visited.update(current_level)
        visited.discard(entity_id)
        return visited

    def get_subgraph(self, entity_ids: Set[str]) -> Tuple[List[Entity], List[Relationship]]:
        """Extract a subgraph containing specified entities."""
        entities = [self.entities[eid] for eid in entity_ids if eid in self.entities]
        relationships = [
            r for r in self.relationships
            if r.source_id in entity_ids and r.target_id in entity_ids
        ]
        return entities, relationships

    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 5
    ) -> Optional[List[Tuple[str, str, str]]]:
        """Find a path between two entities using BFS."""
        if source_id not in self.entities or target_id not in self.entities:
            return None

        queue = [(source_id, [])]
        visited = {source_id}

        while queue:
            current, path = queue.pop(0)

            if current == target_id:
                return path

            if len(path) >= max_depth:
                continue

            for neighbor_id, rel_type in self.adjacency.get(current, []):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    new_path = path + [(current, rel_type, neighbor_id)]
                    queue.append((neighbor_id, new_path))

        return None


class GraphRAG(BaseRAG):
    """
    Graph RAG implementation using knowledge graphs.

    Features:
    - Entity and relationship extraction
    - Graph-based context retrieval
    - Multi-hop reasoning
    - Relationship-aware generation

    Use cases:
    - Legal document analysis
    - Medical knowledge systems
    - Enterprise knowledge management
    - Semantic search applications
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        max_hops: int = 2,
        use_mock: bool = False
    ):
        super().__init__(
            name="Graph RAG",
            description="Knowledge graph-based relational reasoning"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.entity_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.graph = KnowledgeGraph()
        self.max_hops = max_hops
        self.use_mock = use_mock
        self._entity_counter = 0

    def _extract_entities_and_relations(
        self,
        text: str,
        metadata: Dict
    ) -> Tuple[List[Entity], List[Relationship]]:
        """Extract entities and relationships from text."""
        if self.use_mock:
            # Mock extraction for demo
            words = text.split()[:5]
            entities = []
            for word in words:
                if len(word) > 3 and word[0].isupper():
                    self._entity_counter += 1
                    entities.append(Entity(
                        id=f"entity_{self._entity_counter}",
                        name=word,
                        entity_type="CONCEPT",
                        properties={"source": metadata.get("source", "unknown")}
                    ))

            relationships = []
            for i in range(len(entities) - 1):
                relationships.append(Relationship(
                    source_id=entities[i].id,
                    target_id=entities[i + 1].id,
                    relation_type="RELATED_TO"
                ))

            return entities, relationships

        # Use LLM for extraction
        prompt = f"""Extract entities and relationships from this text.

Text: {text}

Return JSON format:
{{
  "entities": [
    {{"name": "Entity Name", "type": "PERSON|ORG|CONCEPT|LOCATION|EVENT", "properties": {{}}}}
  ],
  "relationships": [
    {{"source": "Entity1", "target": "Entity2", "relation": "RELATION_TYPE"}}
  ]
}}"""

        response = self.llm.generate(prompt)

        # Parse response (simplified)
        entities = []
        relationships = []

        try:
            import json
            start = response.content.find("{")
            end = response.content.rfind("}") + 1
            if start >= 0:
                data = json.loads(response.content[start:end])

                for e in data.get("entities", []):
                    self._entity_counter += 1
                    entities.append(Entity(
                        id=f"entity_{self._entity_counter}",
                        name=e["name"],
                        entity_type=e.get("type", "CONCEPT"),
                        properties=e.get("properties", {})
                    ))

                entity_name_to_id = {e.name: e.id for e in entities}

                for r in data.get("relationships", []):
                    if r["source"] in entity_name_to_id and r["target"] in entity_name_to_id:
                        relationships.append(Relationship(
                            source_id=entity_name_to_id[r["source"]],
                            target_id=entity_name_to_id[r["target"]],
                            relation_type=r["relation"]
                        ))
        except:
            pass

        return entities, relationships

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """
        Ingest documents and build knowledge graph.

        Extracts entities and relationships, then builds the graph.
        """
        if metadata is None:
            metadata = [{} for _ in documents]

        for doc, meta in zip(documents, metadata):
            # Store original document
            doc_obj = Document(content=doc, metadata=meta)
            self.documents.append(doc_obj)

            # Extract entities and relationships
            entities, relationships = self._extract_entities_and_relations(doc, meta)

            # Add entities to graph and vector store
            for entity in entities:
                entity.embedding = self.embedder.embed(
                    f"{entity.name} ({entity.entity_type}): {doc[:200]}"
                )
                self.graph.add_entity(entity)
                self.entity_store.add(
                    [entity.embedding],
                    [Document(
                        content=f"{entity.name}: {entity.entity_type}",
                        metadata={"entity_id": entity.id, **entity.properties}
                    )]
                )

            # Add relationships to graph
            for rel in relationships:
                self.graph.add_relationship(rel)

        print(f"Ingested {len(documents)} documents")
        print(f"Graph now has {len(self.graph.entities)} entities and {len(self.graph.relationships)} relationships")

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """
        Retrieve relevant context using graph traversal.

        1. Find entities similar to query
        2. Expand through graph relationships
        3. Return relevant subgraph context
        """
        # Find relevant entities via embedding similarity
        query_embedding = self.embedder.embed(query)
        entity_results = self.entity_store.search(query_embedding, top_k=top_k)

        # Collect entity IDs
        relevant_entity_ids = set()
        for doc, score in entity_results:
            if "entity_id" in doc.metadata:
                relevant_entity_ids.add(doc.metadata["entity_id"])

        # Expand through graph (multi-hop)
        expanded_ids = set()
        for entity_id in relevant_entity_ids:
            neighbors = self.graph.get_neighbors(entity_id, max_hops=self.max_hops)
            expanded_ids.update(neighbors)

        expanded_ids.update(relevant_entity_ids)

        # Get subgraph
        entities, relationships = self.graph.get_subgraph(expanded_ids)

        # Build context documents from graph
        context_docs = []
        scores = []

        for entity in entities:
            context_docs.append(Document(
                content=f"Entity: {entity.name} (Type: {entity.entity_type})",
                metadata={"entity_id": entity.id, **entity.properties}
            ))
            scores.append(1.0)

        for rel in relationships:
            source = self.graph.entities.get(rel.source_id)
            target = self.graph.entities.get(rel.target_id)
            if source and target:
                context_docs.append(Document(
                    content=f"Relationship: {source.name} --[{rel.relation_type}]--> {target.name}",
                    metadata={"relationship": True}
                ))
                scores.append(0.8)

        return RetrievalResult(
            documents=context_docs[:top_k * 2],
            scores=scores[:top_k * 2],
            metadata={
                "entities_found": len(entities),
                "relationships_found": len(relationships)
            }
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response using graph context."""
        # Format graph context
        entities_context = []
        relationships_context = []

        for doc in context:
            if doc.metadata.get("relationship"):
                relationships_context.append(doc.content)
            else:
                entities_context.append(doc.content)

        graph_context = "Entities:\n" + "\n".join(entities_context)
        if relationships_context:
            graph_context += "\n\nRelationships:\n" + "\n".join(relationships_context)

        prompt = f"""Based on the following knowledge graph context, answer the question.

{graph_context}

Question: {query}

Provide a comprehensive answer that leverages the relationships between entities."""

        system_prompt = """You are a knowledge graph reasoning assistant. Use the
entity relationships to provide accurate, well-reasoned answers. Explain how
different entities are connected when relevant."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"model": self.llm.model}
        )


# Example usage
if __name__ == "__main__":
    rag = GraphRAG(use_mock=True)

    # Sample documents about tech companies
    documents = [
        "Apple Inc. was founded by Steve Jobs, Steve Wozniak, and Ronald Wayne. The company is headquartered in Cupertino, California.",
        "Microsoft was founded by Bill Gates and Paul Allen in 1975. The company acquired LinkedIn and GitHub.",
        "Google was founded by Larry Page and Sergey Brin at Stanford University. Google is now part of Alphabet Inc.",
        "Amazon was founded by Jeff Bezos in Seattle. Amazon acquired Whole Foods and owns AWS."
    ]

    rag.ingest(documents, metadata=[
        {"source": "Apple"},
        {"source": "Microsoft"},
        {"source": "Google"},
        {"source": "Amazon"}
    ])

    # Query using graph reasoning
    question = "What companies were founded in California?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Graph context used: {result.metadata}")
