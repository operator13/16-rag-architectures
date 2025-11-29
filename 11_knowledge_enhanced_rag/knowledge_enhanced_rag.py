"""
Knowledge-Enhanced RAG Implementation

Integrates structured domain data, useful for legal, educational,
and professional knowledge applications.

Architecture:
1. Structured knowledge base (ontologies, taxonomies)
2. Entity linking
3. Knowledge-enhanced retrieval
4. Fact verification
5. Structured response generation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any, Dict, List, Optional, Set
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class KnowledgeFact:
    """A structured fact in the knowledge base."""
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_text(self) -> str:
        return f"{self.subject} {self.predicate} {self.object}"


@dataclass
class Concept:
    """A concept in the ontology."""
    id: str
    name: str
    definition: str
    parent_concepts: List[str] = field(default_factory=list)
    child_concepts: List[str] = field(default_factory=list)
    related_concepts: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)


class StructuredKnowledgeBase:
    """Structured knowledge base with facts and ontology."""

    def __init__(self):
        self.facts: List[KnowledgeFact] = []
        self.concepts: Dict[str, Concept] = {}
        self.entity_index: Dict[str, List[int]] = {}  # entity -> fact indices

    def add_fact(self, fact: KnowledgeFact):
        """Add a fact to the knowledge base."""
        fact_idx = len(self.facts)
        self.facts.append(fact)

        # Index by entities
        for entity in [fact.subject, fact.object]:
            entity_lower = entity.lower()
            if entity_lower not in self.entity_index:
                self.entity_index[entity_lower] = []
            self.entity_index[entity_lower].append(fact_idx)

    def add_concept(self, concept: Concept):
        """Add a concept to the ontology."""
        self.concepts[concept.id] = concept

    def get_facts_about(self, entity: str) -> List[KnowledgeFact]:
        """Get all facts about an entity."""
        entity_lower = entity.lower()
        if entity_lower not in self.entity_index:
            return []
        return [self.facts[i] for i in self.entity_index[entity_lower]]

    def get_related_concepts(self, concept_id: str, depth: int = 2) -> Set[str]:
        """Get related concepts up to a certain depth."""
        if concept_id not in self.concepts:
            return set()

        related = set()
        current = {concept_id}

        for _ in range(depth):
            next_level = set()
            for cid in current:
                if cid in self.concepts:
                    concept = self.concepts[cid]
                    next_level.update(concept.parent_concepts)
                    next_level.update(concept.child_concepts)
                    next_level.update(concept.related_concepts)
            related.update(current)
            current = next_level - related

        related.discard(concept_id)
        return related

    def query_facts(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object_: Optional[str] = None
    ) -> List[KnowledgeFact]:
        """Query facts by subject, predicate, or object."""
        results = []
        for fact in self.facts:
            if subject and fact.subject.lower() != subject.lower():
                continue
            if predicate and fact.predicate.lower() != predicate.lower():
                continue
            if object_ and fact.object.lower() != object_.lower():
                continue
            results.append(fact)
        return results


class KnowledgeEnhancedRAG(BaseRAG):
    """
    Knowledge-Enhanced RAG with structured data integration.

    Features:
    - Structured fact storage
    - Ontology/taxonomy support
    - Entity linking
    - Knowledge-grounded generation

    Use cases:
    - Legal research systems
    - Educational platforms
    - Technical documentation
    - Medical information systems
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        use_mock: bool = False
    ):
        super().__init__(
            name="Knowledge-Enhanced RAG",
            description="Structured domain data integration"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

        # Structured knowledge
        self.knowledge_base = StructuredKnowledgeBase()

    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        source: str = "",
        confidence: float = 1.0
    ):
        """Add a structured fact to the knowledge base."""
        fact = KnowledgeFact(
            subject=subject,
            predicate=predicate,
            object=obj,
            confidence=confidence,
            source=source
        )
        self.knowledge_base.add_fact(fact)

        # Also add to vector store for retrieval
        fact_text = fact.to_text()
        embedding = self.embedder.embed(fact_text)
        doc = Document(
            content=fact_text,
            metadata={
                "type": "fact",
                "subject": subject,
                "predicate": predicate,
                "object": obj
            }
        )
        self.vector_store.add([embedding], [doc])

    def add_concept(
        self,
        concept_id: str,
        name: str,
        definition: str,
        parent_concepts: Optional[List[str]] = None,
        child_concepts: Optional[List[str]] = None,
        related_concepts: Optional[List[str]] = None
    ):
        """Add a concept to the ontology."""
        concept = Concept(
            id=concept_id,
            name=name,
            definition=definition,
            parent_concepts=parent_concepts or [],
            child_concepts=child_concepts or [],
            related_concepts=related_concepts or []
        )
        self.knowledge_base.add_concept(concept)

        # Add to vector store
        concept_text = f"{name}: {definition}"
        embedding = self.embedder.embed(concept_text)
        doc = Document(
            content=concept_text,
            metadata={
                "type": "concept",
                "concept_id": concept_id,
                "name": name
            }
        )
        self.vector_store.add([embedding], [doc])

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest unstructured documents."""
        if metadata is None:
            metadata = [{} for _ in documents]

        embeddings = self.embedder.embed_batch(documents)
        docs = [
            Document(content=doc, metadata={**meta, "type": "document"})
            for doc, meta in zip(documents, metadata)
        ]
        self.vector_store.add(embeddings, docs)
        self.documents.extend(docs)

    def _extract_entities(self, query: str) -> List[str]:
        """Extract entities from a query."""
        # Simple extraction: words that might be entities
        words = query.replace("?", "").replace(".", "").split()
        entities = []
        for word in words:
            if word[0].isupper() or word.lower() in self.knowledge_base.entity_index:
                entities.append(word)
        return entities

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """
        Knowledge-enhanced retrieval.

        Combines vector search with structured fact lookup.
        """
        # Vector search
        query_embedding = self.embedder.embed(query)
        vector_results = self.vector_store.search(query_embedding, top_k)

        # Entity-based fact retrieval
        entities = self._extract_entities(query)
        fact_docs = []
        for entity in entities:
            facts = self.knowledge_base.get_facts_about(entity)
            for fact in facts[:3]:  # Limit facts per entity
                fact_docs.append(Document(
                    content=fact.to_text(),
                    metadata={
                        "type": "extracted_fact",
                        "confidence": fact.confidence,
                        "source": fact.source
                    }
                ))

        # Combine results
        documents = [doc for doc, _ in vector_results]
        scores = [score for _, score in vector_results]

        # Add fact documents with high score
        for fact_doc in fact_docs:
            if fact_doc.content not in [d.content for d in documents]:
                documents.insert(0, fact_doc)
                scores.insert(0, 0.95)  # High score for structured facts

        return RetrievalResult(
            documents=documents[:top_k + len(fact_docs)],
            scores=scores[:top_k + len(fact_docs)],
            metadata={
                "entities_found": entities,
                "facts_retrieved": len(fact_docs)
            }
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate response using knowledge-enhanced context."""
        # Separate facts from documents
        facts = []
        general_context = []

        for doc in context:
            if doc.metadata.get("type") in ["fact", "extracted_fact"]:
                facts.append(doc.content)
            else:
                general_context.append(doc.content)

        # Build structured prompt
        prompt_parts = ["Answer based on the following knowledge:\n"]

        if facts:
            prompt_parts.append("Verified Facts:")
            for fact in facts:
                prompt_parts.append(f"  - {fact}")

        if general_context:
            prompt_parts.append("\nAdditional Context:")
            for ctx in general_context[:3]:
                prompt_parts.append(f"  - {ctx[:200]}")

        prompt_parts.append(f"\nQuestion: {query}")
        prompt_parts.append("\nProvide an accurate answer, prioritizing verified facts.")

        prompt = "\n".join(prompt_parts)

        system_prompt = """You are a knowledge-enhanced AI assistant. Prioritize
verified facts over general information. Always cite facts when using them.
Be precise and accurate in your responses."""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        return GenerationResult(
            response=response.content,
            sources=context,
            metadata={"facts_used": len(facts)}
        )

    def verify_statement(self, statement: str) -> Dict[str, Any]:
        """
        Verify a statement against the knowledge base.

        Returns verification result with supporting/contradicting facts.
        """
        retrieval = self.retrieve(statement, top_k=10)

        supporting = []
        contradicting = []

        for doc in retrieval.documents:
            if doc.metadata.get("type") in ["fact", "extracted_fact"]:
                # Simple verification: check for overlap
                if any(word in doc.content.lower() for word in statement.lower().split()):
                    supporting.append(doc.content)

        return {
            "statement": statement,
            "verified": len(supporting) > 0,
            "supporting_facts": supporting,
            "contradicting_facts": contradicting,
            "confidence": min(len(supporting) * 0.3, 1.0)
        }


# Example usage
if __name__ == "__main__":
    rag = KnowledgeEnhancedRAG(use_mock=True)

    # Add structured knowledge
    rag.add_concept(
        "machine_learning", "Machine Learning",
        "A subset of AI that enables systems to learn from data",
        child_concepts=["deep_learning", "supervised_learning"]
    )

    rag.add_concept(
        "deep_learning", "Deep Learning",
        "Machine learning using neural networks with multiple layers",
        parent_concepts=["machine_learning"]
    )

    # Add facts
    rag.add_fact("Python", "is used for", "machine learning", source="Tech Guide")
    rag.add_fact("TensorFlow", "is a", "deep learning framework", source="Official Docs")
    rag.add_fact("PyTorch", "was created by", "Facebook AI", source="Wikipedia")
    rag.add_fact("Machine Learning", "requires", "training data", source="ML Textbook")

    # Add unstructured documents
    documents = [
        "Deep learning has revolutionized computer vision and natural language processing.",
        "Training machine learning models requires large datasets and computational resources."
    ]
    rag.ingest(documents)

    # Query
    question = "What is TensorFlow used for?"
    print(f"\nQuestion: {question}\n")

    result = rag.query(question)
    print(f"Answer: {result.response}\n")
    print(f"Facts used: {result.metadata.get('facts_used', 0)}")

    # Verify a statement
    verification = rag.verify_statement("Python is used for machine learning")
    print(f"\nVerification: {verification}")
