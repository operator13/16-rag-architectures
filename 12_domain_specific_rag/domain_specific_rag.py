"""
Domain-Specific RAG Implementation

Custom-tailored for specific industries - like finance, healthcare,
or legal analytics.

Architecture:
1. Domain-specific preprocessing
2. Specialized embeddings
3. Domain ontology integration
4. Industry-specific generation
5. Compliance and validation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import re
from abc import abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from shared.base_rag import BaseRAG, Document, RetrievalResult, GenerationResult
from shared.embeddings import EmbeddingModel
from shared.vector_store import VectorStore
from shared.llm_client import LLMClient


@dataclass
class DomainConfig:
    """Configuration for a specific domain."""
    name: str
    terminology: Dict[str, str] = field(default_factory=dict)
    entity_patterns: List[str] = field(default_factory=list)
    required_disclaimers: List[str] = field(default_factory=list)
    validation_rules: List[callable] = field(default_factory=list)
    system_prompt_additions: str = ""


class DomainSpecificRAG(BaseRAG):
    """
    Base class for domain-specific RAG implementations.

    Features:
    - Domain terminology handling
    - Specialized preprocessing
    - Domain-aware generation
    - Compliance checking

    Subclass this for specific domains.
    """

    def __init__(
        self,
        domain_config: DomainConfig,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        llm_provider: str = "openai",
        use_mock: bool = False
    ):
        super().__init__(
            name=f"{domain_config.name} RAG",
            description=f"Domain-specific RAG for {domain_config.name}"
        )

        backend = "mock" if use_mock else "openai"
        provider = "mock" if use_mock else llm_provider

        self.domain_config = domain_config
        self.embedder = EmbeddingModel(model_name=embedding_model, backend=backend)
        self.vector_store = VectorStore(dimension=self.embedder.dimension)
        self.llm = LLMClient(provider=provider, model=llm_model)
        self.use_mock = use_mock

    def _preprocess_document(self, document: str) -> str:
        """Apply domain-specific preprocessing."""
        processed = document

        # Expand terminology
        for term, expansion in self.domain_config.terminology.items():
            processed = processed.replace(term, f"{term} ({expansion})")

        return processed

    def _extract_domain_entities(self, text: str) -> List[str]:
        """Extract domain-specific entities."""
        entities = []
        for pattern in self.domain_config.entity_patterns:
            matches = re.findall(pattern, text)
            entities.extend(matches)
        return entities

    def _validate_response(self, response: str) -> Dict[str, Any]:
        """Validate response against domain rules."""
        issues = []
        for rule in self.domain_config.validation_rules:
            try:
                if not rule(response):
                    issues.append(f"Failed validation: {rule.__name__}")
            except Exception as e:
                issues.append(f"Validation error: {str(e)}")

        return {
            "valid": len(issues) == 0,
            "issues": issues
        }

    def _add_disclaimers(self, response: str) -> str:
        """Add required domain disclaimers."""
        if self.domain_config.required_disclaimers:
            disclaimers = "\n\n---\n" + "\n".join(self.domain_config.required_disclaimers)
            return response + disclaimers
        return response

    def ingest(
        self,
        documents: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        """Ingest documents with domain preprocessing."""
        if metadata is None:
            metadata = [{} for _ in documents]

        processed_docs = [self._preprocess_document(doc) for doc in documents]
        embeddings = self.embedder.embed_batch(processed_docs)

        docs = []
        for orig, processed, meta in zip(documents, processed_docs, metadata):
            entities = self._extract_domain_entities(orig)
            docs.append(Document(
                content=processed,
                metadata={**meta, "domain_entities": entities}
            ))

        self.vector_store.add(embeddings, docs)
        self.documents.extend(docs)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve with domain awareness."""
        processed_query = self._preprocess_document(query)
        query_entities = self._extract_domain_entities(query)

        query_embedding = self.embedder.embed(processed_query)
        results = self.vector_store.search(query_embedding, top_k * 2)

        # Boost documents with matching entities
        scored_results = []
        for doc, score in results:
            doc_entities = doc.metadata.get("domain_entities", [])
            entity_overlap = len(set(query_entities) & set(doc_entities))
            boosted_score = score + (entity_overlap * 0.1)
            scored_results.append((doc, boosted_score))

        scored_results.sort(key=lambda x: x[1], reverse=True)

        return RetrievalResult(
            documents=[doc for doc, _ in scored_results[:top_k]],
            scores=[score for _, score in scored_results[:top_k]],
            metadata={"query_entities": query_entities}
        )

    def generate(self, query: str, context: List[Document]) -> GenerationResult:
        """Generate domain-appropriate response."""
        context_str = "\n".join(f"- {doc.content[:300]}" for doc in context)

        prompt = f"""Based on the following {self.domain_config.name} context:

{context_str}

Question: {query}

Provide a comprehensive, accurate response appropriate for {self.domain_config.name}."""

        system_prompt = f"""You are an expert {self.domain_config.name} assistant.
Provide accurate, professional responses. Use appropriate terminology.
{self.domain_config.system_prompt_additions}"""

        response = self.llm.generate(prompt, system_prompt=system_prompt)

        # Validate and add disclaimers
        validation = self._validate_response(response.content)
        final_response = self._add_disclaimers(response.content)

        return GenerationResult(
            response=final_response,
            sources=context,
            metadata={"validation": validation}
        )


# ============== Finance Domain ==============

class FinanceRAG(DomainSpecificRAG):
    """Finance-specific RAG implementation."""

    def __init__(self, use_mock: bool = False, **kwargs):
        config = DomainConfig(
            name="Finance",
            terminology={
                "P/E": "Price-to-Earnings ratio",
                "ROI": "Return on Investment",
                "YoY": "Year-over-Year",
                "EBITDA": "Earnings Before Interest, Taxes, Depreciation, and Amortization",
                "AUM": "Assets Under Management"
            },
            entity_patterns=[
                r'\$[\d,]+(?:\.\d{2})?',  # Dollar amounts
                r'\b[A-Z]{1,5}\b',  # Stock tickers
                r'\d+(?:\.\d+)?%',  # Percentages
            ],
            required_disclaimers=[
                "Disclaimer: This is not financial advice. Consult a qualified financial advisor."
            ],
            system_prompt_additions="Always include relevant financial metrics and risk considerations."
        )
        super().__init__(config, use_mock=use_mock, **kwargs)


# ============== Healthcare Domain ==============

class HealthcareRAG(DomainSpecificRAG):
    """Healthcare-specific RAG implementation."""

    def __init__(self, use_mock: bool = False, **kwargs):
        config = DomainConfig(
            name="Healthcare",
            terminology={
                "BP": "Blood Pressure",
                "HR": "Heart Rate",
                "BMI": "Body Mass Index",
                "EMR": "Electronic Medical Record",
                "HIPAA": "Health Insurance Portability and Accountability Act"
            },
            entity_patterns=[
                r'\b(?:mg|mcg|mL|IU)\b',  # Medical units
                r'\b\d+/\d+\b',  # BP readings
                r'ICD-\d+',  # ICD codes
            ],
            required_disclaimers=[
                "Disclaimer: This information is for educational purposes only and is not medical advice.",
                "Always consult with a qualified healthcare professional for medical decisions."
            ],
            system_prompt_additions="Prioritize patient safety. Never provide specific diagnoses or treatment recommendations."
        )
        super().__init__(config, use_mock=use_mock, **kwargs)


# ============== Legal Domain ==============

class LegalRAG(DomainSpecificRAG):
    """Legal-specific RAG implementation."""

    def __init__(self, use_mock: bool = False, **kwargs):
        config = DomainConfig(
            name="Legal",
            terminology={
                "vs.": "versus",
                "et al.": "and others",
                "i.e.": "that is",
                "e.g.": "for example"
            },
            entity_patterns=[
                r'\d+\s+U\.S\.\s+\d+',  # US case citations
                r'\d+\s+F\.\d+d\s+\d+',  # Federal reporter citations
                r'§\s*\d+',  # Section references
            ],
            required_disclaimers=[
                "Disclaimer: This is legal information, not legal advice.",
                "For legal advice, please consult a licensed attorney in your jurisdiction."
            ],
            system_prompt_additions="Cite relevant cases and statutes. Be precise with legal terminology."
        )
        super().__init__(config, use_mock=use_mock, **kwargs)


# Example usage
if __name__ == "__main__":
    # Finance example
    finance_rag = FinanceRAG(use_mock=True)

    finance_docs = [
        "Apple Inc. (AAPL) reported Q4 earnings of $1.29 per share, beating estimates by 5%.",
        "The Federal Reserve raised interest rates by 0.25%, impacting bond yields.",
        "Tesla's P/E ratio of 50x suggests high growth expectations from investors."
    ]
    finance_rag.ingest(finance_docs)

    question = "What is Apple's recent earnings performance?"
    print(f"\n[Finance] Question: {question}")
    result = finance_rag.query(question)
    print(f"Answer: {result.response}\n")

    # Healthcare example
    healthcare_rag = HealthcareRAG(use_mock=True)

    healthcare_docs = [
        "Blood pressure readings above 140/90 mmHg are considered hypertensive.",
        "Regular exercise can reduce cardiovascular disease risk by up to 30%.",
        "Type 2 diabetes management includes diet, exercise, and medication."
    ]
    healthcare_rag.ingest(healthcare_docs)

    question = "What is considered high blood pressure?"
    print(f"[Healthcare] Question: {question}")
    result = healthcare_rag.query(question)
    print(f"Answer: {result.response}\n")

    # Legal example
    legal_rag = LegalRAG(use_mock=True)

    legal_docs = [
        "In Brown vs. Board of Education, 347 U.S. 483, the Supreme Court ruled segregation unconstitutional.",
        "The Fourth Amendment protects against unreasonable searches and seizures.",
        "Contract law requires offer, acceptance, consideration, and mutual assent."
    ]
    legal_rag.ingest(legal_docs)

    question = "What did Brown vs. Board of Education establish?"
    print(f"[Legal] Question: {question}")
    result = legal_rag.query(question)
    print(f"Answer: {result.response}")
