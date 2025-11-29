#!/usr/bin/env python3
"""
RAG Systems Showcase - Main Runner

This script demonstrates all 16 RAG system types with sample data.
Run with: python main.py [rag_type]

Examples:
    python main.py              # Run all RAG demos
    python main.py standard     # Run Standard RAG demo
    python main.py --list       # List all available RAG types
"""

import sys
import os
import argparse
import importlib.util
from pathlib import Path
from typing import Dict, Callable, Any

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Global flag for API mode (set by command line argument)
USE_REAL_API = False

# Sample documents for demonstrations
SAMPLE_DOCS = [
    """Artificial Intelligence (AI) is the simulation of human intelligence
    processes by machines. These processes include learning, reasoning, and
    self-correction. AI can be categorized as narrow AI or general AI.""",

    """Machine Learning is a subset of AI that enables systems to learn from
    experience without being explicitly programmed. Deep learning uses neural
    networks with many layers to extract features from data.""",

    """Natural Language Processing (NLP) helps computers understand human
    language. Applications include translation, sentiment analysis, chatbots,
    and question-answering systems like RAG.""",

    """Retrieval-Augmented Generation (RAG) combines information retrieval with
    text generation. It retrieves relevant documents and uses them to generate
    accurate, grounded responses, reducing hallucinations.""",

    """Vector databases store embeddings for efficient similarity search.
    Popular options include Pinecone, Weaviate, Milvus, and ChromaDB.
    They enable fast nearest-neighbor search for RAG applications."""
]

SAMPLE_METADATA = [
    {"source": "AI Overview", "topic": "AI"},
    {"source": "ML Guide", "topic": "ML"},
    {"source": "NLP Introduction", "topic": "NLP"},
    {"source": "RAG Explanation", "topic": "RAG"},
    {"source": "Vector DB Guide", "topic": "Databases"}
]


def load_module_from_path(module_path: str, module_name: str) -> Any:
    """Dynamically load a module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def demo_standard_rag():
    """Demonstrate Standard RAG."""
    module_path = PROJECT_ROOT / "01_standard_rag" / "standard_rag.py"
    module = load_module_from_path(str(module_path), "standard_rag")
    StandardRAG = module.StandardRAG

    print("\n" + "="*60)
    print("1. STANDARD RAG")
    print("="*60)
    print("The foundation of all RAG systems.\n")

    rag = StandardRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What is RAG and how does it work?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_agentic_rag():
    """Demonstrate Agentic RAG."""
    module_path = PROJECT_ROOT / "02_agentic_rag" / "agentic_rag.py"
    module = load_module_from_path(str(module_path), "agentic_rag")
    AgenticRAG = module.AgenticRAG

    print("\n" + "="*60)
    print("2. AGENTIC RAG")
    print("="*60)
    print("Autonomous retrieval with tool-based reasoning.\n")

    rag = AgenticRAG(use_mock=not USE_REAL_API, max_iterations=3)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "Compare machine learning and deep learning"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Agent iterations: {result.metadata.get('iterations', 0)}\n")


def demo_graph_rag():
    """Demonstrate Graph RAG."""
    module_path = PROJECT_ROOT / "03_graph_rag" / "graph_rag.py"
    module = load_module_from_path(str(module_path), "graph_rag")
    GraphRAG = module.GraphRAG

    print("\n" + "="*60)
    print("3. GRAPH RAG")
    print("="*60)
    print("Knowledge graph-based relational reasoning.\n")

    rag = GraphRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "How are AI and Machine Learning related?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_modular_rag():
    """Demonstrate Modular RAG."""
    module_path = PROJECT_ROOT / "04_modular_rag" / "modular_rag.py"
    module = load_module_from_path(str(module_path), "modular_rag")
    ModularRAG = module.ModularRAG

    print("\n" + "="*60)
    print("4. MODULAR RAG")
    print("="*60)
    print("Independent, pluggable components.\n")

    rag = ModularRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What are vector databases used for?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Pipeline: {result.metadata.get('pipeline', [])}\n")


def demo_memory_augmented_rag():
    """Demonstrate Memory-Augmented RAG."""
    module_path = PROJECT_ROOT / "05_memory_augmented_rag" / "memory_augmented_rag.py"
    module = load_module_from_path(str(module_path), "memory_augmented_rag")
    MemoryAugmentedRAG = module.MemoryAugmentedRAG

    print("\n" + "="*60)
    print("5. MEMORY-AUGMENTED RAG")
    print("="*60)
    print("Persistent memory for context retention.\n")

    rag = MemoryAugmentedRAG(use_mock=not USE_REAL_API)
    rag.start_session("demo_user")
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)
    rag.remember("User is interested in practical AI applications", importance=0.8)

    question = "How can I apply NLP in my projects?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Memories used: {result.metadata.get('memories_in_context', 0)}\n")


def demo_multimodal_rag():
    """Demonstrate Multi-Modal RAG."""
    module_path = PROJECT_ROOT / "06_multimodal_rag" / "multimodal_rag.py"
    module = load_module_from_path(str(module_path), "multimodal_rag")
    MultiModalRAG = module.MultiModalRAG

    print("\n" + "="*60)
    print("6. MULTI-MODAL RAG")
    print("="*60)
    print("Processes text, images, and audio together.\n")

    rag = MultiModalRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What is AI?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_federated_rag():
    """Demonstrate Federated RAG."""
    module_path = PROJECT_ROOT / "07_federated_rag" / "federated_rag.py"
    module = load_module_from_path(str(module_path), "federated_rag")
    FederatedRAG = module.FederatedRAG

    print("\n" + "="*60)
    print("7. FEDERATED RAG")
    print("="*60)
    print("Privacy-preserving decentralized retrieval.\n")

    rag = FederatedRAG(use_mock=not USE_REAL_API)
    rag.register_node("node_a", "Research Node")
    rag.register_node("node_b", "Enterprise Node")
    rag.ingest_to_node("node_a", SAMPLE_DOCS[:3])
    rag.ingest_to_node("node_b", SAMPLE_DOCS[3:])

    question = "What is RAG?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_streaming_rag():
    """Demonstrate Streaming RAG."""
    module_path = PROJECT_ROOT / "08_streaming_rag" / "streaming_rag.py"
    module = load_module_from_path(str(module_path), "streaming_rag")
    StreamingRAG = module.StreamingRAG

    print("\n" + "="*60)
    print("8. STREAMING RAG")
    print("="*60)
    print("Real-time retrieval and generation.\n")

    rag = StreamingRAG(use_mock=not USE_REAL_API)
    rag.start_stream()
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What is deep learning?"
    print(f"Question: {question}")
    print("Streaming Answer: ", end="", flush=True)

    for chunk in rag.stream_query(question):
        print(chunk, end="", flush=True)
    print("\n")

    rag.stop_stream()


def demo_odqa_rag():
    """Demonstrate ODQA RAG."""
    module_path = PROJECT_ROOT / "09_odqa_rag" / "odqa_rag.py"
    module = load_module_from_path(str(module_path), "odqa_rag")
    ODQARAG = module.ODQARAG

    print("\n" + "="*60)
    print("9. ODQA RAG (Open-Domain QA)")
    print("="*60)
    print("Large-scale open-domain question answering.\n")

    rag = ODQARAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What is NLP used for?"
    result = rag.answer_question(question)

    print(f"Question: {question}")
    print(f"Answer: {result['generated_answer']}\n")


def demo_contextual_retrieval_rag():
    """Demonstrate Contextual Retrieval RAG."""
    module_path = PROJECT_ROOT / "10_contextual_retrieval_rag" / "contextual_retrieval_rag.py"
    module = load_module_from_path(str(module_path), "contextual_retrieval_rag")
    ContextualRetrievalRAG = module.ContextualRetrievalRAG

    print("\n" + "="*60)
    print("10. CONTEXTUAL RETRIEVAL RAG")
    print("="*60)
    print("Session-level awareness for conversations.\n")

    rag = ContextualRetrievalRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    session_id = "demo_session"
    response1 = rag.chat("What is machine learning?", session_id)
    print(f"Q: What is machine learning?")
    print(f"A: {response1}\n")

    response2 = rag.chat("How does it relate to AI?", session_id)
    print(f"Q: How does it relate to AI?")
    print(f"A: {response2}\n")


def demo_knowledge_enhanced_rag():
    """Demonstrate Knowledge-Enhanced RAG."""
    module_path = PROJECT_ROOT / "11_knowledge_enhanced_rag" / "knowledge_enhanced_rag.py"
    module = load_module_from_path(str(module_path), "knowledge_enhanced_rag")
    KnowledgeEnhancedRAG = module.KnowledgeEnhancedRAG

    print("\n" + "="*60)
    print("11. KNOWLEDGE-ENHANCED RAG")
    print("="*60)
    print("Structured domain data integration.\n")

    rag = KnowledgeEnhancedRAG(use_mock=not USE_REAL_API)
    rag.add_fact("RAG", "combines", "retrieval and generation")
    rag.add_fact("Machine Learning", "is a subset of", "AI")
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What does RAG combine?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Facts used: {result.metadata.get('facts_used', 0)}\n")


def demo_domain_specific_rag():
    """Demonstrate Domain-Specific RAG."""
    module_path = PROJECT_ROOT / "12_domain_specific_rag" / "domain_specific_rag.py"
    module = load_module_from_path(str(module_path), "domain_specific_rag")
    FinanceRAG = module.FinanceRAG

    print("\n" + "="*60)
    print("12. DOMAIN-SPECIFIC RAG")
    print("="*60)
    print("Custom-tailored for specific industries.\n")

    rag = FinanceRAG(use_mock=not USE_REAL_API)
    docs = [
        "Tech stocks showed 5% YoY growth with strong P/E ratios.",
        "The Federal Reserve maintained interest rates at 5.25%."
    ]
    rag.ingest(docs)

    question = "How are tech stocks performing?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_hybrid_rag():
    """Demonstrate Hybrid RAG."""
    module_path = PROJECT_ROOT / "13_hybrid_rag" / "hybrid_rag.py"
    module = load_module_from_path(str(module_path), "hybrid_rag")
    HybridRAG = module.HybridRAG

    print("\n" + "="*60)
    print("13. HYBRID RAG")
    print("="*60)
    print("Multiple retrieval approaches combined.\n")

    rag = HybridRAG(use_mock=not USE_REAL_API)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "What is the relationship between AI and NLP?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Methods: {result.metadata.get('methods_used', [])}\n")


def demo_self_rag():
    """Demonstrate Self-RAG."""
    module_path = PROJECT_ROOT / "14_self_rag" / "self_rag.py"
    module = load_module_from_path(str(module_path), "self_rag")
    SelfRAG = module.SelfRAG

    print("\n" + "="*60)
    print("14. SELF-RAG")
    print("="*60)
    print("Self-reflection for answer refinement.\n")

    rag = SelfRAG(use_mock=not USE_REAL_API, max_refinements=2)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "How does RAG reduce hallucinations?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Refinement iterations: {result.metadata.get('refinement_iterations', 0)}\n")


def demo_hyde_rag():
    """Demonstrate HyDE RAG."""
    module_path = PROJECT_ROOT / "15_hyde_rag" / "hyde_rag.py"
    module = load_module_from_path(str(module_path), "hyde_rag")
    HyDERAG = module.HyDERAG

    print("\n" + "="*60)
    print("15. HyDE RAG")
    print("="*60)
    print("Hypothetical document embeddings for retrieval.\n")

    rag = HyDERAG(use_mock=not USE_REAL_API, num_hypotheses=2)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "How do machines learn from data?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}\n")


def demo_recursive_rag():
    """Demonstrate Recursive RAG."""
    module_path = PROJECT_ROOT / "16_recursive_rag" / "recursive_rag.py"
    module = load_module_from_path(str(module_path), "recursive_rag")
    RecursiveRAG = module.RecursiveRAG

    print("\n" + "="*60)
    print("16. RECURSIVE RAG")
    print("="*60)
    print("Multi-step retrieval-generation loops.\n")

    rag = RecursiveRAG(use_mock=not USE_REAL_API, max_steps=2)
    rag.ingest(SAMPLE_DOCS, SAMPLE_METADATA)

    question = "How are AI, ML, and NLP connected?"
    result = rag.query(question)

    print(f"Question: {question}")
    print(f"Answer: {result.response}")
    print(f"Reasoning steps: {result.metadata.get('reasoning_steps', 0)}\n")


# Map of RAG types to demo functions
RAG_DEMOS: Dict[str, Callable] = {
    "standard": demo_standard_rag,
    "agentic": demo_agentic_rag,
    "graph": demo_graph_rag,
    "modular": demo_modular_rag,
    "memory": demo_memory_augmented_rag,
    "multimodal": demo_multimodal_rag,
    "federated": demo_federated_rag,
    "streaming": demo_streaming_rag,
    "odqa": demo_odqa_rag,
    "contextual": demo_contextual_retrieval_rag,
    "knowledge": demo_knowledge_enhanced_rag,
    "domain": demo_domain_specific_rag,
    "hybrid": demo_hybrid_rag,
    "self": demo_self_rag,
    "hyde": demo_hyde_rag,
    "recursive": demo_recursive_rag,
}


def main():
    parser = argparse.ArgumentParser(
        description="RAG Systems Showcase - Demonstrate all 16 RAG types"
    )
    parser.add_argument(
        "rag_type",
        nargs="?",
        choices=list(RAG_DEMOS.keys()) + ["all"],
        default="all",
        help="Which RAG type to demonstrate (default: all)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available RAG types"
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use real API calls instead of mock mode (requires API key in .env)"
    )

    args = parser.parse_args()

    # Store in global for demo functions to access
    global USE_REAL_API
    USE_REAL_API = args.real

    if args.real:
        # Load environment variables
        from dotenv import load_dotenv
        load_dotenv()

        import os
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "your_openai_api_key_here":
            print("\n⚠️  Warning: OPENAI_API_KEY not found in .env file")
            print("Please add your API key to .env file:")
            print("  OPENAI_API_KEY=sk-your-key-here")
            print("\nRunning in mock mode instead...\n")
            USE_REAL_API = False
        else:
            print(f"\n✅ Using real API calls (OpenAI)\n")

    if args.list:
        print("\nAvailable RAG Types:")
        print("-" * 40)
        for i, (name, _) in enumerate(RAG_DEMOS.items(), 1):
            print(f"  {i:2}. {name}")
        print("\nRun with: python main.py <rag_type>")
        print("Run all:  python main.py all")
        return

    print("\n" + "="*60)
    print("   RAG SYSTEMS SHOWCASE")
    print("   16 Different RAG Architectures")
    print("="*60)

    if args.rag_type == "all":
        for name, demo in RAG_DEMOS.items():
            try:
                demo()
            except Exception as e:
                print(f"Error in {name} demo: {e}\n")
    else:
        try:
            RAG_DEMOS[args.rag_type]()
        except Exception as e:
            print(f"Error running {args.rag_type} demo: {e}")

    print("\n" + "="*60)
    print("   Demo Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
