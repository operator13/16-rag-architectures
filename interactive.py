#!/usr/bin/env python3
"""
Interactive RAG Query Tool

Ask your own questions to any of the 16 RAG systems!
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import RAG implementations
from importlib.util import spec_from_file_location, module_from_spec

def load_rag_class(folder_name, class_name):
    """Dynamically load a RAG class."""
    module_path = PROJECT_ROOT / folder_name / f"{folder_name.split('_', 1)[1]}.py"
    spec = spec_from_file_location(class_name, module_path)
    module = module_from_spec(spec)
    sys.modules[class_name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


# Sample documents - you can modify these!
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
    They enable fast nearest-neighbor search for RAG applications.""",

    """Large Language Models (LLMs) like GPT-4 and Claude are trained on vast
    amounts of text data. They can understand and generate human-like text,
    making them ideal for RAG generation components.""",

    """Embeddings are dense vector representations of text that capture semantic
    meaning. Similar texts have similar embeddings, enabling semantic search
    rather than just keyword matching.""",

    """Python is the dominant language for AI/ML development, with libraries
    like TensorFlow, PyTorch, scikit-learn, and transformers providing
    powerful tools for building intelligent systems."""
]

RAG_TYPES = {
    "1": ("Standard RAG", "01_standard_rag", "StandardRAG"),
    "2": ("Agentic RAG", "02_agentic_rag", "AgenticRAG"),
    "3": ("Graph RAG", "03_graph_rag", "GraphRAG"),
    "4": ("Modular RAG", "04_modular_rag", "ModularRAG"),
    "5": ("Memory-Augmented RAG", "05_memory_augmented_rag", "MemoryAugmentedRAG"),
    "6": ("Multi-Modal RAG", "06_multimodal_rag", "MultiModalRAG"),
    "7": ("Federated RAG", "07_federated_rag", "FederatedRAG"),
    "8": ("Streaming RAG", "08_streaming_rag", "StreamingRAG"),
    "9": ("ODQA RAG", "09_odqa_rag", "ODQARAG"),
    "10": ("Contextual Retrieval RAG", "10_contextual_retrieval_rag", "ContextualRetrievalRAG"),
    "11": ("Knowledge-Enhanced RAG", "11_knowledge_enhanced_rag", "KnowledgeEnhancedRAG"),
    "12": ("Domain-Specific RAG", "12_domain_specific_rag", "DomainSpecificRAG"),
    "13": ("Hybrid RAG", "13_hybrid_rag", "HybridRAG"),
    "14": ("Self-RAG", "14_self_rag", "SelfRAG"),
    "15": ("HyDE RAG", "15_hyde_rag", "HyDERAG"),
    "16": ("Recursive RAG", "16_recursive_rag", "RecursiveRAG"),
}


def print_header():
    """Print welcome header."""
    print("\n" + "="*60)
    print("   INTERACTIVE RAG QUERY TOOL")
    print("   Ask Your Own Questions!")
    print("="*60 + "\n")


def select_rag_type():
    """Let user select a RAG type."""
    print("Available RAG Types:")
    print("-" * 40)
    for key, (name, _, _) in RAG_TYPES.items():
        print(f"  {key:2}. {name}")
    print("-" * 40)

    while True:
        choice = input("\nSelect RAG type (1-16) or 'q' to quit: ").strip()
        if choice.lower() == 'q':
            return None
        if choice in RAG_TYPES:
            return choice
        print("Invalid choice. Please select 1-16.")


def select_mode():
    """Select mock or real API mode."""
    print("\nAPI Mode:")
    print("  1. Mock mode (no API key needed)")
    print("  2. Real API mode (uses OpenAI)")

    while True:
        choice = input("\nSelect mode (1-2): ").strip()
        if choice == "1":
            return True  # use_mock=True
        elif choice == "2":
            # Check for API key
            load_dotenv()
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key or api_key == "your_openai_api_key_here":
                print("\n⚠️  No API key found in .env file")
                print("Falling back to mock mode...")
                return True
            print("✅ Using real API calls\n")
            return False  # use_mock=False
        print("Invalid choice. Please select 1 or 2.")


def initialize_rag(rag_type_key, use_mock):
    """Initialize the selected RAG system."""
    name, folder, class_name = RAG_TYPES[rag_type_key]

    print(f"\nInitializing {name}...")

    # Load the RAG class
    RAGClass = load_rag_class(folder, class_name)

    # Initialize with appropriate parameters
    if class_name == "MemoryAugmentedRAG":
        rag = RAGClass(use_mock=use_mock)
        rag.start_session("interactive_user")
    else:
        rag = RAGClass(use_mock=use_mock)

    # Ingest sample documents
    print("Loading knowledge base...")
    rag.ingest(SAMPLE_DOCS)

    print(f"✅ {name} ready!\n")
    return rag, name


def query_rag(rag, rag_name):
    """Interactive query loop."""
    print(f"\nYou're now chatting with {rag_name}")
    print("Type your questions below (or 'quit' to exit, 'change' to switch RAG type)\n")

    while True:
        question = input("Your question: ").strip()

        if not question:
            continue

        if question.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye!")
            return 'quit'

        if question.lower() == 'change':
            return 'change'

        print("\nThinking...\n")

        try:
            # Query the RAG system
            result = rag.query(question)

            print("-" * 60)
            print(f"Answer:\n{result.response}")
            print("-" * 60)

            # Show metadata if available
            if result.metadata:
                if 'refinement_iterations' in result.metadata:
                    print(f"\n(Refined {result.metadata['refinement_iterations']} times)")
                if 'reasoning_steps' in result.metadata:
                    print(f"\n(Used {result.metadata['reasoning_steps']} reasoning steps)")
                if 'iterations' in result.metadata:
                    print(f"\n(Agent iterations: {result.metadata['iterations']})")

            print()

        except Exception as e:
            print(f"\n⚠️  Error: {str(e)}\n")
            print("Try rephrasing your question or switch to a different RAG type.\n")


def main():
    """Main interactive loop."""
    print_header()

    while True:
        # Select RAG type
        rag_type_key = select_rag_type()
        if rag_type_key is None:
            print("\nGoodbye!")
            break

        # Select mode
        use_mock = select_mode()

        # Initialize RAG
        rag, rag_name = initialize_rag(rag_type_key, use_mock)

        # Query loop
        action = query_rag(rag, rag_name)

        if action == 'quit':
            break
        # If 'change', loop continues to select new RAG type


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        sys.exit(0)
