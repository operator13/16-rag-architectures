# RAG Systems Showcase

A comprehensive, production-ready collection of **16 different Retrieval-Augmented Generation (RAG) architectures**, each demonstrating unique approaches to combining retrieval and generation for various use cases.

**✨ Key Features:**
- 🎯 All 16 RAG types fully implemented and working
- 🔧 Works in **mock mode** (no API key needed) or **real mode** (OpenAI API)
- 💬 **Interactive tool** - ask your own questions to any RAG type
- 🎓 Educational code with detailed explanations
- 🚀 Production-ready shared utilities
- 📊 Compare different RAG approaches side-by-side

## Overview

| # | RAG Type | Description | Best For |
|---|----------|-------------|----------|
| 1 | **Standard RAG** | Foundation combining retrieval and generation | Question answering, knowledge synthesis |
| 2 | **Agentic RAG** | Autonomous retrieval with tool-based reasoning | Dynamic assistants, complex workflows |
| 3 | **Graph RAG** | Knowledge graph-based relational reasoning | Law, medicine, semantic search |
| 4 | **Modular RAG** | Independent retrieval/reasoning/generation components | Scalable, collaborative AI workflows |
| 5 | **Memory-Augmented RAG** | Persistent external memory for context retention | Long-term chatbots, personalization |
| 6 | **Multi-Modal RAG** | Processes text, images, and audio together | Video summarization, captioning |
| 7 | **Federated RAG** | Privacy-preserving decentralized retrieval | Healthcare, secure enterprise |
| 8 | **Streaming RAG** | Real-time retrieval and generation | Financial dashboards, live feeds |
| 9 | **ODQA RAG** | Open-domain question answering at scale | Search engines, virtual assistants |
| 10 | **Contextual Retrieval RAG** | Session-level awareness | Conversational AI, customer support |
| 11 | **Knowledge-Enhanced RAG** | Structured domain data integration | Legal, educational applications |
| 12 | **Domain-Specific RAG** | Industry-tailored retrieval | Finance, healthcare, legal analytics |
| 13 | **Hybrid RAG** | Multiple retrieval approaches combined | High-precision structured/unstructured data |
| 14 | **Self-RAG** | Self-reflection for answer refinement | Fact-checking, autonomous reasoning |
| 15 | **HyDE RAG** | Hypothetical document embeddings | Complex/niche query contexts |
| 16 | **Recursive RAG** | Multi-step retrieval-generation loops | Advanced problem-solving, reasoning chains |

## Project Structure

```
RAG/
├── README.md                      # This file
├── QUICKSTART.md                  # Quick start guide
├── requirements.txt               # Python dependencies
├── setup.sh                       # Automated setup script
├── .env.example                   # Environment variables template
│
├── main.py                        # Demo runner for all RAG types
├── interactive.py                 # 🆕 Interactive Q&A tool
│
├── shared/                        # Production-ready shared utilities
│   ├── base_rag.py               # Base RAG class
│   ├── embeddings.py             # Embedding utilities (OpenAI, local, mock)
│   ├── vector_store.py           # Vector storage (in-memory, ChromaDB)
│   └── llm_client.py             # LLM interface (OpenAI, Anthropic, Ollama, mock)
│
├── data/
│   └── sample_documents/         # Sample data for demos
│
└── [16 RAG implementations]
    ├── 01_standard_rag/
    ├── 02_agentic_rag/
    ├── 03_graph_rag/
    ├── 04_modular_rag/
    ├── 05_memory_augmented_rag/
    ├── 06_multimodal_rag/
    ├── 07_federated_rag/
    ├── 08_streaming_rag/
    ├── 09_odqa_rag/
    ├── 10_contextual_retrieval_rag/
    ├── 11_knowledge_enhanced_rag/
    ├── 12_domain_specific_rag/
    ├── 13_hybrid_rag/
    ├── 14_self_rag/
    ├── 15_hyde_rag/
    └── 16_recursive_rag/
```

## Installation

### Quick Setup (Recommended)

```bash
# Navigate to project directory
cd RAG

# Run automated setup script
./setup.sh

# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies
pip install --upgrade pip
pip install numpy scipy scikit-learn python-dotenv

# For real API calls (optional)
pip install openai anthropic

# For advanced features (optional)
pip install chromadb transformers torch Pillow
```

### API Key Setup (For Real API Calls)

```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY=sk-your-key-here
```

**Note:** All demos work in **mock mode** without API keys. Use `--real` flag to enable actual LLM calls.

## Usage

### 🆕 Interactive Mode (Ask Your Own Questions!)

```bash
# Run interactive Q&A tool
python interactive.py

# Then:
# 1. Choose a RAG type (1-16)
# 2. Select mock or real API mode
# 3. Ask unlimited questions!
```

**Example Session:**
```
Select RAG type: 14              # Choose Self-RAG
Select mode: 2                   # Use real API
Your question: What is the difference between AI and ML?
[Detailed answer with self-reflection...]

Your question: How do embeddings work?
[Another detailed answer...]

Your question: quit              # Exit
```

### Demo Mode (Pre-defined Examples)

```bash
# Mock mode (no API key needed)
python main.py                   # Run all 16 demos
python main.py standard          # Run specific demo
python main.py --list            # List all types

# Real API mode (requires API key in .env)
python main.py standard --real   # Use actual OpenAI API
python main.py self --real       # Self-RAG with real API
python main.py --real            # All demos with real API
```

### Running Individual Implementations

```bash
# Each RAG type can run standalone
python 01_standard_rag/standard_rag.py
python 14_self_rag/self_rag.py
python 16_recursive_rag/recursive_rag.py
```

## Available RAG Types

Quick reference for `python main.py [type]`:

| Command | RAG Type | Key Feature |
|---------|----------|-------------|
| `standard` | Standard RAG | Foundation architecture |
| `agentic` | Agentic RAG | Autonomous tool use |
| `graph` | Graph RAG | Knowledge graphs |
| `modular` | Modular RAG | Pluggable components |
| `memory` | Memory-Augmented | Persistent context |
| `multimodal` | Multi-Modal | Images/audio/video |
| `federated` | Federated RAG | Privacy-preserving |
| `streaming` | Streaming RAG | Real-time processing |
| `odqa` | ODQA RAG | Large-scale Q&A |
| `contextual` | Contextual Retrieval | Conversation-aware |
| `knowledge` | Knowledge-Enhanced | Structured facts |
| `domain` | Domain-Specific | Finance/Healthcare/Legal |
| `hybrid` | Hybrid RAG | Multiple retrieval methods |
| `self` | Self-RAG | Self-reflection |
| `hyde` | HyDE RAG | Hypothetical docs |
| `recursive` | Recursive RAG | Multi-step reasoning |

## Architecture Details

### Shared Utilities

All RAG implementations use production-ready shared components:

**`BaseRAG`** - Abstract base class
- Standardized interface: `ingest()`, `retrieve()`, `generate()`, `query()`
- Document and result data classes
- Extensible for custom RAG types

**`EmbeddingModel`** - Flexible embedding layer
- OpenAI: `text-embedding-3-small`, `text-embedding-3-large`
- Sentence Transformers (local)
- Mock mode for testing
- Batch processing support

**`VectorStore`** - Multiple backends
- In-memory store with persistence
- ChromaDB integration
- Metadata filtering
- Cosine similarity search

**`LLMClient`** - Unified LLM interface
- OpenAI (GPT-4, GPT-3.5)
- Anthropic (Claude)
- Ollama (local models)
- Mock mode
- Streaming support

### Retrieval Strategies

| Strategy | RAG Types | Description |
|----------|-----------|-------------|
| **Dense** | Standard, Agentic, Memory | Semantic similarity via embeddings |
| **Sparse** | Hybrid, ODQA | Keyword matching (BM25, TF-IDF) |
| **Graph** | Graph, Knowledge-Enhanced | Entity relationships and paths |
| **Multi-source** | Federated, Modular | Distributed or pluggable retrieval |

### Generation Strategies

| Strategy | RAG Types | Description |
|----------|-----------|-------------|
| **Single-pass** | Standard, Streaming | One retrieval → one generation |
| **Iterative** | Self-RAG, Recursive | Multiple rounds with refinement |
| **Agent-driven** | Agentic, Modular | Autonomous decision-making |
| **Hypothetical** | HyDE | Generate ideal docs first |

## Example Output

### Mock Mode (No API Key)
```bash
$ python main.py standard

Question: What is RAG and how does it work?
Answer: [Mock response to: Based on the following context...]
```

### Real API Mode (With OpenAI Key)
```bash
$ python main.py self --real

Question: How does RAG reduce hallucinations?
Answer: Retrieval-Augmented Generation (RAG) reduces hallucinations through:

1. **Access to External Knowledge**: RAG retrieves relevant documents from
   a knowledge base, grounding responses in factual information rather than
   relying solely on the model's training data.

2. **Contextual Relevance**: By providing directly pertinent context, RAG
   helps the model focus on accurate information aligned with the query.

3. **Fine-Tuning with Real Data**: RAG can be trained on datasets emphasizing
   factual correctness...

[5 detailed points with comprehensive explanation]

(Refined 1 times)
```

## Requirements

- **Python**: 3.9 or higher
- **Core Dependencies**: numpy, scipy, scikit-learn, python-dotenv
- **Optional (for real API)**: openai, anthropic
- **Optional (advanced)**: chromadb, transformers, torch, Pillow

See `requirements.txt` for complete list.

## Key Features

### 🎯 Mock Mode vs Real API Mode

**Mock Mode** (Default)
- No API keys required
- Instant responses
- Perfect for learning and testing
- Demonstrates architecture without costs

**Real API Mode** (--real flag)
- Uses actual OpenAI GPT-4o-mini
- Real embeddings and generation
- Production-quality responses
- Requires API key in `.env`

### 💡 Educational Code

Every implementation includes:
- Detailed docstrings explaining the architecture
- Step-by-step comments
- Example usage in `if __name__ == "__main__"`
- Best practices and design patterns

### 🔧 Production-Ready

- Type hints throughout
- Error handling
- Configurable parameters
- Extensible base classes
- Clean separation of concerns

## Use Cases by RAG Type

**Question Answering**: Standard, ODQA, Self-RAG
**Conversational AI**: Contextual, Memory-Augmented
**Research & Analysis**: Recursive, Graph, Knowledge-Enhanced
**Real-time Systems**: Streaming, Federated
**Enterprise**: Modular, Hybrid, Domain-Specific
**Multi-media**: Multi-Modal
**Complex Reasoning**: Agentic, Recursive, Self-RAG
**Privacy-Critical**: Federated

## Detailed Documentation

- **QUICKSTART.md**: Step-by-step beginner guide
- **requirements.txt**: Complete dependency list
- **setup.sh**: Automated environment setup
- **.env.example**: Environment variables template

Each RAG implementation folder contains:
- `__init__.py`: Package exports
- `[name]_rag.py`: Full implementation with examples

## Contributing

This is an educational showcase. Feel free to:
- Extend existing RAG types
- Add new RAG architectures
- Improve shared utilities
- Add more example use cases

## Troubleshooting

**"No module named 'numpy'"**
```bash
source venv/bin/activate  # Activate virtual environment first
```

**"OpenAI API key not found"**
```bash
cp .env.example .env      # Create .env file
# Then edit .env and add: OPENAI_API_KEY=sk-your-key-here
```

**"Mock response" instead of real answer**
```bash
python main.py standard --real  # Add --real flag
```

**Permission denied: ./setup.sh**
```bash
chmod +x setup.sh         # Make executable
```

## Performance & Costs

**Mock Mode**: Free, instant responses
**Real API Mode** (typical costs per query):
- Embeddings (text-embedding-3-small): ~$0.0001
- Generation (gpt-4o-mini): ~$0.001-0.01
- Total per query: <$0.02

Running all 16 demos with real API: ~$0.30

## Architecture Comparison

### By Complexity
- ⭐ **Simple**: Standard, Modular, Memory
- ⭐⭐ **Moderate**: Contextual, Hybrid, Domain-Specific
- ⭐⭐⭐ **Advanced**: Graph, ODQA, Self, HyDE, Agentic
- ⭐⭐⭐⭐ **Expert**: Federated, Multi-Modal, Recursive

### By Use Case
- **Learning RAG**: Start with Standard → Self → Hybrid
- **Production Systems**: Modular → Hybrid → Domain-Specific
- **Research**: Graph → Knowledge-Enhanced → Recursive
- **Conversational**: Contextual → Memory-Augmented
- **Enterprise**: Modular → Federated → Domain-Specific

## License

MIT License - Free for educational and commercial use.

## Acknowledgments

Based on the RAG taxonomy from the Twitter post showcasing 16 different RAG architectures. Implementations are production-ready with educational focus.

---

**Ready to explore?**

```bash
./setup.sh                    # One-time setup
source venv/bin/activate      # Activate environment
python interactive.py         # Start asking questions!
```

Or see **QUICKSTART.md** for detailed walkthrough.
