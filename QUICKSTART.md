# Quick Start Guide

Get started with the RAG Systems Showcase in 3 easy steps!

## Step 1: Setup (One-time)

```bash
# Navigate to the project directory
cd /Users/oantazo/Desktop/RAG

# Run the setup script
./setup.sh

# Or manually create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install numpy scipy scikit-learn
```

## Step 2: Activate Virtual Environment

**Every time you want to run the demos**, activate the virtual environment first:

```bash
source venv/bin/activate
```

You should see `(venv)` appear in your terminal prompt.

## Step 3: Run Demos

```bash
# See all available RAG types
python main.py --list

# Run a specific RAG demo
python main.py standard

# Run all 16 demos
python main.py
```

## Examples

### Run Standard RAG
```bash
source venv/bin/activate
python main.py standard
```

### Run Multiple Types
```bash
source venv/bin/activate
python main.py standard
python main.py agentic
python main.py graph
```

### Run All Demos
```bash
source venv/bin/activate
python main.py
```

## Deactivate Virtual Environment

When you're done:

```bash
deactivate
```

## Troubleshooting

### Error: "No module named 'numpy'"
**Solution**: Activate the virtual environment first
```bash
source venv/bin/activate
```

### Error: "command not found: python"
**Solution**: Use python3 instead
```bash
python3 main.py standard
```

### Permission denied: ./setup.sh
**Solution**: Make it executable
```bash
chmod +x setup.sh
./setup.sh
```

## What's Next?

- All demos run in **mock mode** by default (no API keys needed)
- To use real LLMs, add your API keys to `.env` file
- Each implementation includes detailed docstrings and examples
- Check individual RAG folders for standalone examples

## Project Structure

```
RAG/
├── main.py              # Main demo runner
├── setup.sh             # Setup script
├── 01_standard_rag/     # Each RAG implementation
├── 02_agentic_rag/
├── ...                  # 16 total implementations
└── shared/              # Common utilities
```

Enjoy exploring 16 different RAG architectures!
