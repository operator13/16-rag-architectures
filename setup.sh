#!/bin/bash
# Setup script for RAG Systems Showcase

echo "Setting up RAG Systems Showcase..."
echo

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
echo "Installing dependencies..."
pip install numpy scipy scikit-learn --quiet

echo
echo "Setup complete!"
echo
echo "To run the demos:"
echo "  1. Activate the virtual environment:"
echo "     source venv/bin/activate"
echo
echo "  2. Run demos:"
echo "     python main.py              # Run all demos"
echo "     python main.py standard     # Run specific demo"
echo "     python main.py --list       # List all RAG types"
echo
