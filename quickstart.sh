#!/bin/bash

# Quickstart script for Mercari Price Prediction API

echo "======================================"
echo "Mercari Price Prediction API Setup"
echo "======================================"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

echo "✓ Python 3 found"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✓ Dependencies installed"

# Download NLTK data
echo "Downloading NLTK data..."
python -c "import nltk; nltk.download('stopwords', quiet=True)"
echo "✓ NLTK data downloaded"

# Check if model exists
if [ -f "models/price_prediction_model.pkl" ]; then
    echo "✓ Model already trained"

    # Start the API
    echo ""
    echo "======================================"
    echo "Starting API server..."
    echo "======================================"
    echo ""
    echo "API will be available at: http://localhost:8000"
    echo "Documentation: http://localhost:8000/docs"
    echo ""
    echo "Press Ctrl+C to stop the server"
    echo ""

    python api/main.py
else
    echo ""
    echo "⚠ Model not found"
    echo ""
    echo "To train the model, run:"
    echo "  python train_model.py --data data/train.tsv --sample 0.3"
    echo ""
    echo "To start the API after training:"
    echo "  python api/main.py"
    echo ""
    echo "Or simply run this script again after training."
fi
