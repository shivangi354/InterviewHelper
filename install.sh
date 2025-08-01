#!/bin/bash

# Interview Helper Installation Script

echo "🚀 Installing Interview Helper..."

# Check if Python 3.8+ is installed
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    echo "✅ Python $python_version found"
else
    echo "❌ Python 3.8+ is required. Found: $python_version"
    exit 1
fi

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Install spaCy model
echo "🧠 Installing spaCy model..."
python -m spacy download en_core_web_sm

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p logs
mkdir -p data/audio
mkdir -p data/transcripts
mkdir -p data/models

# Set up environment variables
echo "🔐 Setting up environment variables..."
if [ ! -f .env ]; then
    cat > .env << EOF
# Interview Helper Environment Variables
# Add your API keys here

# OpenAI API Key (required for LLM functionality)
# OPENAI_API_KEY=your_openai_api_key_here

# HuggingFace Token (required for speaker diarization)
# HUGGINGFACE_TOKEN=your_huggingface_token_here

# Optional: Override default settings
# AUDIO_SAMPLE_RATE=16000
# UI_HOST=localhost
# UI_PORT=5000
# LOG_LEVEL=INFO
EOF
    echo "✅ Created .env file. Please add your API keys."
else
    echo "ℹ️  .env file already exists."
fi

echo ""
echo "🎉 Installation complete!"
echo ""
echo "Next steps:"
echo "1. Add your API keys to the .env file:"
echo "   - OPENAI_API_KEY for LLM functionality"
echo "   - HUGGINGFACE_TOKEN for speaker diarization"
echo ""
echo "2. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "3. Run the application:"
echo "   python main.py"
echo ""
echo "4. Or try the basic usage example:"
echo "   python examples/basic_usage.py"
echo ""
echo "📖 For more information, see README.md" 