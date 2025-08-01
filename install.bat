@echo off
REM Interview Helper Installation Script for Windows

echo 🚀 Installing Interview Helper...

REM Check if Python 3.8+ is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

REM Create virtual environment
echo 📦 Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️  Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo 📚 Installing dependencies...
pip install -r requirements.txt

REM Install spaCy model
echo 🧠 Installing spaCy model...
python -m spacy download en_core_web_sm

REM Create necessary directories
echo 📁 Creating directories...
if not exist logs mkdir logs
if not exist data\audio mkdir data\audio
if not exist data\transcripts mkdir data\transcripts
if not exist data\models mkdir data\models

REM Set up environment variables
echo 🔐 Setting up environment variables...
if not exist .env (
    (
        echo # Interview Helper Environment Variables
        echo # Add your API keys here
        echo.
        echo # OpenAI API Key ^(required for LLM functionality^)
        echo # OPENAI_API_KEY=your_openai_api_key_here
        echo.
        echo # HuggingFace Token ^(required for speaker diarization^)
        echo # HUGGINGFACE_TOKEN=your_huggingface_token_here
        echo.
        echo # Optional: Override default settings
        echo # AUDIO_SAMPLE_RATE=16000
        echo # UI_HOST=localhost
        echo # UI_PORT=5000
        echo # LOG_LEVEL=INFO
    ) > .env
    echo ✅ Created .env file. Please add your API keys.
) else (
    echo ℹ️  .env file already exists.
)

echo.
echo 🎉 Installation complete!
echo.
echo Next steps:
echo 1. Add your API keys to the .env file:
echo    - OPENAI_API_KEY for LLM functionality
echo    - HUGGINGFACE_TOKEN for speaker diarization
echo.
echo 2. Activate the virtual environment:
echo    venv\Scripts\activate.bat
echo.
echo 3. Run the application:
echo    python main.py
echo.
echo 4. Or try the basic usage example:
echo    python examples\basic_usage.py
echo.
echo 📖 For more information, see README.md
pause 