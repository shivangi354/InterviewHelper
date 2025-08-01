# Interview Helper

An AI-powered interviewer assistance system that provides real-time help during interviews through speech recognition, question detection, and intelligent answer generation.

## 🎯 Overview

Interview Helper is designed to assist interviewers by:

1. **Capturing audio input** from microphone in real-time
2. **Transcribing speech** to text using advanced speech recognition
3. **Identifying different speakers** through speaker diarization
4. **Detecting interviewer questions** automatically
5. **Generating intelligent answers** using LLM or retrieval-based systems
6. **Displaying and speaking answers** through a user-friendly interface

## 🏗️ Architecture

```
MIC Input → Transcription → Speaker Diarization
        → Interviewer Question Detected?
                ↓ Yes
         → Answer from LLM or Retrieval
         → Show/Read Answer
         → Wait for Next Question

```

## 🚀 Features

### Core Functionality
- **Real-time Audio Capture**: Continuous microphone input processing
- **Speech Transcription**: High-accuracy speech-to-text conversion using Whisper
- **Speaker Diarization**: Automatic identification of different speakers
- **Question Detection**: Intelligent detection of interviewer questions
- **Answer Generation**: LLM-powered and retrieval-based answer generation
- **Text-to-Speech**: Audio output of generated answers

### Advanced Features
- **Multi-modal Interface**: Web-based UI with real-time updates
- **Knowledge Base**: Vector-based retrieval system for relevant answers
- **Conversation History**: Track and analyze interview sessions
- **Configurable Settings**: Flexible configuration management
- **Comprehensive Logging**: Detailed logging for debugging and analysis

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- Microphone access
- Internet connection (for LLM and model downloads)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd InterviewHelper
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   export OPENAI_API_KEY="your-openai-api-key"
   export HUGGINGFACE_TOKEN="your-huggingface-token"
   ```

5. **Download required models**
   ```bash
   # Whisper models will be downloaded automatically on first use
   # Speaker diarization models require HuggingFace token
   ```

## 🎮 Usage

### Basic Usage

1. **Start the application**
   ```bash
   python main.py
   ```

2. **Access the web interface**
   - Open your browser and go to `http://localhost:5000`
   - The application will start listening for audio input

3. **Begin interviewing**
   - Speak clearly into your microphone
   - The system will automatically detect questions
   - Answers will be displayed and spoken back

### Configuration

Create a `config/config.yaml` file to customize settings:

```yaml
audio:
  sample_rate: 16000
  chunk_size: 1024

transcription:
  model: "base"
  language: "en"

llm:
  model: "gpt-3.5-turbo"
  max_tokens: 500
  temperature: 0.7

ui:
  host: "localhost"
  port: 5000
  tts_rate: 150
```

## 🔧 Configuration

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key for LLM functionality
- `HUGGINGFACE_TOKEN`: HuggingFace token for speaker diarization
- `AUDIO_SAMPLE_RATE`: Audio sampling rate (default: 16000)
- `UI_HOST`: Web interface host (default: localhost)
- `UI_PORT`: Web interface port (default: 5000)

### Configuration File
The application supports YAML configuration files with the following sections:
- `audio`: Audio processing settings
- `transcription`: Speech-to-text settings
- `diarization`: Speaker diarization settings
- `question_detection`: Question detection parameters
- `llm`: Language model settings
- `retrieval`: Knowledge base settings
- `ui`: User interface settings
- `logging`: Logging configuration

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test categories
pytest tests/unit/
pytest tests/integration/
```

## 📊 Performance

### System Requirements
- **CPU**: Multi-core processor recommended
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB for models and dependencies
- **Audio**: Working microphone with good quality

### Performance Tips
- Use SSD storage for faster model loading
- Ensure stable internet connection for LLM calls
- Close unnecessary applications to free up resources
- Use appropriate audio settings for your environment

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt
pip install black flake8 mypy pytest

# Run code formatting
black src/

# Run linting
flake8 src/

# Run type checking
mypy src/
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech transcription
- [Pyannote Audio](https://github.com/pyannote/pyannote-audio) for speaker diarization
- [OpenAI GPT](https://openai.com/) for language model capabilities
- [ChromaDB](https://www.trychroma.com/) for vector database functionality

## 📞 Support

For support and questions:
- Create an issue in the GitHub repository
- Check the documentation in the `docs/` folder
- Review the example usage in the `examples/` folder

## 🔄 Roadmap

- [ ] Enhanced question classification
- [ ] Multi-language support
- [ ] Real-time collaboration features
- [ ] Advanced analytics dashboard
- [ ] Mobile application
- [ ] Integration with video conferencing platforms
- [ ] Custom knowledge base training
- [ ] Advanced speaker identification
- [ ] Emotion detection
- [ ] Interview feedback generation

---

**Note**: This is a basic structure. The actual implementation will require additional development and testing to be fully functional. 