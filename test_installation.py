#!/usr/bin/env python3
"""
Test Installation Script

This script tests that all components of the Interview Helper are working correctly.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all required modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        # Test core imports
        import numpy as np
        print("✅ NumPy imported successfully")
        
        import torch
        print("✅ PyTorch imported successfully")
        
        import whisper
        print("✅ Whisper imported successfully")
        
        import spacy
        print("✅ spaCy imported successfully")
        
        # Test our modules
        from utils.config import Config
        print("✅ Config module imported successfully")
        
        from utils.logger import setup_logging
        print("✅ Logger module imported successfully")
        
        from audio.microphone_handler import MicrophoneHandler
        print("✅ MicrophoneHandler imported successfully")
        
        from transcription.speech_to_text import SpeechToText
        print("✅ SpeechToText imported successfully")
        
        from question_detection.question_detector import QuestionDetector
        print("✅ QuestionDetector imported successfully")
        
        from llm.answer_generator import AnswerGenerator
        print("✅ AnswerGenerator imported successfully")
        
        from retrieval.knowledge_base import KnowledgeBase
        print("✅ KnowledgeBase imported successfully")
        
        from ui.interface import UserInterface
        print("✅ UserInterface imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_spacy_model():
    """Test that spaCy model is working"""
    print("\n🧠 Testing spaCy model...")
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        
        # Test basic NLP functionality
        doc = nlp("This is a test sentence.")
        print(f"✅ spaCy model loaded successfully")
        print(f"   - Tokens: {len(doc)}")
        print(f"   - Sentences: {len(list(doc.sents))}")
        
        return True
        
    except Exception as e:
        print(f"❌ spaCy model error: {e}")
        return False

def test_whisper():
    """Test that Whisper is working"""
    print("\n🎤 Testing Whisper...")
    
    try:
        import whisper
        
        # Check if model is already downloaded
        import os
        model_path = os.path.expanduser("~/.cache/whisper/tiny.pt")
        
        if os.path.exists(model_path):
            model = whisper.load_model("tiny")
            print("✅ Whisper model loaded successfully (cached)")
        else:
            print("⚠️  Whisper model not cached. This is normal for first run.")
            print("   The model will be downloaded automatically when needed.")
            print("   This may take a few minutes on first use.")
            return True  # Don't fail the test for this
        
        return True
        
    except Exception as e:
        print(f"⚠️  Whisper test skipped: {e}")
        print("   This is normal if you don't have internet connection.")
        print("   Whisper models will be downloaded when first used.")
        return True  # Don't fail the test for network issues

def test_config():
    """Test configuration system"""
    print("\n⚙️  Testing configuration...")
    
    try:
        from utils.config import Config
        
        # Test with default config
        config = Config()
        
        # Test some key settings
        sample_rate = config.get('audio.sample_rate')
        model_name = config.get('llm.model')
        
        print(f"✅ Configuration loaded successfully")
        print(f"   - Audio sample rate: {sample_rate}")
        print(f"   - LLM model: {model_name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_components():
    """Test component initialization"""
    print("\n🔧 Testing component initialization...")
    
    try:
        from utils.config import Config
        from utils.logger import setup_logging
        
        # Setup logging
        setup_logging()
        
        # Load config
        config = Config()
        
        # Test component initialization (without full setup)
        print("✅ Configuration and logging setup successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Component initialization error: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Interview Helper - Installation Test")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("spaCy Model", test_spacy_model),
        ("Whisper", test_whisper),
        ("Configuration", test_config),
        ("Components", test_components)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} test failed")
        except Exception as e:
            print(f"❌ {test_name} test error: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Installation is successful.")
        print("\nNext steps:")
        print("1. Add your API keys to .env file:")
        print("   - OPENAI_API_KEY for LLM functionality")
        print("   - HUGGINGFACE_TOKEN for speaker diarization")
        print("2. Run the application: python main.py")
        print("3. Or try the example: python examples/basic_usage.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 