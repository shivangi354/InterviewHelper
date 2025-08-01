#!/usr/bin/env python3
"""
Basic Usage Example for Interview Helper

This example demonstrates how to use the Interview Helper
for a simple interview assistance scenario.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import Config
from audio.microphone_handler import MicrophoneHandler
from transcription.speech_to_text import SpeechToText
from question_detection.question_detector import QuestionDetector
from llm.answer_generator import AnswerGenerator
from retrieval.knowledge_base import KnowledgeBase


def main():
    """Basic usage example"""
    print("🚀 Interview Helper - Basic Usage Example")
    print("=" * 50)
    
    # Initialize configuration
    print("📋 Loading configuration...")
    config = Config("config/config.yaml")
    
    # Initialize components
    print("🔧 Initializing components...")
    
    # Audio handler
    mic_handler = MicrophoneHandler(config)
    
    # Speech-to-text
    stt = SpeechToText(config)
    
    # Question detector
    question_detector = QuestionDetector(config)
    
    # Answer generator
    answer_generator = AnswerGenerator(config)
    
    # Knowledge base
    knowledge_base = KnowledgeBase(config)
    
    print("✅ All components initialized successfully!")
    print("\n🎤 Starting audio capture...")
    print("💡 Speak clearly into your microphone")
    print("❓ Ask a question to test the system")
    print("⏹️  Press Ctrl+C to stop\n")
    
    # Start recording
    mic_handler.start_recording()
    
    try:
        while True:
            # Get audio chunk
            audio_chunk = mic_handler.get_audio_chunk()
            
            if audio_chunk is not None:
                # Transcribe audio
                transcription = stt.transcribe_audio(audio_chunk)
                
                if transcription and len(transcription.strip()) > 0:
                    print(f"🎯 Transcribed: {transcription}")
                    
                    # Detect questions
                    questions = question_detector.detect_questions(transcription)
                    
                    for question in questions:
                        print(f"❓ Question detected: {question['text']}")
                        
                        # Generate answer
                        answer = answer_generator.generate_answer(question['text'])
                        
                        if answer:
                            print(f"💡 Answer: {answer}")
                            print("-" * 50)
                        else:
                            print("❌ No answer generated")
                            
            time.sleep(0.1)  # Small delay to prevent excessive CPU usage
            
    except KeyboardInterrupt:
        print("\n⏹️  Stopping Interview Helper...")
        mic_handler.stop_recording()
        print("👋 Goodbye!")


if __name__ == "__main__":
    main() 