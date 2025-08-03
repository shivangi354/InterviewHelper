#!/usr/bin/env python3
"""
Interview Helper - Main Application Entry Point

This application provides real-time assistance for interviewers by:
1. Capturing audio input from microphone
2. Transcribing speech to text
3. Performing speaker diarization
4. Detecting interviewer questions
5. Providing AI-powered answers
6. Displaying/reading responses
"""

import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from audio.microphone_handler import MicrophoneHandler
from transcription.speech_to_text import SpeechToText
from diarization.speaker_diarization import SpeakerDiarization
from question_detection.question_detector import QuestionDetector
from llm.answer_generator import AnswerGenerator
from retrieval.knowledge_base import KnowledgeBase
from ui.interface import UserInterface
from utils.config import Config
from utils.logger import setup_logging


def main():
    """Main application function"""
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        config = Config()
        
        # Initialize components
        logger.info("Initializing Interview Helper components...")
        
        # Audio handling
        mic_handler = MicrophoneHandler(config)
        
        # Transcription
        stt = SpeechToText(config)
        
        # Speaker diarization
        diarization = SpeakerDiarization(config)
        
        # Question detection
        question_detector = QuestionDetector(config)
        
        # Answer generation
        answer_generator = AnswerGenerator(config)
        
        # Knowledge base for retrieval
        knowledge_base = KnowledgeBase(config)
        
        # User interface
        ui = UserInterface(config)
        
        logger.info("All components initialized successfully")
        
        # Start the application
        ui.start_interview_session(
            mic_handler=mic_handler,
            stt=stt,
            diarization=diarization,
            question_detector=question_detector,
            answer_generator=answer_generator,
            knowledge_base=knowledge_base
        )
        
        # Keep the application running
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Application interrupted by user")
        
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main() 