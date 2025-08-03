"""
Enhanced Logging Module

Provides comprehensive logging functionality for the Interview Helper system.
Includes specialized logging for speech-to-text, question detection, and system outputs.
"""

import logging
import logging.handlers
import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


class InterviewLogger:
    """Specialized logger for interview session tracking"""
    
    def __init__(self, session_id: str = None):
        self.session_id = session_id or f"session_{int(time.time())}"
        self.logger = logging.getLogger(f"interview.{self.session_id}")
        
        # Create session-specific log directory
        self.session_log_dir = Path("logs") / "sessions" / self.session_id
        self.session_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize specialized loggers
        self._setup_session_loggers()
        
    def _setup_session_loggers(self):
        """Setup specialized loggers for different components"""
        # Speech-to-text logger
        self.stt_logger = logging.getLogger(f"interview.{self.session_id}.stt")
        self._setup_file_handler(self.stt_logger, "speech_to_text.log")
        
        # Question detection logger
        self.question_logger = logging.getLogger(f"interview.{self.session_id}.questions")
        self._setup_file_handler(self.question_logger, "question_detection.log")
        
        # System output logger
        self.output_logger = logging.getLogger(f"interview.{self.session_id}.output")
        self._setup_file_handler(self.output_logger, "system_output.log")
        
        # Session events logger
        self.events_logger = logging.getLogger(f"interview.{self.session_id}.events")
        self._setup_file_handler(self.events_logger, "session_events.log")
        
    def _setup_file_handler(self, logger, filename: str):
        """Setup file handler for a specific logger"""
        handler = logging.FileHandler(self.session_log_dir / filename)
        handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        
    def log_speech_to_text(self, audio_chunk_id: str, transcription: str, 
                          confidence: float = None, speaker: str = None, 
                          timestamp: float = None):
        """Log speech-to-text transcription results"""
        if timestamp is None:
            timestamp = time.time()
            
        log_entry = {
            "timestamp": timestamp,
            "audio_chunk_id": audio_chunk_id,
            "transcription": transcription,
            "confidence": confidence,
            "speaker": speaker,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }
        
        self.stt_logger.info(f"STT: {json.dumps(log_entry)}")
        
    def log_question_detection(self, text: str, is_question: bool, 
                             confidence: float, method: str, 
                             speaker: str = None, timestamp: float = None):
        """Log question detection results"""
        if timestamp is None:
            timestamp = time.time()
            
        log_entry = {
            "timestamp": timestamp,
            "text": text,
            "is_question": is_question,
            "confidence": confidence,
            "method": method,
            "speaker": speaker,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }
        
        self.question_logger.info(f"QUESTION_DETECTION: {json.dumps(log_entry)}")
        
    def log_system_output(self, question: str, answer: str, 
                         source: str, confidence: float = None,
                         response_time: float = None, timestamp: float = None):
        """Log system outputs (answers)"""
        if timestamp is None:
            timestamp = time.time()
            
        log_entry = {
            "timestamp": timestamp,
            "question": question,
            "answer": answer,
            "source": source,  # "retrieval", "llm", "hybrid"
            "confidence": confidence,
            "response_time": response_time,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }
        
        self.output_logger.info(f"SYSTEM_OUTPUT: {json.dumps(log_entry)}")
        
    def log_session_event(self, event_type: str, event_data: Dict, 
                         timestamp: float = None):
        """Log session events (start, stop, errors, etc.)"""
        if timestamp is None:
            timestamp = time.time()
            
        log_entry = {
            "timestamp": timestamp,
            "event_type": event_type,
            "event_data": event_data,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }
        
        self.events_logger.info(f"SESSION_EVENT: {json.dumps(log_entry)}")
        
    def log_audio_stats(self, stats: Dict, timestamp: float = None):
        """Log audio processing statistics"""
        if timestamp is None:
            timestamp = time.time()
            
        log_entry = {
            "timestamp": timestamp,
            "audio_stats": stats,
            "datetime": datetime.fromtimestamp(timestamp).isoformat()
        }
        
        self.stt_logger.info(f"AUDIO_STATS: {json.dumps(log_entry)}")
        
    def get_session_summary(self) -> Dict:
        """Get summary of session logs"""
        summary = {
            "session_id": self.session_id,
            "session_start": time.time(),
            "log_files": {
                "speech_to_text": str(self.session_log_dir / "speech_to_text.log"),
                "question_detection": str(self.session_log_dir / "question_detection.log"),
                "system_output": str(self.session_log_dir / "system_output.log"),
                "session_events": str(self.session_log_dir / "session_events.log")
            }
        }
        return summary


def setup_logging(config=None):
    """Setup the main logging configuration"""
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Get log level from config or default to INFO
    log_level = getattr(config, 'get', lambda x, y: 'INFO')('logging.level', 'INFO')
    log_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            # Console handler
            logging.StreamHandler(),
            # File handler with rotation
            logging.handlers.RotatingFileHandler(
                log_dir / "interview_helper.log",
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5
            )
        ]
    )
    
    # Create specialized loggers
    _setup_component_loggers(log_dir)
    
    logging.getLogger(__name__).info(f"Logging setup complete. Level: {logging.getLevelName(log_level)}")


def _setup_component_loggers(log_dir: Path):
    """Setup specialized loggers for different components"""
    
    # Speech-to-text logger
    stt_logger = logging.getLogger("stt")
    stt_handler = logging.FileHandler(log_dir / "speech_to_text.log")
    stt_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    stt_logger.addHandler(stt_handler)
    stt_logger.setLevel(logging.INFO)
    
    # Question detection logger
    question_logger = logging.getLogger("question_detection")
    question_handler = logging.FileHandler(log_dir / "question_detection.log")
    question_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    question_logger.addHandler(question_handler)
    question_logger.setLevel(logging.INFO)
    
    # System output logger
    output_logger = logging.getLogger("system_output")
    output_handler = logging.FileHandler(log_dir / "system_output.log")
    output_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    output_logger.addHandler(output_handler)
    output_logger.setLevel(logging.INFO)
    
    # Audio processing logger
    audio_logger = logging.getLogger("audio")
    audio_handler = logging.FileHandler(log_dir / "audio_processing.log")
    audio_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    audio_logger.addHandler(audio_handler)
    audio_logger.setLevel(logging.INFO)


def log_transcription_event(text: str, confidence: float = None, speaker: str = None):
    """Log transcription events"""
    logger = logging.getLogger("stt")
    log_data = {
        "text": text,
        "confidence": confidence,
        "speaker": speaker,
        "timestamp": time.time()
    }
    logger.info(f"TRANSCRIPTION: {json.dumps(log_data)}")


def log_question_detection_event(text: str, is_question: bool, confidence: float, method: str):
    """Log question detection events"""
    logger = logging.getLogger("question_detection")
    log_data = {
        "text": text,
        "is_question": is_question,
        "confidence": confidence,
        "method": method,
        "timestamp": time.time()
    }
    logger.info(f"QUESTION_DETECTION: {json.dumps(log_data)}")


def log_system_output_event(question: str, answer: str, source: str, confidence: float = None):
    """Log system output events"""
    logger = logging.getLogger("system_output")
    log_data = {
        "question": question,
        "answer": answer,
        "source": source,
        "confidence": confidence,
        "timestamp": time.time()
    }
    logger.info(f"SYSTEM_OUTPUT: {json.dumps(log_data)}")


def log_audio_event(event_type: str, event_data: Dict):
    """Log audio processing events"""
    logger = logging.getLogger("audio")
    log_data = {
        "event_type": event_type,
        "event_data": event_data,
        "timestamp": time.time()
    }
    logger.info(f"AUDIO_EVENT: {json.dumps(log_data)}") 