"""
Transcription with Speaker Diarization Module

Handles real-time speech transcription with speaker diarization.
Supports Whisper streaming and outputs structured data with speaker labels.
"""

import whisper
import logging
import numpy as np
import time
from typing import Optional, List, Dict, Generator
import torch
from dataclasses import dataclass
from utils.logger import log_transcription_event


@dataclass
class TranscriptionSegment:
    """Represents a transcription segment with speaker information"""
    speaker: str
    text: str
    start_time: float
    end_time: float
    confidence: float


class SpeechToText:
    """Handles speech-to-text transcription with speaker diarization"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Load Whisper model
        model_name = config.get('transcription.model', 'base')
        self.model = whisper.load_model(model_name)
        
        # Transcription parameters
        self.language = config.get('transcription.language', 'en')
        self.task = config.get('transcription.task', 'transcribe')
        
        # Streaming parameters
        self.streaming_enabled = config.get('transcription.streaming_enabled', True)
        self.chunk_duration = config.get('transcription.chunk_duration', 3.0)  # seconds
        self.overlap_duration = config.get('transcription.overlap_duration', 0.5)  # seconds
        
        # Speaker diarization integration
        self.diarization_enabled = config.get('transcription.diarization_enabled', True)
        self.speaker_mapping = {
            'SPEAKER_00': 'interviewer',
            'SPEAKER_01': 'candidate'
        }
        
        # Logging
        self.audio_chunk_counter = 0
        
        self.logger.info(f"Loaded Whisper model: {model_name}")
        
    def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """Transcribe audio data to text"""
        start_time = time.time()
        self.audio_chunk_counter += 1
        chunk_id = f"chunk_{self.audio_chunk_counter}"
        
        try:
            # Ensure audio is in the right format
            if audio_data.dtype != np.float32:
                audio_data = audio_data.astype(np.float32)
                
            # Normalize audio
            if np.max(np.abs(audio_data)) > 1.0:
                audio_data = audio_data / np.max(np.abs(audio_data))
                
            # Transcribe using Whisper
            result = self.model.transcribe(
                audio_data,
                language=self.language,
                task=self.task,
                fp16=torch.cuda.is_available()
            )
            
            transcription = result['text'].strip()
            confidence = result.get('confidence', 0.0)
            processing_time = time.time() - start_time
            
            # Log transcription event
            log_transcription_event(
                text=transcription,
                confidence=confidence,
                speaker=None  # Will be determined by diarization
            )
            
            # Log detailed information
            self.logger.info(f"Transcription completed - Chunk: {chunk_id}, "
                           f"Text: '{transcription}', Confidence: {confidence:.3f}, "
                           f"Processing time: {processing_time:.2f}s")
            
            return transcription
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Error transcribing audio chunk {chunk_id}: {e}")
            
            # Log failed transcription
            log_transcription_event(
                text="",
                confidence=0.0,
                speaker=None
            )
            
            return None
            
    def transcribe_with_diarization(self, audio_data: np.ndarray, diarization_result: Dict, 
                                   sample_rate: int = 16000) -> List[TranscriptionSegment]:
        """Transcribe audio with speaker diarization"""
        start_time = time.time()
        self.audio_chunk_counter += 1
        chunk_id = f"chunk_{self.audio_chunk_counter}"
        
        try:
            # Get timestamped transcription
            result = self.model.transcribe(
                audio_data,
                language=self.language,
                task=self.task,
                word_timestamps=True,
                fp16=torch.cuda.is_available()
            )
            
            # Map speakers from diarization to transcription
            segments = []
            
            if diarization_result and 'segments' in diarization_result:
                for diarization_segment in diarization_result['segments']:
                    # Find corresponding transcription text
                    segment_text = self._extract_text_for_time_range(
                        result, 
                        diarization_segment['start'], 
                        diarization_segment['end']
                    )
                    
                    if segment_text.strip():
                        speaker = self.speaker_mapping.get(
                            diarization_segment['speaker'], 
                            diarization_segment['speaker']
                        )
                        
                        segment = TranscriptionSegment(
                            speaker=speaker,
                            text=segment_text.strip(),
                            start_time=diarization_segment['start'],
                            end_time=diarization_segment['end'],
                            confidence=0.9  # Default confidence
                        )
                        
                        segments.append(segment)
                        
                        # Log each speaker segment
                        log_transcription_event(
                            text=segment_text.strip(),
                            confidence=0.9,
                            speaker=speaker
                        )
                        
                        self.logger.info(f"Speaker segment - Chunk: {chunk_id}, "
                                       f"Speaker: {speaker}, Text: '{segment_text.strip()}', "
                                       f"Time: {diarization_segment['start']:.2f}s - {diarization_segment['end']:.2f}s")
            
            processing_time = time.time() - start_time
            self.logger.info(f"Diarized transcription completed - Chunk: {chunk_id}, "
                           f"Segments: {len(segments)}, Processing time: {processing_time:.2f}s")
            
            return segments
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Error transcribing with diarization chunk {chunk_id}: {e}")
            return []
            
    def transcribe_streaming(self, audio_stream: Generator[np.ndarray, None, None], 
                           sample_rate: int = 16000) -> Generator[Dict, None, None]:
        """Streaming transcription with real-time processing"""
        audio_buffer = []
        chunk_samples = int(self.chunk_duration * sample_rate)
        overlap_samples = int(self.overlap_duration * sample_rate)
        
        for audio_chunk in audio_stream:
            audio_buffer.append(audio_chunk)
            
            # Check if we have enough audio for a chunk
            total_samples = sum(len(chunk) for chunk in audio_buffer)
            
            if total_samples >= chunk_samples:
                # Concatenate audio chunks
                audio_data = np.concatenate(audio_buffer)
                
                # Transcribe the chunk
                transcription = self.transcribe_audio(audio_data, sample_rate)
                
                if transcription:
                    yield {
                        'text': transcription,
                        'timestamp': time.time(),
                        'duration': len(audio_data) / sample_rate
                    }
                
                # Keep overlap for next chunk
                if overlap_samples > 0:
                    overlap_audio = audio_data[-overlap_samples:]
                    audio_buffer = [overlap_audio]
                else:
                    audio_buffer = []
                    
    def _extract_text_for_time_range(self, transcription_result: Dict, start_time: float, 
                                    end_time: float) -> str:
        """Extract text for a specific time range from transcription result"""
        if 'segments' not in transcription_result:
            return ""
            
        text_parts = []
        for segment in transcription_result['segments']:
            segment_start = segment.get('start', 0)
            segment_end = segment.get('end', 0)
            
            # Check if segment overlaps with our time range
            if (segment_start <= end_time and segment_end >= start_time):
                text_parts.append(segment.get('text', ''))
                
        return ' '.join(text_parts)
        
    def format_output(self, segments: List[TranscriptionSegment]) -> List[Dict]:
        """Format transcription segments to required output format"""
        formatted_output = []
        
        for segment in segments:
            formatted_output.append({
                "speaker": segment.speaker,
                "text": segment.text,
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "confidence": segment.confidence
            })
            
        return formatted_output
        
    def transcribe_file(self, audio_file_path: str) -> Optional[str]:
        """Transcribe audio from file"""
        start_time = time.time()
        
        try:
            result = self.model.transcribe(
                audio_file_path,
                language=self.language,
                task=self.task
            )
            
            transcription = result['text'].strip()
            confidence = result.get('confidence', 0.0)
            processing_time = time.time() - start_time
            
            # Log transcription event
            log_transcription_event(
                text=transcription,
                confidence=confidence,
                speaker=None
            )
            
            self.logger.info(f"File transcription completed - File: {audio_file_path}, "
                           f"Text: '{transcription}', Confidence: {confidence:.3f}, "
                           f"Processing time: {processing_time:.2f}s")
            
            return transcription
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Error transcribing file {audio_file_path}: {e}")
            return None
            
    def get_timestamped_transcription(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Optional[Dict]:
        """Get transcription with timestamps"""
        start_time = time.time()
        
        try:
            result = self.model.transcribe(
                audio_data,
                language=self.language,
                task=self.task,
                word_timestamps=True,
                fp16=torch.cuda.is_available()
            )
            
            processing_time = time.time() - start_time
            
            # Log transcription event
            log_transcription_event(
                text=result['text'].strip(),
                confidence=result.get('confidence', 0.0),
                speaker=None
            )
            
            self.logger.info(f"Timestamped transcription completed - "
                           f"Text: '{result['text'].strip()}', "
                           f"Segments: {len(result.get('segments', []))}, "
                           f"Processing time: {processing_time:.2f}s")
            
            return {
                'text': result['text'].strip(),
                'segments': result.get('segments', []),
                'language': result.get('language', self.language)
            }
            
        except Exception as e:
            processing_time = time.time() - start_time
            self.logger.error(f"Error getting timestamped transcription: {e}")
            return None 