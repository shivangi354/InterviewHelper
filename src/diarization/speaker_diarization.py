"""
Speaker Diarization Module

Identifies and separates different speakers in audio recordings.
"""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook


class SpeakerDiarization:
    """Handles speaker diarization"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize diarization pipeline
        self.pipeline = None
        self._initialize_pipeline()
        
        # Diarization parameters
        self.min_speakers = config.get('diarization.min_speakers', 1)
        self.max_speakers = config.get('diarization.max_speakers', 2)
        
    def _initialize_pipeline(self):
        """Initialize the diarization pipeline"""
        try:
            # You'll need to get access token from HuggingFace
            # and accept the pyannote/speaker-diarization model
            access_token = self.config.get('diarization.huggingface_token')
            
            if access_token:
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization",
                    use_auth_token=access_token
                )
                self.logger.info("Speaker diarization pipeline initialized")
            else:
                self.logger.warning("No HuggingFace token provided for diarization")
                
        except Exception as e:
            self.logger.error(f"Error initializing diarization pipeline: {e}")
            
    def diarize_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Optional[Dict]:
        """Perform speaker diarization on audio data"""
        if not self.pipeline:
            self.logger.warning("Diarization pipeline not available")
            return None
            
        try:
            # Convert numpy array to audio file or use temporary file
            # For now, we'll assume audio_data is compatible
            diarization = self.pipeline({
                "waveform": audio_data,
                "sample_rate": sample_rate
            })
            
            # Extract speaker segments
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    'start': turn.start,
                    'end': turn.end,
                    'speaker': speaker,
                    'duration': turn.end - turn.start
                })
                
            return {
                'segments': segments,
                'num_speakers': len(set(seg['speaker'] for seg in segments))
            }
            
        except Exception as e:
            self.logger.error(f"Error performing diarization: {e}")
            return None
            
    def diarize_file(self, audio_file_path: str) -> Optional[Dict]:
        """Perform speaker diarization on audio file"""
        if not self.pipeline:
            self.logger.warning("Diarization pipeline not available")
            return None
            
        try:
            with ProgressHook() as hook:
                diarization = self.pipeline(audio_file_path, hook=hook)
                
            # Extract speaker segments
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    'start': turn.start,
                    'end': turn.end,
                    'speaker': speaker,
                    'duration': turn.end - turn.start
                })
                
            return {
                'segments': segments,
                'num_speakers': len(set(seg['speaker'] for seg in segments))
            }
            
        except Exception as e:
            self.logger.error(f"Error performing diarization on file {audio_file_path}: {e}")
            return None
            
    def get_speaker_segments(self, diarization_result: Dict, speaker_id: str) -> List[Dict]:
        """Get segments for a specific speaker"""
        if not diarization_result or 'segments' not in diarization_result:
            return []
            
        return [seg for seg in diarization_result['segments'] if seg['speaker'] == speaker_id]
        
    def merge_speaker_segments(self, segments: List[Dict], gap_threshold: float = 1.0) -> List[Dict]:
        """Merge consecutive segments from the same speaker if gap is small"""
        if not segments:
            return []
            
        merged = []
        current_segment = segments[0].copy()
        
        for segment in segments[1:]:
            gap = segment['start'] - current_segment['end']
            
            if gap <= gap_threshold and segment['speaker'] == current_segment['speaker']:
                # Merge segments
                current_segment['end'] = segment['end']
                current_segment['duration'] = current_segment['end'] - current_segment['start']
            else:
                # Add current segment and start new one
                merged.append(current_segment)
                current_segment = segment.copy()
                
        # Add the last segment
        merged.append(current_segment)
        
        return merged 