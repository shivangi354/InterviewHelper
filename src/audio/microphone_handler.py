"""
Audio Input & Streaming Module

Handles real-time audio capture from microphone with streaming capabilities.
Supports WebRTC-style streaming and integration with Whisper streaming.
"""

import pyaudio
import numpy as np
import logging
import threading
import queue
import time
from typing import Optional, Callable, Generator
from collections import deque


class MicrophoneHandler:
    """Handles microphone input and audio streaming with real-time capabilities"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.stop_event = threading.Event()
        
        # Audio parameters
        self.sample_rate = config.get('audio.sample_rate', 16000)
        self.chunk_size = config.get('audio.chunk_size', 1024)
        self.channels = config.get('audio.channels', 1)
        self.format = pyaudio.paFloat32
        
        # Streaming buffers
        self.audio_buffer = deque(maxlen=100)  # Keep last 100 chunks
        self.streaming_queue = queue.Queue(maxsize=1000)
        
        # Voice activity detection
        self.vad_enabled = config.get('audio.vad_enabled', True)
        self.silence_threshold = config.get('audio.silence_threshold', 0.01)
        self.silence_duration = config.get('audio.silence_duration', 2.0)  # seconds
        self.last_speech_time = time.time()
        
    def start_recording(self, callback: Optional[Callable] = None, streaming_callback: Optional[Callable] = None):
        """Start recording audio from microphone with streaming support"""
        if self.is_recording:
            self.logger.warning("Already recording")
            return
            
        self.logger.info("Starting recording...")
        self.logger.info(f"Audio format: {self.format}")
        self.logger.info(f"Channels: {self.channels}")
        self.logger.info(f"Sample rate: {self.sample_rate}")
        self.logger.info(f"Chunk size: {self.chunk_size}")
        
        self.is_recording = True
        self.stop_event.clear()
        self.last_speech_time = time.time()
        
        def record_audio():
            try:
                self.logger.info("Opening audio stream...")
                try:
                    self.stream = self.audio.open(
                        format=self.format,
                        channels=self.channels,
                        rate=self.sample_rate,
                        input=True,
                        frames_per_buffer=self.chunk_size,
                        stream_callback=None
                    )
                    self.logger.info("Audio stream opened successfully")
                except Exception as e:
                    self.logger.error(f"Failed to open audio stream: {e}")
                    return
                self.logger.info("Started recording audio with streaming support")
                
                self.logger.info("Starting audio reading loop...")
                while not self.stop_event.is_set():
                    try:
                        data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                        audio_data = np.frombuffer(data, dtype=np.float32)
                        
                        # Add to buffer
                        self.audio_buffer.append(audio_data)
                        
                        # Check for voice activity
                        if self.vad_enabled and self._is_speech(audio_data):
                            self.last_speech_time = time.time()
                        
                        # Add to streaming queue
                        if not self.streaming_queue.full():
                            self.streaming_queue.put(audio_data)
                        
                        # Call callbacks
                        if callback:
                            self.logger.info(f"Calling audio callback with {len(audio_data)} samples")
                            callback(audio_data)
                            
                        if streaming_callback:
                            streaming_callback(audio_data)
                            
                    except Exception as e:
                        self.logger.error(f"Error reading audio: {e}")
                        break
                        
            except Exception as e:
                self.logger.error(f"Error starting audio stream: {e}")
            finally:
                self.stop_recording()
                
        # Start recording in a separate thread
        self.record_thread = threading.Thread(target=record_audio, daemon=True)
        self.record_thread.start()
        self.logger.info("Recording thread started")
        
    def get_audio_chunk(self) -> Optional[np.ndarray]:
        """Get a single chunk of audio data"""
        if not self.stream:
            return None
            
        try:
            data = self.stream.read(self.chunk_size, exception_on_overflow=False)
            return np.frombuffer(data, dtype=np.float32)
        except Exception as e:
            self.logger.error(f"Error reading audio chunk: {e}")
            return None
            
    def get_audio_stream(self) -> Generator[np.ndarray, None, None]:
        """Get audio stream as a generator for real-time processing"""
        while self.is_recording and not self.stop_event.is_set():
            try:
                if not self.streaming_queue.empty():
                    yield self.streaming_queue.get_nowait()
                else:
                    time.sleep(0.01)  # Small delay to prevent busy waiting
            except queue.Empty:
                time.sleep(0.01)
                
    def get_audio_buffer(self, duration_seconds: float = 5.0) -> np.ndarray:
        """Get audio buffer for the specified duration"""
        chunks_needed = int(duration_seconds * self.sample_rate / self.chunk_size)
        chunks = list(self.audio_buffer)[-chunks_needed:]
        
        if chunks:
            return np.concatenate(chunks)
        return np.array([])
        
    def _is_speech(self, audio_data: np.ndarray) -> bool:
        """Simple voice activity detection"""
        rms = np.sqrt(np.mean(audio_data**2))
        return rms > self.silence_threshold
        
    def is_speaking(self) -> bool:
        """Check if someone is currently speaking"""
        if not self.vad_enabled:
            return True
            
        time_since_speech = time.time() - self.last_speech_time
        return time_since_speech < self.silence_duration
        
    def wait_for_speech_end(self, timeout: float = 10.0) -> bool:
        """Wait for speech to end (silence detection)"""
        start_time = time.time()
        while self.is_speaking() and (time.time() - start_time) < timeout:
            time.sleep(0.1)
        return not self.is_speaking()
        
    def stop_recording(self):
        """Stop recording audio"""
        self.is_recording = False
        self.stop_event.set()
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            
        self.logger.info("Stopped recording audio")
        
    def get_audio_stats(self) -> dict:
        """Get audio statistics"""
        if not self.audio_buffer:
            return {}
            
        recent_audio = np.concatenate(list(self.audio_buffer)[-10:])  # Last 10 chunks
        
        return {
            'rms': float(np.sqrt(np.mean(recent_audio**2))),
            'peak': float(np.max(np.abs(recent_audio))),
            'is_speaking': self.is_speaking(),
            'buffer_size': len(self.audio_buffer),
            'queue_size': self.streaming_queue.qsize()
        }
        
    def __del__(self):
        """Cleanup audio resources"""
        self.stop_recording()
        if self.audio:
            self.audio.terminate() 