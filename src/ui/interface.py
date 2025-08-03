"""
User Interface Module

Provides web-based interface for the Interview Helper system.
Handles real-time updates via WebSockets and manages the interview session.
"""

import logging
import threading
import time
import numpy as np
from typing import Dict, List, Optional
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import pyttsx3
from utils.logger import InterviewLogger
from pathlib import Path


class UserInterface:
    """Web-based user interface for Interview Helper"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize Flask app with correct template directory
        self.app = Flask(__name__, 
                        template_folder='../../templates',
                        static_folder='../../static')
        self.app.config['SECRET_KEY'] = 'interview_helper_secret'
        
        # Initialize SocketIO for real-time updates
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        # Initialize text-to-speech
        self.tts_engine = None
        self._initialize_tts()
        
        # Session management
        self.current_session = {
            'start_time': None,
            'questions_asked': 0,
            'answers_provided': 0,
            'total_duration': 0
        }
        
        self.conversation_history = []
        
        # Voice activation settings
        self.voice_activation_enabled = config.get('ui.voice_activation_enabled', True)
        self.silence_duration = config.get('ui.silence_duration', 2.0)
        self.listening_mode = False  # Don't start listening automatically
        self.auto_speak = config.get('ui.auto_speak', True)
        self.answer_display_duration = config.get('ui.answer_display_duration', 5.0)
        
        # Component references (set during start_interview_session)
        self.mic_handler = None
        self.stt = None
        self.diarization = None
        self.question_detector = None
        self.answer_generator = None
        self.knowledge_base = None
        
        # Session logger
        self.session_logger = None
        
        # Register routes
        self._register_routes()
        
    def _initialize_tts(self):
        """Initialize text-to-speech engine"""
        try:
            self.tts_engine = pyttsx3.init()
            
            # Configure TTS settings
            rate = self.config.get('ui.tts_rate', 150)
            volume = self.config.get('ui.tts_volume', 0.8)
            
            self.tts_engine.setProperty('rate', rate)
            self.tts_engine.setProperty('volume', volume)
            
            self.logger.info("Text-to-speech engine initialized")
            
        except Exception as e:
            self.logger.error(f"Error initializing TTS: {e}")
            
    def _initialize_web_interface(self):
        """Initialize web interface components"""
        try:
            # Create templates directory if it doesn't exist
            templates_dir = Path("templates")
            templates_dir.mkdir(exist_ok=True)
            
            # Create static directory if it doesn't exist
            static_dir = Path("static")
            static_dir.mkdir(exist_ok=True)
            
            self.logger.info("Web interface directories initialized")
            
        except Exception as e:
            self.logger.error(f"Error initializing web interface: {e}")
            
    def _register_routes(self):
        """Register Flask routes"""
        
        @self.app.route('/')
        def index():
            return render_template('index.html')
            
        @self.app.route('/test')
        def test():
            return jsonify({'message': 'Web interface is working!', 'status': 'ok'})
            
        @self.app.route('/api/status')
        def get_status():
            return jsonify({
                'listening': self.listening_mode,
                'session_active': self.current_session['start_time'] is not None,
                'questions_asked': self.current_session['questions_asked'],
                'answers_provided': self.current_session['answers_provided']
            })
            
        @self.app.route('/api/controls', methods=['POST'])
        def control_session():
            data = request.get_json()
            action = data.get('action')
            
            if action == 'start':
                self.start_listening()
                return jsonify({'status': 'started'})
            elif action == 'stop':
                self.stop_listening()
                return jsonify({'status': 'stopped'})
            elif action == 'toggle_voice_activation':
                self.toggle_voice_activation()
                return jsonify({'status': 'toggled', 'enabled': self.voice_activation_enabled})
            else:
                return jsonify({'error': 'Invalid action'}), 400
        
        @self.app.route('/api/logs')
        def get_logs():
            """Get recent logs for the UI"""
            try:
                # Get logs from the session logger if available
                if self.session_logger:
                    log_dir = self.session_logger.session_log_dir
                    logs = []
                    
                    # Read from different log files
                    log_files = {
                        'stt': log_dir / 'speech_to_text.log',
                        'questions': log_dir / 'question_detection.log',
                        'output': log_dir / 'system_output.log',
                        'events': log_dir / 'session_events.log'
                    }
                    
                    for log_type, log_file in log_files.items():
                        if log_file.exists():
                            with open(log_file, 'r') as f:
                                lines = f.readlines()[-50:]  # Last 50 lines
                                for line in lines:
                                    logs.append({
                                        'type': log_type,
                                        'content': line.strip(),
                                        'timestamp': time.time()
                                    })
                    
                    return jsonify({'logs': logs[-100:]})  # Return last 100 log entries
                else:
                    return jsonify({'logs': []})
            except Exception as e:
                return jsonify({'logs': [], 'error': str(e)})
                
        @self.socketio.on('connect')
        def handle_connect():
            self.logger.info("Client connected")
            emit('status', {
                'listening': self.listening_mode,
                'voice_activation': self.voice_activation_enabled
            })
            
        @self.socketio.on('disconnect')
        def handle_disconnect():
            self.logger.info("Client disconnected")
            
    def start_interview_session(self, **components):
        """Start the interview session with all components"""
        # Store component references
        self.mic_handler = components.get('mic_handler')
        self.stt = components.get('stt')
        self.diarization = components.get('diarization')
        self.question_detector = components.get('question_detector')
        self.answer_generator = components.get('answer_generator')
        self.knowledge_base = components.get('knowledge_base')
        
        # Initialize session logger
        session_id = f"session_{int(time.time())}"
        self.session_logger = InterviewLogger(session_id)
        
        # Log session start
        self.session_logger.log_session_event('session_start', {
            'session_id': session_id,
            'components_initialized': list(components.keys())
        })
        
        # Initialize session
        self.current_session['start_time'] = time.time()
        self.current_session['questions_asked'] = 0
        self.current_session['answers_provided'] = 0
        
        self.logger.info(f"Interview session started: {session_id}")
        
        # Start web interface (don't start audio processing automatically)
        self._start_web_interface()
        
    def _start_audio_processing(self):
        """Start audio processing loop"""
        if not self.mic_handler:
            self.logger.error("Microphone handler not available")
            return
            
        self.logger.info("Starting audio processing...")
        self.logger.info(f"Microphone handler: {self.mic_handler}")
        self.logger.info(f"Microphone handler is_recording: {getattr(self.mic_handler, 'is_recording', 'N/A')}")
        
        def audio_callback(audio_data):
            self.logger.info(f"Audio callback received: {len(audio_data)} samples, RMS: {np.sqrt(np.mean(audio_data**2)):.4f}")
            self._process_audio_chunk(audio_data)
            
        # Start recording with callback
        self.logger.info("Calling mic_handler.start_recording...")
        self.mic_handler.start_recording(callback=audio_callback)
        self.logger.info("Audio processing started successfully")
        
    def _process_audio_chunk(self, audio_data):
        """Process audio chunk and handle speech detection"""
        if not self.listening_mode:
            return
            
        # Add audio data to buffer for transcription
        if not hasattr(self, '_audio_buffer'):
            self._audio_buffer = []
        self._audio_buffer.append(audio_data)
        
        # Calculate audio levels for UI display
        rms = float(np.sqrt(np.mean(audio_data**2)))
        peak = float(np.max(np.abs(audio_data)))
        
        # Emit audio levels to UI
        if self.socketio:
            self.socketio.emit('audio_levels', {
                'rms': rms,
                'peak': peak,
                'is_speaking': self.mic_handler.is_speaking() if self.mic_handler else False
            })
        
        # Check for voice activity
        if self.voice_activation_enabled:
            if self.mic_handler and self.mic_handler.is_speaking():
                # Speech detected
                if hasattr(self, '_silence_start_time'):
                    self._silence_start_time = None
                    self.logger.debug("Speech detected, resetting silence timer")
            else:
                # Silence detected
                if not hasattr(self, '_silence_start_time'):
                    self._silence_start_time = time.time()
                else:
                    silence_duration = time.time() - self._silence_start_time
                    if silence_duration >= self.silence_duration:
                        self.logger.info(f"Silence detected for {silence_duration:.1f}s, processing audio")
                        self._process_audio_buffer()
                        self._silence_start_time = None
        
        # Process audio buffer periodically (every 3 seconds) even without VAD
        if not hasattr(self, '_last_process_time'):
            self._last_process_time = time.time()
        
        if time.time() - self._last_process_time >= 3.0:  # Process every 3 seconds
            self._process_audio_buffer()
            self._last_process_time = time.time()
    
    def _process_audio_buffer(self):
        """Process accumulated audio buffer for transcription"""
        if not hasattr(self, '_audio_buffer') or not self._audio_buffer:
            return
            
        try:
            # Combine audio chunks
            combined_audio = np.concatenate(self._audio_buffer)
            
            # Ensure we have enough audio data (at least 1 second)
            if len(combined_audio) < self.mic_handler.sample_rate:
                return
            
            # Convert to proper format for Whisper
            audio_int16 = (combined_audio * 32767).astype(np.int16)
            
            # Log audio processing
            self.logger.info(f"Processing audio buffer: {len(combined_audio)} samples, duration: {len(combined_audio)/self.mic_handler.sample_rate:.2f}s")
            
            # Transcribe the audio
            if self.stt:
                transcription = self.stt.transcribe_audio(audio_int16)
                if transcription and transcription.strip():
                    self.logger.info(f"Transcription result: '{transcription.strip()}'")
                    self._handle_transcription(transcription.strip())
                else:
                    self.logger.debug("No transcription result (empty or silence)")
            
            # Clear the buffer
            self._audio_buffer = []
            
        except Exception as e:
            self.logger.error(f"Error processing audio buffer: {e}")
            self._audio_buffer = []
            
    def _handle_transcription(self, transcription: str):
        """Handle transcribed text"""
        self.logger.info(f"Transcription: {transcription}")
        
        # Log transcription event
        if self.session_logger:
            self.session_logger.log_speech_to_text(
                audio_chunk_id=f"chunk_{int(time.time())}",
                transcription=transcription,
                confidence=0.8,  # Default confidence
                speaker=None  # Will be determined by diarization
            )
        
        # Emit to web interface
        if self.socketio:
            self.logger.info(f"Emitting transcription event: {transcription}")
            self.socketio.emit('transcription', {'text': transcription})
        else:
            self.logger.warning("SocketIO not available, cannot emit transcription event")
            
        # Detect questions
        if self.question_detector:
            questions = self.question_detector.detect_questions(transcription)
            
            for question in questions:
                if self.question_detector.is_interviewer_question(question):
                    self._handle_interviewer_question(question['text'])
                    
    def _handle_interviewer_question(self, question: str):
        """Handle detected interviewer question"""
        self.logger.info(f"Interviewer question detected: {question}")
        
        # Stop listening mode
        self.stop_listening()
        
        # Update session
        self.current_session['questions_asked'] += 1
        
        # Log question detection
        if self.session_logger:
            self.session_logger.log_question_detection(
                text=question,
                is_question=True,
                confidence=0.9,
                method="interviewer_detection"
            )
        
        # Emit to web interface
        if self.socketio:
            self.socketio.emit('question_detected', {'text': question})
            
        # Generate answer
        answer = self._generate_answer(question)
        
        if answer:
            self._present_answer(answer)
        else:
            self.logger.warning("No answer generated")
            self.start_listening()  # Return to listening mode
            
    def _generate_answer(self, question: str) -> Optional[str]:
        """Generate answer for the question"""
        start_time = time.time()
        
        # Try retrieval first
        if self.knowledge_base:
            retrieved_answer = self.knowledge_base.get_answer(question)
            if retrieved_answer:
                response_time = time.time() - start_time
                
                # Log system output
                if self.session_logger:
                    self.session_logger.log_system_output(
                        question=question,
                        answer=retrieved_answer,
                        source="retrieval",
                        confidence=0.9,
                        response_time=response_time
                    )
                
                self.logger.info("Using retrieved answer")
                return retrieved_answer
                
        # Fall back to LLM generation
        if self.answer_generator:
            generated_answer = self.answer_generator.generate_answer(question)
            if generated_answer:
                response_time = time.time() - start_time
                
                # Log system output
                if self.session_logger:
                    self.session_logger.log_system_output(
                        question=question,
                        answer=generated_answer,
                        source="llm",
                        confidence=0.8,
                        response_time=response_time
                    )
                
                self.logger.info("Using generated answer")
                return generated_answer
                
        return None
        
    def _present_answer(self, answer: str):
        """Present the answer to the user"""
        self.logger.info(f"Presenting answer: {answer}")
        
        # Update session
        self.current_session['answers_provided'] += 1
        
        # Add to conversation history
        self.conversation_history.append({
            'type': 'answer',
            'content': answer,
            'timestamp': time.time()
        })
        
        # Display answer
        self._display_answer(answer)
        
        # Speak answer if enabled
        if self.auto_speak:
            self._speak_answer(answer)
            
        # Schedule return to listening mode
        self._schedule_return_to_listening()
        
    def _display_answer(self, answer: str):
        """Display answer in the interface"""
        if self.socketio:
            self.socketio.emit('answer_ready', {
                'text': answer,
                'timestamp': time.time()
            })
            
    def _speak_answer(self, answer: str):
        """Speak the answer using text-to-speech"""
        if not self.tts_engine:
            return
            
        def speak():
            try:
                self.tts_engine.say(answer)
                self.tts_engine.runAndWait()
            except Exception as e:
                self.logger.error(f"Error speaking answer: {e}")
                
        # Run TTS in a separate thread to avoid blocking
        threading.Thread(target=speak, daemon=True).start()
        
    def _schedule_return_to_listening(self):
        """Schedule return to listening mode after answer presentation"""
        def return_to_listening():
            time.sleep(self.answer_display_duration)
            self.start_listening()
            
        threading.Thread(target=return_to_listening, daemon=True).start()
        
    def start_listening(self):
        """Start listening mode"""
        self.listening_mode = True
        self._silence_start_time = None
        
        # Start audio processing if not already started
        if not hasattr(self, '_audio_processing_started'):
            self._start_audio_processing()
            self._audio_processing_started = True
        
        # Log session event
        if self.session_logger:
            self.session_logger.log_session_event('listening_started', {
                'timestamp': time.time()
            })
        
        if self.socketio:
            self.socketio.emit('listening_started', {'message': 'Listening for questions...'})
            
        self.logger.info("Started listening mode")
        
    def stop_listening(self):
        """Stop listening mode"""
        self.listening_mode = False
        
        # Log session event
        if self.session_logger:
            self.session_logger.log_session_event('listening_stopped', {
                'timestamp': time.time()
            })
        
        if self.socketio:
            self.socketio.emit('listening_stopped', {'message': 'Processing...'})
            
        self.logger.info("Stopped listening mode")
        
    def _start_web_interface(self):
        """Start the web interface"""
        host = self.config.get('ui.host', 'localhost')
        port = self.config.get('ui.port', 8080)  # Updated default to 8080
        debug = self.config.get('ui.debug', False)
        
        def run_web_interface():
            try:
                self.socketio.run(self.app, host=host, port=port, debug=debug)
            except Exception as e:
                self.logger.error(f"Error starting web interface: {e}")
                
        # Start web interface in a separate thread
        web_thread = threading.Thread(target=run_web_interface, daemon=True)
        web_thread.start()
        
        self.logger.info(f"Web interface started at http://{host}:{port}")
        
    def stop_session(self):
        """Stop the interview session"""
        # Stop microphone
        if self.mic_handler:
            self.mic_handler.stop_recording()
            
        # Calculate session duration
        if self.current_session['start_time']:
            self.current_session['total_duration'] = time.time() - self.current_session['start_time']
            
        # Log session end
        if self.session_logger:
            self.session_logger.log_session_event('session_end', {
                'total_duration': self.current_session['total_duration'],
                'questions_asked': self.current_session['questions_asked'],
                'answers_provided': self.current_session['answers_provided']
            })
            
        self.logger.info("Interview session stopped")
        
    def get_session_summary(self) -> Dict:
        """Get summary of the current session"""
        summary = {
            'session_id': self.session_logger.session_id if self.session_logger else None,
            'start_time': self.current_session['start_time'],
            'total_duration': self.current_session['total_duration'],
            'questions_asked': self.current_session['questions_asked'],
            'answers_provided': self.current_session['answers_provided'],
            'conversation_history': self.conversation_history
        }
        
        # Add log file locations if available
        if self.session_logger:
            summary['log_files'] = self.session_logger.get_session_summary()['log_files']
            
        return summary
        
    def toggle_voice_activation(self):
        """Toggle voice activation on/off"""
        self.voice_activation_enabled = not self.voice_activation_enabled
        
        # Log session event
        if self.session_logger:
            self.session_logger.log_session_event('voice_activation_toggled', {
                'enabled': self.voice_activation_enabled,
                'timestamp': time.time()
            })
        
        self.logger.info(f"Voice activation {'enabled' if self.voice_activation_enabled else 'disabled'}")
        
    def get_audio_stats(self) -> Dict:
        """Get audio processing statistics"""
        if not self.mic_handler:
            return {}
            
        stats = self.mic_handler.get_audio_stats()
        
        # Log audio stats
        if self.session_logger:
            self.session_logger.log_audio_stats(stats)
            
        return stats 