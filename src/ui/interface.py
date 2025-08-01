"""
User Interface Module

Provides the main interface for the interviewer helper application.
Supports voice activation and real-time answer presentation.
"""

import logging
import time
import threading
from typing import Dict, List, Optional
import pyttsx3
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit


class UserInterface:
    """Main user interface for the interviewer helper with voice activation"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize text-to-speech
        self.tts_engine = None
        self._initialize_tts()
        
        # Web interface
        self.app = None
        self.socketio = None
        self._initialize_web_interface()
        
        # Session state
        self.current_session = None
        self.conversation_history = []
        
        # Voice activation settings
        self.voice_activation_enabled = config.get('ui.voice_activation_enabled', True)
        self.silence_duration = config.get('ui.silence_duration', 2.0)  # seconds
        self.listening_mode = True  # True = listening, False = processing
        
        # Answer presentation settings
        self.auto_speak = config.get('ui.auto_speak', True)
        self.answer_display_duration = config.get('ui.answer_display_duration', 5.0)  # seconds
        
    def _initialize_tts(self):
        """Initialize text-to-speech engine"""
        try:
            self.tts_engine = pyttsx3.init()
            
            # Configure TTS settings
            rate = self.config.get('ui.tts_rate', 150)
            volume = self.config.get('ui.tts_volume', 0.8)
            
            self.tts_engine.setProperty('rate', rate)
            self.tts_engine.setProperty('volume', volume)
            
            # Get available voices
            voices = self.tts_engine.getProperty('voices')
            if voices:
                self.tts_engine.setProperty('voice', voices[0].id)
                
            self.logger.info("Initialized text-to-speech engine")
            
        except Exception as e:
            self.logger.error(f"Error initializing TTS: {e}")
            
    def _initialize_web_interface(self):
        """Initialize Flask web interface"""
        try:
            self.app = Flask(__name__)
            self.socketio = SocketIO(self.app, cors_allowed_origins="*")
            
            # Register routes
            self._register_routes()
            
            self.logger.info("Initialized web interface")
            
        except Exception as e:
            self.logger.error(f"Error initializing web interface: {e}")
            
    def _register_routes(self):
        """Register Flask routes"""
        
        @self.app.route('/')
        def index():
            return render_template('index.html')
            
        @self.app.route('/api/status')
        def get_status():
            return jsonify({
                'status': 'running',
                'session_active': self.current_session is not None,
                'listening_mode': self.listening_mode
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
                self.voice_activation_enabled = not self.voice_activation_enabled
                return jsonify({'voice_activation': self.voice_activation_enabled})
            else:
                return jsonify({'error': 'Invalid action'}), 400
                
        @self.socketio.on('connect')
        def handle_connect():
            self.logger.info("Client connected to web interface")
            emit('status', {
                'message': 'Connected to Interview Helper',
                'listening_mode': self.listening_mode,
                'voice_activation': self.voice_activation_enabled
            })
            
        @self.socketio.on('disconnect')
        def handle_disconnect():
            self.logger.info("Client disconnected from web interface")
            
    def start_interview_session(self, **components):
        """Start a new interview session"""
        self.logger.info("Starting new interview session")
        
        # Store component references
        self.mic_handler = components.get('mic_handler')
        self.stt = components.get('stt')
        self.diarization = components.get('diarization')
        self.question_detector = components.get('question_detector')
        self.answer_generator = components.get('answer_generator')
        self.knowledge_base = components.get('knowledge_base')
        
        # Initialize session
        self.current_session = {
            'start_time': time.time(),
            'questions_asked': 0,
            'answers_provided': 0,
            'current_speaker': None,
            'listening_duration': 0,
            'processing_duration': 0
        }
        
        # Start audio processing
        self._start_audio_processing()
        
        # Start web interface
        self._start_web_interface()
        
        # Start listening mode
        self.start_listening()
        
    def _start_audio_processing(self):
        """Start processing audio input"""
        if not self.mic_handler:
            self.logger.warning("Microphone handler not available")
            return
            
        def audio_callback(audio_data):
            if self.listening_mode:
                self._process_audio_chunk(audio_data)
                
        # Start recording with callback
        self.mic_handler.start_recording(callback=audio_callback)
        
    def _process_audio_chunk(self, audio_data):
        """Process incoming audio chunk"""
        try:
            # Check for voice activity
            if self.voice_activation_enabled:
                if self.mic_handler.is_speaking():
                    # Someone is speaking, continue processing
                    self._handle_speech_detected()
                else:
                    # Silence detected, check if we should stop listening
                    self._handle_silence_detected()
                    
            # Transcribe audio
            if self.stt and self.listening_mode:
                transcription = self.stt.transcribe_audio(audio_data)
                if transcription:
                    self._handle_transcription(transcription)
                    
        except Exception as e:
            self.logger.error(f"Error processing audio chunk: {e}")
            
    def _handle_speech_detected(self):
        """Handle when speech is detected"""
        if not self.listening_mode:
            self.logger.info("Speech detected, resuming listening mode")
            self.start_listening()
            
    def _handle_silence_detected(self):
        """Handle when silence is detected"""
        if self.listening_mode and self.voice_activation_enabled:
            # Check if silence has been ongoing for the specified duration
            if hasattr(self, '_silence_start_time'):
                silence_duration = time.time() - self._silence_start_time
                if silence_duration >= self.silence_duration:
                    self.logger.info(f"Silence detected for {silence_duration:.1f}s, stopping listening")
                    self.stop_listening()
            else:
                self._silence_start_time = time.time()
        else:
            self._silence_start_time = None
            
    def _handle_transcription(self, transcription: str):
        """Handle transcribed text"""
        self.logger.info(f"Transcription: {transcription}")
        
        # Emit to web interface
        if self.socketio:
            self.socketio.emit('transcription', {'text': transcription})
            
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
        # Try retrieval first
        if self.knowledge_base:
            retrieved_answer = self.knowledge_base.get_answer(question)
            if retrieved_answer:
                self.logger.info("Using retrieved answer")
                return retrieved_answer
                
        # Fall back to LLM generation
        if self.answer_generator:
            generated_answer = self.answer_generator.generate_answer(question)
            if generated_answer:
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
            
        try:
            # Speak in a separate thread to avoid blocking
            def speak():
                self.tts_engine.say(answer)
                self.tts_engine.runAndWait()
                
            threading.Thread(target=speak, daemon=True).start()
            
        except Exception as e:
            self.logger.error(f"Error speaking answer: {e}")
            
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
        
        if self.socketio:
            self.socketio.emit('listening_started', {
                'timestamp': time.time(),
                'message': 'Listening for questions...'
            })
            
        self.logger.info("Started listening mode")
        
    def stop_listening(self):
        """Stop listening mode"""
        self.listening_mode = False
        
        if self.socketio:
            self.socketio.emit('listening_stopped', {
                'timestamp': time.time(),
                'message': 'Processing...'
            })
            
        self.logger.info("Stopped listening mode")
        
    def _start_web_interface(self):
        """Start the web interface"""
        if not self.app:
            return
            
        try:
            host = self.config.get('ui.host', 'localhost')
            port = self.config.get('ui.port', 5000)
            debug = self.config.get('ui.debug', False)
            
            self.logger.info(f"Starting web interface on {host}:{port}")
            
            # Start in a separate thread
            def run_web_interface():
                self.socketio.run(self.app, host=host, port=port, debug=debug)
                
            threading.Thread(target=run_web_interface, daemon=True).start()
            
        except Exception as e:
            self.logger.error(f"Error starting web interface: {e}")
            
    def stop_session(self):
        """Stop the current interview session"""
        self.logger.info("Stopping interview session")
        
        # Stop audio recording
        if self.mic_handler:
            self.mic_handler.stop_recording()
            
        # Clear session
        self.current_session = None
        self.listening_mode = False
        
        # Emit to web interface
        if self.socketio:
            self.socketio.emit('session_ended', {'message': 'Interview session ended'})
            
    def get_session_summary(self) -> Dict:
        """Get summary of the current session"""
        if not self.current_session:
            return {}
            
        duration = time.time() - self.current_session['start_time']
        
        return {
            'duration_minutes': duration / 60,
            'questions_asked': self.current_session['questions_asked'],
            'answers_provided': self.current_session['answers_provided'],
            'conversation_history': self.conversation_history,
            'listening_mode': self.listening_mode,
            'voice_activation_enabled': self.voice_activation_enabled
        }
        
    def toggle_voice_activation(self):
        """Toggle voice activation on/off"""
        self.voice_activation_enabled = not self.voice_activation_enabled
        self.logger.info(f"Voice activation {'enabled' if self.voice_activation_enabled else 'disabled'}")
        
        if self.socketio:
            self.socketio.emit('voice_activation_toggled', {
                'enabled': self.voice_activation_enabled
            })
            
    def get_audio_stats(self) -> Dict:
        """Get audio statistics"""
        if not self.mic_handler:
            return {}
            
        stats = self.mic_handler.get_audio_stats()
        stats['listening_mode'] = self.listening_mode
        stats['voice_activation_enabled'] = self.voice_activation_enabled
        
        return stats 