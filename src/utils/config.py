"""
Configuration Management Module

Handles application configuration and settings.
"""

import os
import yaml
import logging
from typing import Any, Dict, Optional
from pathlib import Path


class Config:
    """Configuration management class"""
    
    def __init__(self, config_file: str = None):
        self.logger = logging.getLogger(__name__)
        self.config_data = {}
        
        # Load configuration
        self._load_default_config()
        
        # Load config file (default to config/config.yaml if not specified)
        if config_file is None:
            config_file = "config/config.yaml"
        self._load_config_file(config_file)
            
        # Load environment variables
        self._load_environment_variables()
        
    def _load_default_config(self):
        """Load default configuration"""
        self.config_data = {
            # Audio settings
            'audio': {
                'sample_rate': 16000,
                'chunk_size': 1024,
                'channels': 1,
                'format': 'float32'
            },
            
            # Transcription settings
            'transcription': {
                'model': 'base',
                'language': 'en',
                'task': 'transcribe'
            },
            
            # Speaker diarization settings
            'diarization': {
                'min_speakers': 1,
                'max_speakers': 2,
                'huggingface_token': None
            },
            
            # Question detection settings
            'question_detection': {
                'confidence_threshold': 0.7,
                'min_length': 10,
                'model': 'distilbert-base-uncased'
            },
            
            # LLM settings
            'llm': {
                'model': 'gpt-3.5-turbo',
                'max_tokens': 500,
                'temperature': 0.7,
                'openai_api_key': None
            },
            
            # Retrieval settings
            'retrieval': {
                'similarity_threshold': 0.7,
                'max_results': 5,
                'collection_name': 'interview_qa',
                'embedding_model': 'all-MiniLM-L6-v2'
            },
            
            # UI settings
            'ui': {
                'host': 'localhost',
                'port': 8080,  # Changed from 5000 to avoid macOS AirPlay conflict
                'debug': False,
                'tts_rate': 150,
                'tts_volume': 0.8
            },
            
            # Logging settings
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': 'logs/interview_helper.log'
            }
        }
        
    def _load_config_file(self, config_file: str):
        """Load configuration from YAML file"""
        try:
            config_path = Path(config_file)
            if config_path.exists():
                with open(config_path, 'r') as f:
                    file_config = yaml.safe_load(f)
                    
                # Merge with default config
                self._merge_config(file_config)
                self.logger.info(f"Loaded configuration from {config_file}")
            else:
                self.logger.warning(f"Configuration file not found: {config_file}")
                
        except Exception as e:
            self.logger.error(f"Error loading configuration file: {e}")
            
    def _load_environment_variables(self):
        """Load configuration from environment variables"""
        env_mappings = {
            'OPENAI_API_KEY': 'llm.openai_api_key',
            'HUGGINGFACE_TOKEN': 'diarization.huggingface_token',
            'AUDIO_SAMPLE_RATE': 'audio.sample_rate',
            'AUDIO_CHUNK_SIZE': 'audio.chunk_size',
            'UI_HOST': 'ui.host',
            'UI_PORT': 'ui.port',
            'LOG_LEVEL': 'logging.level'
        }
        
        for env_var, config_path in env_mappings.items():
            value = os.getenv(env_var)
            if value:
                self._set_nested_value(config_path, value)
                
    def _merge_config(self, new_config: Dict):
        """Merge new configuration with existing config"""
        def merge_dicts(base, update):
            for key, value in update.items():
                if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                    merge_dicts(base[key], value)
                else:
                    base[key] = value
                    
        merge_dicts(self.config_data, new_config)
        
    def _set_nested_value(self, path: str, value: Any):
        """Set a nested configuration value using dot notation"""
        keys = path.split('.')
        current = self.config_data
        
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
            
        # Convert value type if needed
        if keys[-1] in ['sample_rate', 'chunk_size', 'channels', 'port', 'max_tokens', 'max_results']:
            try:
                value = int(value)
            except ValueError:
                pass
        elif keys[-1] in ['temperature', 'similarity_threshold', 'confidence_threshold', 'tts_volume']:
            try:
                value = float(value)
            except ValueError:
                pass
                
        current[keys[-1]] = value
        
    def get(self, path: str, default: Any = None) -> Any:
        """Get configuration value using dot notation"""
        keys = path.split('.')
        current = self.config_data
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
                
        return current
        
    def set(self, path: str, value: Any):
        """Set configuration value using dot notation"""
        self._set_nested_value(path, value)
        
    def save_config(self, config_file: str):
        """Save current configuration to file"""
        try:
            config_path = Path(config_file)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(config_path, 'w') as f:
                yaml.dump(self.config_data, f, default_flow_style=False, indent=2)
                
            self.logger.info(f"Configuration saved to {config_file}")
            
        except Exception as e:
            self.logger.error(f"Error saving configuration: {e}")
            
    def get_all(self) -> Dict:
        """Get all configuration data"""
        return self.config_data.copy()
        
    def validate_config(self) -> bool:
        """Validate configuration settings"""
        required_settings = [
            'audio.sample_rate',
            'audio.chunk_size',
            'transcription.model',
            'llm.model'
        ]
        
        for setting in required_settings:
            if self.get(setting) is None:
                self.logger.error(f"Missing required configuration: {setting}")
                return False
                
        return True 