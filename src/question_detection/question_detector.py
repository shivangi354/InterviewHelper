"""
Question Detection Module

Detects questions in transcribed text using multiple approaches:
1. Rule-based pattern matching
2. spaCy NLP analysis
3. Machine learning classification
4. LLM-based classification
"""

import logging
import re
import spacy
import openai
from typing import List, Dict, Tuple, Optional
from transformers import pipeline
from utils.logger import log_question_detection_event


class QuestionDetector:
    """Detects questions in text using multiple approaches"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Question detection parameters
        self.confidence_threshold = config.get('question_detection.confidence_threshold', 0.7)
        self.min_question_length = config.get('question_detection.min_length', 10)
        
        # Initialize models
        self.nlp = None
        self._initialize_spacy()
        
        self.classifier = None
        self._initialize_classifier()
        
        self.llm_enabled = config.get('question_detection.llm_enabled', True)
        self.openai_client = None
        self._initialize_llm()
        
        # Interview-specific question patterns
        self.interview_question_patterns = [
            r'\b(experience|background|skills|projects|challenges|solutions)\b',
            r'\b(algorithm|data structure|design pattern|framework|technology)\b',
            r'\b(team|leadership|communication|problem solving|learning)\b'
        ]
        
        # Question patterns for rule-based detection
        self.question_patterns = [
            r'\?$',  # Ends with question mark
            r'\b(what|who|where|when|why|how|which|whose|whom)\b',
            r'\b(can|could|would|should|will|do|does|did|is|are|was|were)\s+\w+',
            r'\b(tell me about|explain|describe|give an example of)\b',
            r'\b(what is|what are|how do|how does|when do|where do)\b'
        ]
        
    def _initialize_spacy(self):
        """Initialize spaCy model"""
        try:
            model_name = self.config.get('question_detection.spacy_model', 'en_core_web_sm')
            self.nlp = spacy.load(model_name)
            self.logger.info(f"Initialized spaCy model: {model_name}")
        except OSError:
            # Try to download the model
            try:
                import subprocess
                subprocess.run(['python', '-m', 'spacy', 'download', 'en_core_web_sm'], check=True)
                self.nlp = spacy.load('en_core_web_sm')
                self.logger.info("Downloaded and initialized spaCy model: en_core_web_sm")
            except Exception as e:
                self.logger.warning(f"Could not load spaCy model: {e}")
                self.nlp = None
                
    def _initialize_classifier(self):
        """Initialize question classification model"""
        try:
            model_name = self.config.get('question_detection.classifier_model', 'distilbert-base-uncased')
            self.classifier = pipeline(
                "text-classification",
                model=model_name,
                return_all_scores=True
            )
            self.logger.info(f"Initialized question classifier: {model_name}")
        except Exception as e:
            self.logger.error(f"Error initializing classifier: {e}")
            
    def _initialize_llm(self):
        """Initialize LLM for question classification"""
        if self.llm_enabled:
            try:
                api_key = self.config.get('llm.openai_api_key')
                if api_key:
                    self.openai_client = openai.OpenAI(api_key=api_key)
                    self.logger.info("Initialized OpenAI client for question classification")
                else:
                    self.logger.warning("No OpenAI API key provided for LLM classification")
            except Exception as e:
                self.logger.error(f"Error initializing LLM: {e}")
                
    def extract_interviewer_sentences(self, transcription_segments: List[Dict]) -> List[str]:
        """Extract all sentences spoken by the interviewer"""
        interviewer_sentences = []
        
        for segment in transcription_segments:
            if segment.get('speaker') == 'interviewer':
                text = segment.get('text', '').strip()
                if text:
                    # Split into sentences using spaCy
                    if self.nlp:
                        doc = self.nlp(text)
                        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                        interviewer_sentences.extend(sentences)
                    else:
                        # Fallback to simple sentence splitting
                        sentences = self._simple_sentence_split(text)
                        interviewer_sentences.extend(sentences)
                        
        return interviewer_sentences
        
    def detect_questions(self, text: str) -> List[Dict]:
        """Detect questions in the given text using multiple approaches"""
        if not text or len(text.strip()) < self.min_question_length:
            return []
            
        questions = []
        
        # Split text into sentences
        sentences = self._split_into_sentences(text)
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Check if sentence is a question using multiple methods
            is_question, confidence, method = self._is_question_multimodal(sentence)
            
            if is_question and confidence >= self.confidence_threshold:
                question_info = {
                    'text': sentence,
                    'confidence': confidence,
                    'method': method,
                    'position': i,
                    'start_char': text.find(sentence),
                    'end_char': text.find(sentence) + len(sentence)
                }
                
                questions.append(question_info)
                
                # Log question detection event
                log_question_detection_event(
                    text=sentence,
                    is_question=True,
                    confidence=confidence,
                    method=method
                )
                
                self.logger.info(f"Question detected - Text: '{sentence}', "
                               f"Confidence: {confidence:.3f}, Method: {method}")
            else:
                # Log non-question detection
                log_question_detection_event(
                    text=sentence,
                    is_question=False,
                    confidence=confidence,
                    method=method
                )
                
        return questions
        
    def _is_question_multimodal(self, text: str) -> Tuple[bool, float, str]:
        """Check if text is a question using multiple methods"""
        text_lower = text.lower().strip()
        
        # Method 1: Rule-based patterns
        rule_confidence = self._rule_based_question_detection(text_lower)
        if rule_confidence > 0.8:
            return True, rule_confidence, "rule_based"
            
        # Method 2: spaCy NLP analysis
        if self.nlp:
            spacy_confidence = self._spacy_question_detection(text)
            if spacy_confidence > 0.7:
                return True, spacy_confidence, "spacy"
                
        # Method 3: ML classifier
        if self.classifier:
            ml_confidence = self._ml_question_detection(text)
            if ml_confidence > 0.6:
                return True, ml_confidence, "ml_classifier"
                
        # Method 4: LLM classification
        if self.llm_enabled and self.openai_client:
            llm_confidence = self._llm_question_detection(text)
            if llm_confidence > 0.5:
                return True, llm_confidence, "llm"
                
        return False, 0.0, "none"
        
    def _rule_based_question_detection(self, text: str) -> float:
        """Rule-based question detection"""
        confidence = 0.0
        
        # Check for question mark
        if text.endswith('?'):
            confidence += 0.4
            
        # Check for interrogative words
        interrogative_words = ['what', 'who', 'where', 'when', 'why', 'how', 'which', 'whose', 'whom']
        if any(word in text for word in interrogative_words):
            confidence += 0.3
            
        # Check for question patterns
        for pattern in self.question_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                confidence += 0.2
                break
                
        # Check for interview-specific patterns
        for pattern in self.interview_question_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                confidence += 0.1
                break
                
        return min(confidence, 1.0)
        
    def _spacy_question_detection(self, text: str) -> float:
        """spaCy-based question detection"""
        try:
            doc = self.nlp(text)
            confidence = 0.0
            
            # Check for question mark
            if text.endswith('?'):
                confidence += 0.3
                
            # Check for interrogative pronouns
            interrogative_pronouns = ['what', 'who', 'where', 'when', 'why', 'how', 'which', 'whose', 'whom']
            for token in doc:
                if token.text.lower() in interrogative_pronouns:
                    confidence += 0.3
                    break
                    
            # Check for auxiliary verbs at the beginning
            aux_verbs = ['do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'is', 'are', 'was', 'were']
            if doc and doc[0].text.lower() in aux_verbs:
                confidence += 0.2
                
            # Check for question structure
            if self._has_interrogative_structure(text):
                confidence += 0.2
                
            return min(confidence, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error in spaCy question detection: {e}")
            return 0.0
            
    def _ml_question_detection(self, text: str) -> float:
        """Machine learning-based question detection"""
        try:
            # This would require a pre-trained question classification model
            # For now, we'll use a simple heuristic
            result = self.classifier(text)
            
            # Extract confidence scores
            for prediction in result[0]:
                if 'question' in prediction['label'].lower():
                    return prediction['score']
                    
            return 0.0
            
        except Exception as e:
            self.logger.error(f"Error in ML question detection: {e}")
            return 0.0
            
    def _llm_question_detection(self, text: str) -> float:
        """LLM-based question detection"""
        try:
            prompt = f"""Determine if the following text is a question. Respond with only 'yes' or 'no'.

Text: "{text}"

Is this a question?"""

            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0.1
            )
            
            answer = response.choices[0].message.content.strip().lower()
            
            if 'yes' in answer:
                return 0.9
            elif 'no' in answer:
                return 0.1
            else:
                return 0.5
                
        except Exception as e:
            self.logger.error(f"Error in LLM question detection: {e}")
            return 0.0
            
    def _has_interrogative_structure(self, text: str) -> bool:
        """Check if text has interrogative structure"""
        # Simple heuristic: check if sentence starts with auxiliary verb
        aux_verbs = ['do', 'does', 'did', 'can', 'could', 'will', 'would', 'should', 'is', 'are', 'was', 'were']
        words = text.lower().split()
        return words and words[0] in aux_verbs
        
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        else:
            return self._simple_sentence_split(text)
            
    def _simple_sentence_split(self, text: str) -> List[str]:
        """Simple sentence splitting fallback"""
        # Split by common sentence endings
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
        
    def is_interviewer_question(self, question: Dict, speaker_id: str = None) -> bool:
        """Check if the question is from the interviewer"""
        # Check if speaker is explicitly marked as interviewer
        if speaker_id == 'interviewer' or speaker_id.startswith('SPEAKER_00'):
            return True
            
        # Additional checks could be added here
        return True  # Default to True for now
        
    def extract_question_intent(self, question: str) -> Dict:
        """Extract intent and category from question"""
        intent = {
            'category': 'general',
            'keywords': [],
            'complexity': 'medium'
        }
        
        if self.nlp:
            doc = self.nlp(question.lower())
            
            # Extract keywords
            keywords = [token.text for token in doc if token.pos_ in ['NOUN', 'VERB', 'ADJ']]
            intent['keywords'] = keywords[:5]  # Top 5 keywords
            
            # Determine category based on keywords
            tech_keywords = ['algorithm', 'data structure', 'programming', 'code', 'software', 'system']
            if any(keyword in question.lower() for keyword in tech_keywords):
                intent['category'] = 'technical'
                
            # Determine complexity based on question length and structure
            if len(question.split()) > 15:
                intent['complexity'] = 'high'
            elif len(question.split()) < 8:
                intent['complexity'] = 'low'
                
        return intent 