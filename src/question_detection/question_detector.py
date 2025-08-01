"""
Question Detection (NLP) Module

Extract sentences by interviewer and identify if they are questions.
Uses spaCy + Rule-based + LLM classification.
"""

import logging
import re
import spacy
from typing import List, Dict, Optional, Tuple
from transformers import pipeline
import openai


class QuestionDetector:
    """Detects questions in transcribed text using NLP and ML"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Question detection parameters
        self.confidence_threshold = config.get('question_detection.confidence_threshold', 0.7)
        self.min_question_length = config.get('question_detection.min_length', 10)
        
        # Initialize spaCy
        self.nlp = None
        self._initialize_spacy()
        
        # Initialize question classification model
        self.classifier = None
        self._initialize_classifier()
        
        # LLM classification
        self.llm_enabled = config.get('question_detection.llm_enabled', True)
        self.openai_client = None
        self._initialize_llm()
        
        # Question patterns
        self.question_patterns = [
            r'\b(what|who|where|when|why|how|which|whose|whom)\b',
            r'\b(can|could|would|will|should|do|does|did|is|are|was|were)\s+\w+',
            r'\?$',
            r'\b(tell me about|explain|describe|give me|show me)\b',
            r'\b(what do you think|how do you feel|what is your opinion)\b'
        ]
        
        # Interview-specific patterns
        self.interview_question_patterns = [
            r'\b(experience|background|skills|projects|challenges|solutions)\b',
            r'\b(algorithm|data structure|design pattern|framework|technology)\b',
            r'\b(team|leadership|communication|problem solving|learning)\b'
        ]
        
    def _initialize_spacy(self):
        """Initialize spaCy NLP model"""
        try:
            model_name = self.config.get('question_detection.spacy_model', 'en_core_web_sm')
            self.nlp = spacy.load(model_name)
            self.logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            # Try to download the model
            try:
                import subprocess
                subprocess.run([spacy.util.get_package(model_name)], check=True)
                self.nlp = spacy.load(model_name)
                self.logger.info(f"Downloaded and loaded spaCy model: {model_name}")
            except Exception as e:
                self.logger.error(f"Error loading spaCy model: {e}")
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
                questions.append({
                    'text': sentence,
                    'confidence': confidence,
                    'method': method,
                    'position': i,
                    'start_char': text.find(sentence),
                    'end_char': text.find(sentence) + len(sentence)
                })
                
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
            
        # Check for question words
        for pattern in self.question_patterns:
            if re.search(pattern, text):
                confidence += 0.3
                break
                
        # Check for interview-specific patterns
        for pattern in self.interview_question_patterns:
            if re.search(pattern, text):
                confidence += 0.2
                break
                
        # Check for interrogative structure
        if self._has_interrogative_structure(text):
            confidence += 0.2
            
        return min(confidence, 1.0)
        
    def _spacy_question_detection(self, text: str) -> float:
        """Question detection using spaCy NLP"""
        try:
            doc = self.nlp(text)
            
            # Check for question mark
            if text.endswith('?'):
                return 0.8
                
            # Check for interrogative pronouns
            interrogative_pronouns = ['what', 'who', 'where', 'when', 'why', 'how', 'which']
            for token in doc:
                if token.text.lower() in interrogative_pronouns:
                    return 0.7
                    
            # Check for auxiliary verb inversion (question structure)
            for i, token in enumerate(doc):
                if token.dep_ == 'aux' and i == 0:
                    return 0.6
                    
            return 0.0
            
        except Exception as e:
            self.logger.error(f"Error in spaCy question detection: {e}")
            return 0.0
            
    def _ml_question_detection(self, text: str) -> float:
        """Question detection using ML classifier"""
        try:
            result = self.classifier(text)
            
            # Assuming the model returns scores for [not_question, question]
            if len(result) > 0 and len(result[0]) > 1:
                question_score = result[0][1]['score']  # Assuming index 1 is question
                return question_score
                
            return 0.0
            
        except Exception as e:
            self.logger.error(f"Error in ML question detection: {e}")
            return 0.0
            
    def _llm_question_detection(self, text: str) -> float:
        """Question detection using LLM"""
        try:
            prompt = f"""
            Determine if the following text is a question. Respond with only 'yes' or 'no'.
            
            Text: "{text}"
            
            Is this a question? (yes/no):
            """
            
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
        """Check if text has interrogative sentence structure"""
        aux_verbs = ['is', 'are', 'was', 'were', 'do', 'does', 'did', 'have', 'has', 'had', 
                    'can', 'could', 'will', 'would', 'should', 'may', 'might']
        words = text.lower().split()
        
        if words and words[0] in aux_verbs:
            return True
            
        return False
        
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using spaCy or fallback"""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        else:
            return self._simple_sentence_split(text)
            
    def _simple_sentence_split(self, text: str) -> List[str]:
        """Simple sentence splitting fallback"""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
        
    def is_interviewer_question(self, question: Dict, speaker_id: str = None) -> bool:
        """Determine if question is from interviewer"""
        if speaker_id:
            return speaker_id == 'interviewer' or speaker_id.startswith('SPEAKER_00')
        return True  # Default assumption
        
    def extract_question_intent(self, question: str) -> Dict:
        """Extract intent and key information from question"""
        intent = {
            'type': 'general',
            'topic': None,
            'keywords': [],
            'complexity': 'medium',
            'category': 'general'
        }
        
        if not self.nlp:
            return intent
            
        doc = self.nlp(question.lower())
        
        # Analyze question type
        if any(word in question.lower() for word in ['what', 'which', 'who']):
            intent['type'] = 'information'
        elif any(word in question.lower() for word in ['how', 'why']):
            intent['type'] = 'explanation'
        elif any(word in question.lower() for word in ['when', 'where']):
            intent['type'] = 'location_time'
        elif '?' in question:
            intent['type'] = 'yes_no'
            
        # Extract keywords
        keywords = []
        for token in doc:
            if token.pos_ in ['NOUN', 'VERB', 'ADJ'] and not token.is_stop:
                keywords.append(token.text)
        intent['keywords'] = keywords[:5]  # Top 5 keywords
        
        # Determine category
        tech_keywords = ['algorithm', 'data structure', 'programming', 'code', 'system', 'database']
        if any(keyword in question.lower() for keyword in tech_keywords):
            intent['category'] = 'technical'
        elif any(word in question.lower() for word in ['experience', 'background', 'team']):
            intent['category'] = 'behavioral'
            
        return intent 