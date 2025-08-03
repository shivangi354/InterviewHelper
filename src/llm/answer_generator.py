"""
Answer Generator Module

Generates intelligent answers using LLM and retrieval-based approaches.
Supports few-shot prompting and category-specific answers.
"""

import logging
import openai
import json
import time
from typing import Optional, Dict, List
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import OpenAI
from langchain_community.chat_models import ChatOpenAI
from utils.logger import log_system_output_event


class AnswerGenerator:
    """Generates answers using LLM and retrieval-based approaches"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # LLM configuration
        self.model_name = config.get('llm.model', 'gpt-3.5-turbo')
        self.max_tokens = config.get('llm.max_tokens', 500)
        self.temperature = config.get('llm.temperature', 0.7)
        self.openai_api_key = config.get('llm.openai_api_key')
        
        # Retrieval strategy
        self.retrieval_first = config.get('llm.retrieval_first', True)
        self.retrieval_threshold = config.get('llm.retrieval_threshold', 0.8)
        
        # Initialize LLM
        self.llm = None
        self.openai_client = None
        self._initialize_llm()
        self._load_few_shot_examples()
        
        # Initialize prompts
        self.prompts = self._initialize_prompts()
        
    def _initialize_llm(self):
        """Initialize the LLM client"""
        try:
            if self.openai_api_key:
                # Initialize OpenAI client for direct API calls
                self.openai_client = openai.OpenAI(api_key=self.openai_api_key)
                
                # Initialize LangChain LLM
                if self.model_name.startswith('gpt-'):
                    self.llm = ChatOpenAI(
                        model_name=self.model_name,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        openai_api_key=self.openai_api_key
                    )
                else:
                    self.llm = OpenAI(
                        model_name=self.model_name,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        openai_api_key=self.openai_api_key
                    )
                self.logger.info(f"LLM initialized: {self.model_name}")
            else:
                self.logger.warning("No OpenAI API key provided. LLM functionality will be limited.")
                
        except Exception as e:
            self.logger.error(f"Error initializing LLM: {e}")
            
    def _load_few_shot_examples(self):
        """Load few-shot examples for different question types"""
        self.few_shot_examples = {
            'technical': [
                {
                    'question': 'What is a hash map?',
                    'answer': 'A hash map is a data structure that stores key-value pairs. It uses a hash function to map keys to indices in an array, providing O(1) average time complexity for insertions, deletions, and lookups. Hash maps are commonly used for caching, database indexing, and implementing sets.'
                },
                {
                    'question': 'Explain the difference between a stack and a queue.',
                    'answer': 'A stack is a LIFO (Last In, First Out) data structure where elements are added and removed from the same end. A queue is a FIFO (First In, First Out) data structure where elements are added at one end and removed from the other. Stacks are used for function calls and undo operations, while queues are used for task scheduling and breadth-first search.'
                }
            ],
            'behavioral': [
                {
                    'question': 'Tell me about a time you faced a difficult challenge.',
                    'answer': 'I faced a significant challenge when our team had to deliver a critical feature under a tight deadline. I broke down the problem into smaller tasks, prioritized based on impact, and communicated clearly with stakeholders about realistic timelines. We successfully delivered on time by working collaboratively and staying focused on the most important requirements.'
                },
                {
                    'question': 'How do you handle working with difficult team members?',
                    'answer': 'I focus on understanding their perspective and finding common ground. I communicate openly, listen actively, and try to identify the root cause of any conflicts. I believe in treating everyone with respect and working together to find solutions that benefit the team and project goals.'
                }
            ],
            'coding': [
                {
                    'question': 'Write a function to reverse a string.',
                    'answer': 'Here\'s a Python function to reverse a string:\n\ndef reverse_string(s):\n    return s[::-1]\n\n# Alternative using a loop:\ndef reverse_string_loop(s):\n    result = ""\n    for char in s:\n        result = char + result\n    return result\n\n# Time complexity: O(n), Space complexity: O(n)'
                },
                {
                    'question': 'How would you find the longest common subsequence?',
                    'answer': 'The longest common subsequence can be found using dynamic programming. Here\'s the approach:\n\n1. Create a 2D DP table\n2. If characters match, add 1 to diagonal value\n3. If they don\'t match, take max of left and top values\n4. Backtrack to construct the actual subsequence\n\nTime complexity: O(m*n), Space complexity: O(m*n)'
                }
            ]
        }
        
    def _initialize_prompts(self):
        """Initialize prompt templates for different question types"""
        return {
            'general': PromptTemplate(
                input_variables=["question", "context", "examples"],
                template="""You are an expert interview coach helping a candidate answer questions intelligently and confidently.

Context: {context}

Here are some example Q&A pairs for reference:
{examples}

Question: {question}

Please provide a clear, concise, and professional answer. Focus on being helpful and informative while maintaining confidence and authenticity.

Answer:"""
            ),
            'technical': PromptTemplate(
                input_variables=["question", "context", "examples"],
                template="""You are a technical expert helping with technical interview questions.

Context: {context}

Here are some example technical Q&A pairs:
{examples}

Technical Question: {question}

Provide a comprehensive technical answer that demonstrates:
1. Clear understanding of the concept
2. Practical examples or use cases
3. Time/space complexity where applicable
4. Real-world applications

Answer:"""
            ),
            'behavioral': PromptTemplate(
                input_variables=["question", "context", "examples"],
                template="""You are an expert helping with behavioral interview questions.

Context: {context}

Here are some example behavioral Q&A pairs:
{examples}

Behavioral Question: {question}

Provide a structured answer using the STAR method:
- Situation: Describe the context
- Task: Explain your responsibility
- Action: Detail what you did
- Result: Share the outcome and what you learned

Answer:"""
            ),
            'coding': PromptTemplate(
                input_variables=["question", "context", "examples"],
                template="""You are a coding expert helping with programming interview questions.

Context: {context}

Here are some example coding Q&A pairs:
{examples}

Coding Question: {question}

Provide a solution that includes:
1. Clear problem understanding
2. Algorithm explanation
3. Code implementation
4. Time and space complexity analysis
5. Edge cases and optimizations

Answer:"""
            )
        }
        
    def generate_answer(self, question: str, context: str = "", question_type: str = "general",
                       knowledge_base=None) -> Optional[str]:
        """Generate an answer for the given question"""
        start_time = time.time()
        
        try:
            # Try retrieval-based approach first if enabled
            if self.retrieval_first and knowledge_base:
                retrieved_answer = knowledge_base.get_answer(question)
                if retrieved_answer:
                    response_time = time.time() - start_time
                    
                    # Log retrieval-based answer
                    log_system_output_event(
                        question=question,
                        answer=retrieved_answer,
                        source="retrieval",
                        confidence=0.9
                    )
                    
                    self.logger.info(f"Using retrieved answer - Question: '{question}', "
                                   f"Response time: {response_time:.2f}s")
                    return retrieved_answer
                    
            # Fall back to LLM-based generation
            if self.llm:
                generated_answer = self._generate_llm_answer(question, context, question_type)
                if generated_answer:
                    response_time = time.time() - start_time
                    
                    # Log LLM-generated answer
                    log_system_output_event(
                        question=question,
                        answer=generated_answer,
                        source="llm",
                        confidence=0.8
                    )
                    
                    self.logger.info(f"Using LLM-generated answer - Question: '{question}', "
                                   f"Response time: {response_time:.2f}s")
                    return generated_answer
                    
            self.logger.warning(f"No answer generated for question: '{question}'")
            return None
            
        except Exception as e:
            response_time = time.time() - start_time
            self.logger.error(f"Error generating answer for '{question}': {e}")
            return None
            
    def _generate_llm_answer(self, question: str, context: str, question_type: str) -> Optional[str]:
        """Generate answer using LLM"""
        start_time = time.time()
        
        try:
            prompt_template = self.prompts.get(question_type, self.prompts['general'])
            examples = self._format_few_shot_examples(question_type)
            
            input_vars = {
                "question": question,
                "context": context,
                "examples": examples
            }
            
            chain = LLMChain(llm=self.llm, prompt=prompt_template)
            response = chain.run(input_vars)
            
            generated_answer = response.strip()
            generation_time = time.time() - start_time
            
            self.logger.info(f"LLM answer generated - Question: '{question}', "
                           f"Type: {question_type}, Generation time: {generation_time:.2f}s")
            
            return generated_answer
            
        except Exception as e:
            generation_time = time.time() - start_time
            self.logger.error(f"Error generating LLM answer for '{question}': {e}")
            return None
            
    def _format_few_shot_examples(self, question_type: str) -> str:
        """Format few-shot examples for the prompt"""
        examples = self.few_shot_examples.get(question_type, [])
        
        if not examples:
            return "No specific examples available."
            
        formatted = []
        for i, example in enumerate(examples[:3], 1):  # Limit to 3 examples
            formatted.append(f"Example {i}:")
            formatted.append(f"Q: {example['question']}")
            formatted.append(f"A: {example['answer']}")
            formatted.append("")
            
        return "\n".join(formatted)
        
    def generate_answer_with_retrieval(self, question: str, knowledge_base) -> Optional[str]:
        """Generate answer with explicit retrieval first approach"""
        start_time = time.time()
        
        try:
            # Get similar questions from knowledge base
            similar_questions = knowledge_base.search_similar_questions(question)
            
            if similar_questions:
                # Use the most similar answer
                best_match = similar_questions[0]
                if best_match.get('similarity', 0) >= self.retrieval_threshold:
                    response_time = time.time() - start_time
                    
                    # Log hybrid answer
                    log_system_output_event(
                        question=question,
                        answer=best_match.get('answer', ''),
                        source="hybrid",
                        confidence=best_match.get('similarity', 0.8)
                    )
                    
                    self.logger.info(f"Using hybrid answer - Question: '{question}', "
                                   f"Similarity: {best_match.get('similarity', 0):.3f}, "
                                   f"Response time: {response_time:.2f}s")
                    return best_match.get('answer')
                    
            # Fall back to LLM generation
            llm_answer = self._generate_llm_answer(question, "", "general")
            if llm_answer:
                response_time = time.time() - start_time
                
                # Log LLM fallback answer
                log_system_output_event(
                    question=question,
                    answer=llm_answer,
                    source="llm_fallback",
                    confidence=0.7
                )
                
                self.logger.info(f"Using LLM fallback answer - Question: '{question}', "
                               f"Response time: {response_time:.2f}s")
                return llm_answer
            
            return None
            
        except Exception as e:
            response_time = time.time() - start_time
            self.logger.error(f"Error in retrieval-based answer generation for '{question}': {e}")
            return None
            
    def get_answer_confidence(self, question: str, answer: str) -> float:
        """Get confidence score for an answer using LLM"""
        start_time = time.time()
        
        try:
            if not self.openai_client:
                return 0.5  # Default confidence if no API key
                
            prompt = f"""Rate the confidence level (0-1) of this answer for the given question.

Question: {question}
Answer: {answer}

Consider:
- Accuracy of information
- Completeness of response
- Relevance to the question
- Clarity and professionalism

Provide only a number between 0 and 1:"""

            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0.1
            )
            
            try:
                confidence = float(response.choices[0].message.content.strip())
                confidence = max(0.0, min(1.0, confidence))  # Clamp between 0 and 1
                
                confidence_time = time.time() - start_time
                self.logger.info(f"Answer confidence calculated - Question: '{question}', "
                               f"Confidence: {confidence:.3f}, Time: {confidence_time:.2f}s")
                
                return confidence
            except ValueError:
                self.logger.warning(f"Could not parse confidence score for question: '{question}'")
                return 0.5
                
        except Exception as e:
            confidence_time = time.time() - start_time
            self.logger.error(f"Error getting answer confidence for '{question}': {e}")
            return 0.5 