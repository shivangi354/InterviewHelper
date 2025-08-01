"""
Knowledge Base Retrieval Module

Provides retrieval-based answers from a knowledge base of interview questions and answers.
Supports FAISS/Pinecone for vector search and predefined QA pairs.
"""

import logging
import chromadb
import numpy as np
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer
import json
import os
import faiss
from pathlib import Path


class KnowledgeBase:
    """Manages knowledge base for retrieval-based answers"""
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize vector database
        self.chroma_client = None
        self.collection = None
        self._initialize_database()
        
        # Initialize sentence transformer
        self.embedding_model = None
        self._initialize_embedding_model()
        
        # FAISS index for faster search
        self.faiss_index = None
        self.faiss_vectors = []
        self.faiss_metadata = []
        
        # Knowledge base parameters
        self.similarity_threshold = config.get('retrieval.similarity_threshold', 0.7)
        self.max_results = config.get('retrieval.max_results', 5)
        
        # Load predefined QA pairs
        self._load_predefined_qa_pairs()
        
    def _initialize_database(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Initialize ChromaDB client
            self.chroma_client = chromadb.Client()
            
            # Create or get collection
            collection_name = self.config.get('retrieval.collection_name', 'interview_qa')
            self.collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            self.logger.info(f"Initialized ChromaDB collection: {collection_name}")
            
        except Exception as e:
            self.logger.error(f"Error initializing database: {e}")
            
    def _initialize_embedding_model(self):
        """Initialize sentence transformer for embeddings"""
        try:
            model_name = self.config.get('retrieval.embedding_model', 'all-MiniLM-L6-v2')
            self.embedding_model = SentenceTransformer(model_name)
            self.logger.info(f"Initialized embedding model: {model_name}")
            
        except Exception as e:
            self.logger.error(f"Error initializing embedding model: {e}")
            
    def _load_predefined_qa_pairs(self):
        """Load predefined QA pairs for different categories"""
        self.predefined_qa_pairs = {
            'python': [
                {
                    'question': 'What is a list comprehension in Python?',
                    'answer': 'List comprehension is a concise way to create lists in Python. It provides a shorter syntax when you want to create a new list based on the values of an existing list. Example: [x**2 for x in range(10)] creates a list of squares from 0 to 9.'
                },
                {
                    'question': 'Explain the difference between list and tuple in Python.',
                    'answer': 'Lists are mutable (can be changed after creation) while tuples are immutable (cannot be changed). Lists use square brackets [] and tuples use parentheses (). Lists are typically used for collections of similar items, while tuples are used for collections of related items that shouldn\'t change.'
                },
                {
                    'question': 'What is the GIL in Python?',
                    'answer': 'The Global Interpreter Lock (GIL) is a mutex that protects access to Python objects, preventing multiple native threads from executing Python bytecodes simultaneously. This lock is necessary mainly because CPython\'s memory management is not thread-safe.'
                }
            ],
            'machine_learning': [
                {
                    'question': 'What is overfitting in machine learning?',
                    'answer': 'Overfitting occurs when a model learns the training data too well, including noise and irrelevant patterns, leading to poor generalization on unseen data. It can be prevented through regularization, cross-validation, early stopping, and using more training data.'
                },
                {
                    'question': 'Explain the difference between supervised and unsupervised learning.',
                    'answer': 'Supervised learning uses labeled training data to learn a mapping from inputs to outputs. Unsupervised learning finds hidden patterns in unlabeled data. Supervised learning includes classification and regression, while unsupervised learning includes clustering and dimensionality reduction.'
                },
                {
                    'question': 'What is cross-validation?',
                    'answer': 'Cross-validation is a technique to assess how well a model will generalize to new data. It involves splitting the data into multiple folds, training the model on some folds and testing on others, then averaging the results. Common methods include k-fold and leave-one-out cross-validation.'
                }
            ],
            'sql': [
                {
                    'question': 'What is the difference between INNER JOIN and LEFT JOIN?',
                    'answer': 'INNER JOIN returns only the rows that have matching values in both tables. LEFT JOIN returns all rows from the left table and matching rows from the right table, with NULL values for non-matching rows. INNER JOIN is more restrictive, while LEFT JOIN preserves all records from the left table.'
                },
                {
                    'question': 'Explain the difference between WHERE and HAVING clauses.',
                    'answer': 'WHERE filters rows before grouping, while HAVING filters groups after GROUP BY. WHERE can use any column, but HAVING can only use columns that are part of the GROUP BY clause or aggregate functions. WHERE is processed before GROUP BY, HAVING after.'
                },
                {
                    'question': 'What is a subquery in SQL?',
                    'answer': 'A subquery is a query nested inside another query. It can be used in SELECT, FROM, WHERE, and HAVING clauses. Subqueries can return single values, lists, or tables. They are useful for complex queries that require multiple steps or comparisons.'
                }
            ],
            'algorithms': [
                {
                    'question': 'What is the time complexity of binary search?',
                    'answer': 'Binary search has O(log n) time complexity. It works by repeatedly dividing the search interval in half, making it very efficient for searching in sorted arrays. The space complexity is O(1) for iterative implementation and O(log n) for recursive implementation.'
                },
                {
                    'question': 'Explain the difference between BFS and DFS.',
                    'answer': 'Breadth-First Search (BFS) explores all neighbors at the current depth before moving to the next level, using a queue. Depth-First Search (DFS) explores as far as possible along each branch before backtracking, using a stack or recursion. BFS is better for finding shortest paths, DFS for exploring deep structures.'
                },
                {
                    'question': 'What is dynamic programming?',
                    'answer': 'Dynamic programming is a method for solving complex problems by breaking them down into simpler subproblems. It stores the results of subproblems to avoid redundant calculations. It\'s useful for optimization problems and can be implemented using memoization (top-down) or tabulation (bottom-up).'
                }
            ]
        }
        
        # Add all predefined QA pairs to the knowledge base
        for category, qa_pairs in self.predefined_qa_pairs.items():
            for qa_pair in qa_pairs:
                self.add_qa_pair(qa_pair['question'], qa_pair['answer'], category)
                
        self.logger.info(f"Loaded {sum(len(pairs) for pairs in self.predefined_qa_pairs.values())} predefined QA pairs")
        
    def add_qa_pair(self, question: str, answer: str, category: str = "general", metadata: Dict = None):
        """Add a question-answer pair to the knowledge base"""
        if not self.collection or not self.embedding_model:
            self.logger.warning("Database or embedding model not initialized")
            return False
            
        try:
            # Generate embedding for the question
            embedding = self.embedding_model.encode([question])[0].tolist()
            
            # Prepare metadata
            qa_metadata = {
                "category": category,
                "question": question,
                "answer": answer
            }
            
            if metadata:
                qa_metadata.update(metadata)
                
            # Add to collection
            self.collection.add(
                embeddings=[embedding],
                documents=[question],
                metadatas=[qa_metadata],
                ids=[f"qa_{len(self.collection.get()['ids'])}"]
            )
            
            # Add to FAISS index
            self._add_to_faiss(embedding, qa_metadata)
            
            self.logger.info(f"Added QA pair to knowledge base: {question[:50]}...")
            return True
            
        except Exception as e:
            self.logger.error(f"Error adding QA pair: {e}")
            return False
            
    def _add_to_faiss(self, embedding: List[float], metadata: Dict):
        """Add embedding to FAISS index"""
        try:
            embedding_array = np.array([embedding], dtype=np.float32)
            
            if self.faiss_index is None:
                # Initialize FAISS index
                dimension = len(embedding)
                self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
                
            self.faiss_index.add(embedding_array)
            self.faiss_metadata.append(metadata)
            
        except Exception as e:
            self.logger.error(f"Error adding to FAISS: {e}")
            
    def search_similar_questions(self, query: str, category: str = None) -> List[Dict]:
        """Search for similar questions in the knowledge base"""
        if not self.collection or not self.embedding_model:
            self.logger.warning("Database or embedding model not initialized")
            return []
            
        try:
            # Generate embedding for the query
            query_embedding = self.embedding_model.encode([query])[0].tolist()
            
            # Search using FAISS if available
            if self.faiss_index is not None and len(self.faiss_metadata) > 0:
                return self._search_with_faiss(query_embedding, category)
            else:
                return self._search_with_chroma(query_embedding, category)
                
        except Exception as e:
            self.logger.error(f"Error searching similar questions: {e}")
            return []
            
    def _search_with_faiss(self, query_embedding: List[float], category: str = None) -> List[Dict]:
        """Search using FAISS index"""
        try:
            query_array = np.array([query_embedding], dtype=np.float32)
            
            # Search in FAISS
            scores, indices = self.faiss_index.search(query_array, self.max_results)
            
            similar_questions = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.faiss_metadata):
                    metadata = self.faiss_metadata[idx]
                    
                    # Filter by category if specified
                    if category and metadata.get('category') != category:
                        continue
                        
                    similarity = float(score)  # FAISS returns inner product scores
                    
                    if similarity >= self.similarity_threshold:
                        similar_questions.append({
                            'question': metadata.get('question', ''),
                            'answer': metadata.get('answer', ''),
                            'category': metadata.get('category', 'general'),
                            'similarity': similarity,
                            'metadata': metadata
                        })
                        
            return similar_questions
            
        except Exception as e:
            self.logger.error(f"Error in FAISS search: {e}")
            return []
            
    def _search_with_chroma(self, query_embedding: List[float], category: str = None) -> List[Dict]:
        """Search using ChromaDB"""
        try:
            # Prepare where clause for category filtering
            where_clause = None
            if category:
                where_clause = {"category": category}
                
            # Search in collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.max_results,
                where=where_clause
            )
            
            # Process results
            similar_questions = []
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                similarity = 1 - distance  # Convert distance to similarity
                
                if similarity >= self.similarity_threshold:
                    similar_questions.append({
                        'question': doc,
                        'answer': metadata.get('answer', ''),
                        'category': metadata.get('category', 'general'),
                        'similarity': similarity,
                        'metadata': metadata
                    })
                    
            return similar_questions
            
        except Exception as e:
            self.logger.error(f"Error in ChromaDB search: {e}")
            return []
            
    def get_answer(self, question: str, category: str = None) -> Optional[str]:
        """Get the best answer for a given question"""
        similar_questions = self.search_similar_questions(question, category)
        
        if not similar_questions:
            return None
            
        # Return the most similar answer
        best_match = max(similar_questions, key=lambda x: x['similarity'])
        return best_match['answer']
        
    def get_answers_by_category(self, category: str) -> List[Dict]:
        """Get all QA pairs for a specific category"""
        if not self.collection:
            return []
            
        try:
            results = self.collection.get(where={"category": category})
            
            qa_pairs = []
            for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
                qa_pairs.append({
                    'question': doc,
                    'answer': metadata.get('answer', ''),
                    'category': metadata.get('category', 'general')
                })
                
            return qa_pairs
            
        except Exception as e:
            self.logger.error(f"Error getting answers by category: {e}")
            return []
            
    def load_qa_data(self, file_path: str):
        """Load question-answer data from a JSON file"""
        try:
            if not os.path.exists(file_path):
                self.logger.warning(f"QA data file not found: {file_path}")
                return
                
            with open(file_path, 'r') as f:
                qa_data = json.load(f)
                
            for item in qa_data:
                question = item.get('question', '')
                answer = item.get('answer', '')
                category = item.get('category', 'general')
                metadata = item.get('metadata', {})
                
                if question and answer:
                    self.add_qa_pair(question, answer, category, metadata)
                    
            self.logger.info(f"Loaded {len(qa_data)} QA pairs from {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error loading QA data: {e}")
            
    def export_qa_data(self, file_path: str):
        """Export all QA pairs to a JSON file"""
        try:
            if not self.collection:
                self.logger.warning("Database not initialized")
                return
                
            # Get all data from collection
            all_data = self.collection.get()
            
            qa_data = []
            for i, (doc, metadata) in enumerate(zip(all_data['documents'], all_data['metadatas'])):
                qa_data.append({
                    'question': doc,
                    'answer': metadata.get('answer', ''),
                    'category': metadata.get('category', 'general'),
                    'metadata': metadata
                })
                
            # Save to file
            with open(file_path, 'w') as f:
                json.dump(qa_data, f, indent=2)
                
            self.logger.info(f"Exported {len(qa_data)} QA pairs to {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting QA data: {e}")
            
    def get_statistics(self) -> Dict:
        """Get statistics about the knowledge base"""
        if not self.collection:
            return {}
            
        try:
            all_data = self.collection.get()
            
            # Count by category
            categories = {}
            for metadata in all_data['metadatas']:
                category = metadata.get('category', 'general')
                categories[category] = categories.get(category, 0) + 1
                
            return {
                'total_qa_pairs': len(all_data['documents']),
                'categories': categories,
                'collection_name': self.collection.name,
                'faiss_index_size': len(self.faiss_metadata) if self.faiss_index else 0
            }
            
        except Exception as e:
            self.logger.error(f"Error getting statistics: {e}")
            return {} 