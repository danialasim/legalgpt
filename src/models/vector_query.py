"""
Vector Database Query Interface with Groq Integration
Provides retrieval capabilities for the Groq-based LegalGPT interface
"""

import os
import sys
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json
import pickle
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root / "src"))

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LegalVectorDB:
    """
    Vector database interface for legal document retrieval
    Supports FAISS indexing with legal document chunks
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """Initialize vector database interface"""
        self.db_path = db_path or str(project_root / "data" / "vector_db")
        self.embedding_model = None
        self.index = None
        self.documents = []
        self.metadata = []
        self.is_loaded = False
        
        # Initialize embedding model
        self._initialize_embedding_model()
        
        # Try to load existing vector database
        self._load_vector_db()
    
    def _initialize_embedding_model(self):
        """Initialize sentence transformer model for embeddings"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.warning("SentenceTransformers not available. Install with: pip install sentence-transformers")
            return
            
        try:
            # Use a legal-friendly embedding model
            model_name = "BAAI/bge-large-en-v1.5"  # Good for legal text
            self.embedding_model = SentenceTransformer(model_name)
            logger.info(f"Initialized embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {e}")
    
    def _load_vector_db(self):
        """Load existing vector database if available"""
        try:
            # Check for FAISS index
            index_path = Path(self.db_path) / "legal_index.faiss"
            docs_path = Path(self.db_path) / "documents.pkl"
            metadata_path = Path(self.db_path) / "metadata.pkl"
            
            if all(path.exists() for path in [index_path, docs_path, metadata_path]):
                if FAISS_AVAILABLE:
                    self.index = faiss.read_index(str(index_path))
                    
                    with open(docs_path, 'rb') as f:
                        self.documents = pickle.load(f)
                    
                    with open(metadata_path, 'rb') as f:
                        self.metadata = pickle.load(f)
                    
                    self.is_loaded = True
                    logger.info(f"Loaded vector database with {len(self.documents)} documents")
                else:
                    logger.warning("FAISS not available. Install with: pip install faiss-cpu")
            else:
                logger.info("No existing vector database found. Will create mock data.")
                self._create_mock_data()
                
        except Exception as e:
            logger.error(f"Error loading vector database: {e}")
            self._create_mock_data()
    
    def _create_mock_data(self):
        """Create mock legal data for demonstration"""
        mock_documents = [
            {
                "text": "The Fourth Amendment to the United States Constitution protects against unreasonable searches and seizures. It requires a warrant based on probable cause for most searches.",
                "source": "U.S. Constitution, Amendment IV",
                "type": "constitutional",
                "citation": "U.S. Const. amend. IV"
            },
            {
                "text": "In negligence law, a plaintiff must prove four elements: duty, breach, causation, and damages. The reasonable person standard is used to determine breach of duty.",
                "source": "Restatement (Third) of Torts",
                "type": "tort_law",
                "citation": "Restatement (Third) of Torts § 3"
            },
            {
                "text": "Contract formation requires offer, acceptance, and consideration. Under the Uniform Commercial Code, contracts for the sale of goods over $500 must be in writing.",
                "source": "Uniform Commercial Code",
                "type": "contract_law",
                "citation": "UCC § 2-201"
            },
            {
                "text": "The Miranda warning must be given to suspects in custody before interrogation. Failure to provide Miranda warnings can result in exclusion of statements.",
                "source": "Miranda v. Arizona",
                "type": "criminal_law",
                "citation": "384 U.S. 436 (1966)"
            },
            {
                "text": "Federal courts have limited jurisdiction and can only hear cases involving federal questions or diversity of citizenship with amount in controversy exceeding $75,000.",
                "source": "28 U.S.C. § 1332",
                "type": "civil_procedure",
                "citation": "28 U.S.C. § 1332"
            },
            {
                "text": "The Equal Protection Clause of the Fourteenth Amendment requires that similarly situated individuals be treated equally under the law. Strict scrutiny applies to suspect classifications.",
                "source": "U.S. Constitution, Amendment XIV",
                "type": "constitutional",
                "citation": "U.S. Const. amend. XIV, § 1"
            },
            {
                "text": "In employment law, Title VII prohibits discrimination based on race, color, religion, sex, or national origin. Employers with 15 or more employees are covered.",
                "source": "Civil Rights Act of 1964",
                "type": "employment_law",
                "citation": "42 U.S.C. § 2000e"
            },
            {
                "text": "Corporate directors owe fiduciary duties of care and loyalty to the corporation and its shareholders. The business judgment rule protects directors' decisions made in good faith.",
                "source": "Delaware General Corporation Law",
                "type": "corporate_law",
                "citation": "Del. Code Ann. tit. 8, § 141"
            }
        ]
        
        self.documents = [doc["text"] for doc in mock_documents]
        self.metadata = [
            {
                "source": doc["source"],
                "type": doc["type"],
                "citation": doc["citation"],
                "relevance_score": 0.0  # Will be calculated during search
            }
            for doc in mock_documents
        ]
        
        logger.info(f"Created mock legal database with {len(self.documents)} documents")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant legal documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of relevant documents with metadata
        """
        try:
            if not self.documents:
                logger.warning("No documents available for search")
                return []
            
            # Simple text matching for mock implementation
            results = []
            query_lower = query.lower()
            
            for i, doc in enumerate(self.documents):
                # Calculate simple relevance score based on keyword matching
                doc_lower = doc.lower()
                score = 0.0
                
                # Check for keyword matches
                query_words = query_lower.split()
                for word in query_words:
                    if word in doc_lower:
                        score += 1.0 / len(query_words)
                
                # Boost score for exact phrase matches
                if query_lower in doc_lower:
                    score += 0.5
                
                if score > 0:
                    metadata = self.metadata[i].copy()
                    metadata["relevance_score"] = score
                    
                    results.append({
                        "text": doc,
                        "metadata": metadata,
                        "score": score
                    })
            
            # Sort by relevance score and return top_k
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []
    
    def get_context_for_query(self, query: str, max_context_length: int = 2000) -> str:
        """
        Get contextual information for a query
        
        Args:
            query: User query
            max_context_length: Maximum length of context to return
            
        Returns:
            Formatted context string
        """
        try:
            results = self.search(query, top_k=3)
            
            if not results:
                return "No relevant legal context found for this query."
            
            context_parts = []
            current_length = 0
            
            for i, result in enumerate(results, 1):
                text = result["text"]
                metadata = result["metadata"]
                
                formatted_section = f"""
Document {i}: {metadata.get('source', 'Unknown Source')}
Citation: {metadata.get('citation', 'No citation')}
Relevance: {result['score']:.2f}

Content: {text}

---
"""
                
                if current_length + len(formatted_section) > max_context_length:
                    break
                
                context_parts.append(formatted_section)
                current_length += len(formatted_section)
            
            return "\n".join(context_parts)
            
        except Exception as e:
            logger.error(f"Error getting context: {e}")
            return "Error retrieving legal context."
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database"""
        return {
            "total_documents": len(self.documents),
            "is_loaded": self.is_loaded,
            "embedding_model_available": self.embedding_model is not None,
            "faiss_available": FAISS_AVAILABLE,
            "document_types": list(set(meta.get("type", "unknown") for meta in self.metadata))
        }


# Convenience function
def create_vector_db(db_path: Optional[str] = None) -> LegalVectorDB:
    """Create a vector database instance"""
    return LegalVectorDB(db_path)
