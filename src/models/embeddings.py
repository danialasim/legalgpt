"""
BGE Embeddings Integration for Legal RAG
Handles embedding generation and vector operations for legal documents
"""

import numpy as np
from typing import List, Optional, Dict, Any, Union
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
import torch
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class LegalBGEEmbeddings(Embeddings):
    """
    Custom LangChain Embeddings wrapper for BGE model optimized for legal text
    Uses BAAI/bge-large-en-v1.5 or bge-m3 for high-quality legal document embeddings
    """
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        encode_kwargs: Optional[Dict[str, Any]] = None,
        cache_folder: Optional[str] = None,
        show_progress: bool = False
    ):
        """
        Initialize BGE embeddings model
        
        Args:
            model_name: Name of the BGE model to use
            device: Device to run model on ('cuda', 'cpu', or None for auto)
            normalize_embeddings: Whether to normalize embeddings
            encode_kwargs: Additional arguments for encoding
            cache_folder: Directory to cache model files
            show_progress: Whether to show download progress
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.normalize_embeddings = normalize_embeddings
        self.encode_kwargs = encode_kwargs or {}
        self.cache_folder = cache_folder
        self.show_progress = show_progress
        
        # Legal-specific encoding parameters
        self.legal_encode_kwargs = {
            'batch_size': 32,
            'show_progress_bar': self.show_progress,
            'normalize_embeddings': self.normalize_embeddings,
            'convert_to_tensor': True,
            **self.encode_kwargs
        }
        
        # Load the model
        self.model = self._load_model()
        
        logger.info(f"BGE embeddings model loaded: {model_name} on {self.device}")
    
    def _load_model(self) -> SentenceTransformer:
        """Load the BGE sentence transformer model"""
        try:
            model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=self.cache_folder
            )
            
            # Set model to evaluation mode
            model.eval()
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading BGE model {self.model_name}: {e}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents
        
        Args:
            texts: List of documents to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            # Preprocess legal texts
            processed_texts = [self._preprocess_legal_text(text) for text in texts]
            
            # Generate embeddings
            embeddings = self.model.encode(
                processed_texts,
                **self.legal_encode_kwargs
            )
            
            # Convert to list format
            if torch.is_tensor(embeddings):
                embeddings = embeddings.cpu().numpy()
            
            return embeddings.tolist()
            
        except Exception as e:
            logger.error(f"Error embedding documents: {e}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding vector
        """
        try:
            # Add query prefix for BGE models (improves retrieval performance)
            query_text = f"Represent this sentence for searching relevant passages: {text}"
            
            # Preprocess query
            processed_query = self._preprocess_legal_text(query_text)
            
            # Generate embedding
            embedding = self.model.encode(
                [processed_query],
                **self.legal_encode_kwargs
            )
            
            # Convert to list format
            if torch.is_tensor(embedding):
                embedding = embedding.cpu().numpy()
            
            return embedding[0].tolist()
            
        except Exception as e:
            logger.error(f"Error embedding query: {e}")
            raise
    
    def _preprocess_legal_text(self, text: str) -> str:
        """
        Preprocess legal text for better embedding quality
        
        Args:
            text: Raw legal text
            
        Returns:
            Processed text
        """
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Truncate if too long (BGE models have token limits)
        max_length = 512  # tokens (roughly 2048 characters)
        if len(text) > max_length * 4:  # rough character estimate
            text = text[:max_length * 4]
            # Try to end at sentence boundary
            last_period = text.rfind('.')
            if last_period > max_length * 3:  # Keep reasonable minimum
                text = text[:last_period + 1]
        
        return text
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        # Convert to numpy arrays
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Calculate cosine similarity
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        return float(similarity)
    
    def batch_similarity(
        self, 
        query_embedding: List[float], 
        doc_embeddings: List[List[float]]
    ) -> List[float]:
        """
        Calculate similarities between query and multiple documents
        
        Args:
            query_embedding: Query embedding vector
            doc_embeddings: List of document embedding vectors
            
        Returns:
            List of similarity scores
        """
        query_vec = np.array(query_embedding)
        doc_vecs = np.array(doc_embeddings)
        
        # Batch cosine similarity calculation
        similarities = np.dot(doc_vecs, query_vec) / (
            np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(query_vec)
        )
        
        return similarities.tolist()


class LegalEmbeddingConfig:
    """Configuration helper for legal embeddings"""
    
    # Recommended models for legal text
    LEGAL_MODELS = {
        "bge-large": "BAAI/bge-large-en-v1.5",  # Best overall performance
        "bge-base": "BAAI/bge-base-en-v1.5",    # Good balance of speed/quality
        "bge-small": "BAAI/bge-small-en-v1.5",  # Fastest, lower quality
        "bge-m3": "BAAI/bge-m3",                # Multilingual support
        "e5-large": "intfloat/e5-large-v2",     # Alternative high-quality model
        "e5-base": "intfloat/e5-base-v2"        # Alternative balanced model
    }
    
    @staticmethod
    def get_recommended_model(use_case: str = "legal_rag") -> str:
        """
        Get recommended model for specific use case
        
        Args:
            use_case: Use case type ('legal_rag', 'fast', 'multilingual')
            
        Returns:
            Model name
        """
        recommendations = {
            "legal_rag": LegalEmbeddingConfig.LEGAL_MODELS["bge-large"],
            "fast": LegalEmbeddingConfig.LEGAL_MODELS["bge-base"],
            "multilingual": LegalEmbeddingConfig.LEGAL_MODELS["bge-m3"],
            "quality": LegalEmbeddingConfig.LEGAL_MODELS["bge-large"],
            "speed": LegalEmbeddingConfig.LEGAL_MODELS["bge-small"]
        }
        
        return recommendations.get(use_case, LegalEmbeddingConfig.LEGAL_MODELS["bge-large"])
    
    @staticmethod
    def create_legal_embeddings(
        model_type: str = "legal_rag",
        device: Optional[str] = None,
        **kwargs
    ) -> LegalBGEEmbeddings:
        """
        Create configured legal embeddings instance
        
        Args:
            model_type: Type of model to use
            device: Device to run on
            **kwargs: Additional configuration
            
        Returns:
            Configured LegalBGEEmbeddings instance
        """
        model_name = LegalEmbeddingConfig.get_recommended_model(model_type)
        
        return LegalBGEEmbeddings(
            model_name=model_name,
            device=device,
            **kwargs
        )


# Convenience function for quick embeddings creation
def create_legal_embeddings(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    normalize: bool = True,
    **kwargs
) -> LegalBGEEmbeddings:
    """
    Convenience function to create legal embeddings
    
    Args:
        model_name: BGE model name (uses default if None)
        device: Device to run on
        normalize: Whether to normalize embeddings
        **kwargs: Additional configuration
        
    Returns:
        Configured LegalBGEEmbeddings instance
    """
    if model_name is None:
        model_name = LegalEmbeddingConfig.get_recommended_model("legal_rag")
    
    return LegalBGEEmbeddings(
        model_name=model_name,
        device=device,
        normalize_embeddings=normalize,
        **kwargs
    )


# Test function to validate embeddings
def test_legal_embeddings(
    texts: List[str] = None,
    model_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Test legal embeddings functionality
    
    Args:
        texts: Test texts (uses default legal texts if None)
        model_name: Model to test
        
    Returns:
        Test results
    """
    if texts is None:
        texts = [
            "The plaintiff filed a motion for summary judgment in federal court.",
            "The contract contains a force majeure clause that excuses performance.",
            "The court held that the defendant's conduct constituted negligence per se."
        ]
    
    try:
        # Create embeddings instance
        embeddings = create_legal_embeddings(model_name=model_name)
        
        # Test document embeddings
        doc_embeddings = embeddings.embed_documents(texts)
        
        # Test query embedding
        query = "contract law force majeure"
        query_embedding = embeddings.embed_query(query)
        
        # Test similarity
        similarities = embeddings.batch_similarity(query_embedding, doc_embeddings)
        
        return {
            "success": True,
            "model_name": embeddings.model_name,
            "embedding_dimension": embeddings.get_embedding_dimension(),
            "num_documents": len(doc_embeddings),
            "similarities": similarities,
            "device": embeddings.device
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
