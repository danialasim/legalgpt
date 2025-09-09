"""
BGE (BAAI General Embedding) Implementation for Legal Document Embeddings

This module provides optimized BGE embedding generation specifically tuned
for legal document retrieval and semantic search.
"""

import os
import time
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuration for BGE embeddings"""
    
    # Model configuration
    model_name: str = "BAAI/bge-small-en-v1.5"
    model_cache_dir: Optional[str] = None
    device: str = "auto"  # auto, cuda, cpu
    
    # Embedding parameters
    max_length: int = 512
    normalize_embeddings: bool = True
    batch_size: int = 32
    
    # Performance optimization
    use_fp16: bool = False  # Disable for stability
    compile_model: bool = False  # PyTorch 2.0 compilation
    
    # Legal-specific settings
    add_instruction: bool = True
    instruction_template: str = "Represent this legal document for retrieval: "
    
    # Caching
    enable_cache: bool = True
    cache_dir: Optional[str] = None
    
    def __post_init__(self):
        """Post-initialization validation and setup"""
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if self.cache_dir is None:
            self.cache_dir = os.path.expanduser("~/.cache/legalgpt/embeddings")
        
        # Ensure cache directory exists
        if self.enable_cache:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)


class BGEEmbeddings:
    """
    BGE Embedding Generator optimized for legal documents
    
    Features:
    - Optimized BGE model loading and inference
    - Legal document instruction prompting
    - Batch processing with memory management
    - GPU acceleration with FP16 support
    - Embedding caching for repeated texts
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self._embedding_cache = {}
        
        logger.info(f"Initializing BGE embeddings with {config.model_name}")
        self._load_model()
    
    def _load_model(self):
        """Load BGE model and tokenizer"""
        try:
            logger.info(f"Loading BGE model: {self.config.model_name}")
            
            # Load with SentenceTransformers for optimized inference
            self.model = SentenceTransformer(
                self.config.model_name,
                cache_folder=self.config.model_cache_dir,
                device=self.config.device
            )
            
            # Configure model for optimal performance
            if self.config.use_fp16 and self.config.device == "cuda":
                self.model = self.model.half()
            
            # Set max sequence length
            self.model.max_seq_length = self.config.max_length
            
            logger.info(f"✅ BGE model loaded successfully on {self.config.device}")
            
        except Exception as e:
            logger.error(f"Failed to load BGE model: {e}")
            raise
    
    def _prepare_texts(self, texts: List[str]) -> List[str]:
        """Prepare texts with legal instruction prompting"""
        if not self.config.add_instruction:
            return texts
        
        prepared = []
        for text in texts:
            # Add instruction for legal document retrieval
            if self.config.instruction_template:
                text = self.config.instruction_template + text
            prepared.append(text)
        
        return prepared
    
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of documents
        
        Args:
            texts: List of document texts to embed
            
        Returns:
            numpy array of embeddings with shape (n_docs, embedding_dim)
        """
        if not texts:
            return np.array([])
        
        logger.debug(f"Embedding {len(texts)} documents")
        
        # Check cache for repeated texts
        cached_embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        if self.config.enable_cache:
            for i, text in enumerate(texts):
                text_hash = hash(text)
                if text_hash in self._embedding_cache:
                    cached_embeddings.append((i, self._embedding_cache[text_hash]))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
        else:
            uncached_texts = texts
            uncached_indices = list(range(len(texts)))
        
        # Generate embeddings for uncached texts
        if uncached_texts:
            prepared_texts = self._prepare_texts(uncached_texts)
            
            # Generate embeddings with batching
            embeddings = self.model.encode(
                prepared_texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=len(prepared_texts) > 100
            )
            
            # Cache new embeddings
            if self.config.enable_cache:
                for i, text in enumerate(uncached_texts):
                    text_hash = hash(text)
                    self._embedding_cache[text_hash] = embeddings[i]
        else:
            embeddings = np.array([])
        
        # Combine cached and new embeddings in original order
        if cached_embeddings:
            all_embeddings = np.zeros((len(texts), self.model.get_sentence_embedding_dimension()))
            
            # Place cached embeddings
            for orig_idx, embedding in cached_embeddings:
                all_embeddings[orig_idx] = embedding
            
            # Place new embeddings
            for i, orig_idx in enumerate(uncached_indices):
                all_embeddings[orig_idx] = embeddings[i]
            
            return all_embeddings
        else:
            return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query
        
        Args:
            query: Query text to embed
            
        Returns:
            numpy array embedding vector
        """
        # For queries, we typically don't add the instruction prefix
        query_embedding = self.model.encode(
            [query],
            batch_size=1,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True
        )
        
        return query_embedding[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors"""
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(self, embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between embeddings
        
        Args:
            embeddings1: First set of embeddings
            embeddings2: Second set of embeddings
            
        Returns:
            Similarity scores
        """
        # Ensure embeddings are normalized
        if not self.config.normalize_embeddings:
            embeddings1 = F.normalize(torch.from_numpy(embeddings1), p=2, dim=-1).numpy()
            embeddings2 = F.normalize(torch.from_numpy(embeddings2), p=2, dim=-1).numpy()
        
        # Compute cosine similarity
        if embeddings1.ndim == 1:
            embeddings1 = embeddings1.reshape(1, -1)
        if embeddings2.ndim == 1:
            embeddings2 = embeddings2.reshape(1, -1)
            
        return np.dot(embeddings1, embeddings2.T)
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get embedding cache statistics"""
        return {
            "cache_size": len(self._embedding_cache),
            "cache_enabled": self.config.enable_cache,
            "embedding_dimension": self.get_embedding_dimension(),
            "device": self.config.device,
            "model_name": self.config.model_name
        }


class EmbeddingPipeline:
    """
    High-level embedding pipeline for legal document processing
    
    Provides optimized embedding generation for different types of legal content
    with automatic batching and progress tracking.
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.embedder = BGEEmbeddings(config)
        
    def embed_legal_chunks(
        self, 
        chunks: List[Dict[str, Any]], 
        text_field: str = "text",
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Embed legal document chunks with metadata preservation
        
        Args:
            chunks: List of chunk dictionaries with text and metadata
            text_field: Field name containing the text to embed
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary with embeddings and preserved metadata
        """
        if not chunks:
            return {"embeddings": np.array([]), "metadata": []}
        
        logger.info(f"Embedding {len(chunks)} legal chunks")
        start_time = time.time()
        
        # Extract texts
        texts = [chunk.get(text_field, "") for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embedder.embed_documents(texts)
        
        # Preserve metadata
        metadata = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = chunk.copy()
            chunk_metadata["embedding_index"] = i
            chunk_metadata["embedding_timestamp"] = time.time()
            metadata.append(chunk_metadata)
        
        processing_time = time.time() - start_time
        
        logger.info(f"✅ Embedded {len(chunks)} chunks in {processing_time:.2f}s")
        logger.info(f"📊 Embedding rate: {len(chunks)/processing_time:.1f} chunks/second")
        
        return {
            "embeddings": embeddings,
            "metadata": metadata,
            "processing_stats": {
                "num_chunks": len(chunks),
                "processing_time": processing_time,
                "embedding_dimension": embeddings.shape[1] if embeddings.size > 0 else 0,
                "chunks_per_second": len(chunks) / processing_time if processing_time > 0 else 0
            }
        }
    
    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """
        Embed multiple queries for batch search
        
        Args:
            queries: List of query strings
            
        Returns:
            Query embeddings array
        """
        if not queries:
            return np.array([])
        
        logger.debug(f"Embedding {len(queries)} queries")
        
        # For queries, we process without instruction prefix
        embeddings = []
        for query in queries:
            embedding = self.embedder.embed_query(query)
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get embedding pipeline statistics"""
        return {
            **self.embedder.get_cache_stats(),
            "config": {
                "model_name": self.config.model_name,
                "max_length": self.config.max_length,
                "batch_size": self.config.batch_size,
                "device": self.config.device,
                "normalize_embeddings": self.config.normalize_embeddings
            }
        }


def create_legal_embedding_config(
    device: str = "auto",
    batch_size: int = 32,
    enable_cache: bool = True
) -> EmbeddingConfig:
    """
    Create optimized embedding configuration for legal documents
    
    Args:
        device: Device to use (auto, cuda, cpu)
        batch_size: Batch size for embedding generation
        enable_cache: Whether to enable embedding caching
        
    Returns:
        Configured EmbeddingConfig instance
    """
    return EmbeddingConfig(
        model_name="BAAI/bge-small-en-v1.5",  # Use small model for compatibility
        device=device,
        max_length=512,  # Optimal for legal chunks
        normalize_embeddings=True,
        batch_size=batch_size,
        use_fp16=False,  # Disable FP16 for stability
        add_instruction=True,
        instruction_template="Represent this legal document for retrieval: ",
        enable_cache=enable_cache
    )
