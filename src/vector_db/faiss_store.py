"""
FAISS Vector Store Implementation for Legal Document Retrieval

This module provides optimized FAISS indexing with metadata filtering,
tiered indexing for different document types, and legal query optimization.
"""

import os
import json
import pickle
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from pathlib import Path
import time

import faiss
from faiss import Index

from .embeddings import BGEEmbeddings, EmbeddingConfig, EmbeddingPipeline

logger = logging.getLogger(__name__)


@dataclass
class IndexConfig:
    """Configuration for FAISS index"""
    
    # Index type and parameters
    index_type: str = "IVF"  # IVF, HNSW, Flat
    nlist: int = 1000  # Number of clusters for IVF
    nprobe: int = 10   # Number of clusters to search
    
    # HNSW parameters (if using HNSW)
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 100
    
    # Performance settings
    use_gpu: bool = False
    gpu_ids: Optional[List[int]] = None
    
    # Index optimization
    train_size: int = 10000  # Number of vectors to use for training
    
    # Persistence
    save_path: Optional[str] = None
    
    def __post_init__(self):
        """Post-initialization validation"""
        if self.gpu_ids is None:
            self.gpu_ids = [0]  # Default to GPU 0


@dataclass 
class MetadataFilter:
    """Metadata-based filtering for vector search"""
    
    # Document type filters
    document_types: Optional[List[str]] = None  # e.g., ['opinion', 'brief']
    jurisdictions: Optional[List[str]] = None   # e.g., ['federal', 'california']
    courts: Optional[List[str]] = None          # e.g., ['supreme_court', 'circuit_court']
    
    # Date range filters
    date_after: Optional[str] = None   # ISO format: "2020-01-01"
    date_before: Optional[str] = None  # ISO format: "2024-01-01"
    
    # Content filters
    min_text_length: Optional[int] = None
    max_text_length: Optional[int] = None
    
    # Legal-specific filters
    case_types: Optional[List[str]] = None      # e.g., ['civil', 'criminal']
    practice_areas: Optional[List[str]] = None  # e.g., ['contract', 'tort']
    
    def matches(self, metadata: Dict[str, Any]) -> bool:
        """Check if metadata matches the filter criteria"""
        
        # Document type filter
        if self.document_types and metadata.get("document_type") not in self.document_types:
            return False
        
        # Jurisdiction filter
        if self.jurisdictions and metadata.get("jurisdiction") not in self.jurisdictions:
            return False
        
        # Court filter
        if self.courts and metadata.get("court") not in self.courts:
            return False
        
        # Date range filters
        doc_date = metadata.get("date_filed")
        if doc_date:
            if self.date_after and doc_date < self.date_after:
                return False
            if self.date_before and doc_date > self.date_before:
                return False
        
        # Text length filters
        text_length = metadata.get("text_length", 0)
        if self.min_text_length and text_length < self.min_text_length:
            return False
        if self.max_text_length and text_length > self.max_text_length:
            return False
        
        # Case type filter
        if self.case_types and metadata.get("case_type") not in self.case_types:
            return False
        
        # Practice area filter
        if self.practice_areas:
            doc_areas = metadata.get("practice_areas", [])
            if not any(area in self.practice_areas for area in doc_areas):
                return False
        
        return True


class FAISSVectorStore:
    """
    FAISS-based vector store optimized for legal document retrieval
    
    Features:
    - Multiple index types (IVF, HNSW, Flat)
    - GPU acceleration support
    - Metadata filtering
    - Batch operations
    - Index persistence and loading
    """
    
    def __init__(
        self, 
        embedding_dim: int,
        index_config: IndexConfig,
        embedding_pipeline: Optional[EmbeddingPipeline] = None
    ):
        self.embedding_dim = embedding_dim
        self.config = index_config
        self.embedding_pipeline = embedding_pipeline
        
        # FAISS index and metadata storage
        self.index = None
        self.metadata_store = {}  # Maps vector ID to metadata
        self.id_counter = 0
        
        # Performance tracking
        self.search_stats = {
            "total_searches": 0,
            "total_search_time": 0.0,
            "avg_search_time": 0.0
        }
        
        logger.info(f"Initializing FAISS vector store with {index_config.index_type} index")
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index based on configuration"""
        
        if self.config.index_type == "Flat":
            # Exact search index
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
            
        elif self.config.index_type == "IVF":
            # IVF index for large-scale approximate search
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            self.index = faiss.IndexIVFFlat(
                quantizer, 
                self.embedding_dim, 
                self.config.nlist,
                faiss.METRIC_INNER_PRODUCT
            )
            
        elif self.config.index_type == "HNSW":
            # HNSW index for fast approximate search
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, self.config.hnsw_m)
            self.index.hnsw.efConstruction = self.config.hnsw_ef_construction
            self.index.hnsw.efSearch = self.config.hnsw_ef_search
            
        else:
            raise ValueError(f"Unsupported index type: {self.config.index_type}")
        
        # GPU setup if requested
        if self.config.use_gpu and faiss.get_num_gpus() > 0:
            logger.info(f"Setting up GPU acceleration with GPUs: {self.config.gpu_ids}")
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, self.config.gpu_ids[0], self.index)
        
        logger.info(f"✅ Created {self.config.index_type} index with dimension {self.embedding_dim}")
    
    def _train_index_if_needed(self, embeddings: np.ndarray):
        """Train index if it requires training (e.g., IVF)"""
        if hasattr(self.index, 'is_trained') and not self.index.is_trained:
            logger.info("Training FAISS index...")
            
            # Use subset for training if dataset is large
            train_embeddings = embeddings
            if len(embeddings) > self.config.train_size:
                indices = np.random.choice(
                    len(embeddings), 
                    self.config.train_size, 
                    replace=False
                )
                train_embeddings = embeddings[indices]
            
            self.index.train(train_embeddings.astype(np.float32))
            logger.info(f"✅ Index trained with {len(train_embeddings)} vectors")
    
    def add_documents(
        self, 
        embeddings: np.ndarray, 
        metadata_list: List[Dict[str, Any]]
    ) -> List[int]:
        """
        Add documents to the vector store
        
        Args:
            embeddings: Document embeddings array
            metadata_list: List of metadata dictionaries
            
        Returns:
            List of assigned document IDs
        """
        if len(embeddings) != len(metadata_list):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        if embeddings.size == 0:
            return []
        
        logger.info(f"Adding {len(embeddings)} documents to vector store")
        start_time = time.time()
        
        # Ensure embeddings are normalized and correct dtype
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # Train index if needed
        self._train_index_if_needed(embeddings)
        
        # Generate document IDs
        doc_ids = list(range(self.id_counter, self.id_counter + len(embeddings)))
        self.id_counter += len(embeddings)
        
        # Store metadata
        for doc_id, metadata in zip(doc_ids, metadata_list):
            self.metadata_store[doc_id] = metadata
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        add_time = time.time() - start_time
        logger.info(f"✅ Added {len(embeddings)} documents in {add_time:.2f}s")
        logger.info(f"📊 Total vectors in index: {self.index.ntotal}")
        
        return doc_ids
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None,
        return_scores: bool = True
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], np.ndarray]]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            metadata_filter: Optional metadata filter
            return_scores: Whether to return similarity scores
            
        Returns:
            List of matching documents with metadata, optionally with scores
        """
        start_time = time.time()
        
        # Ensure query is correct shape and dtype
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        
        # Set search parameters for IVF index
        if self.config.index_type == "IVF":
            self.index.nprobe = self.config.nprobe
        
        # Search with larger k if we need to apply metadata filtering
        search_k = k * 5 if metadata_filter else k  # Get more candidates for filtering
        search_k = min(search_k, self.index.ntotal)  # Don't exceed available vectors
        
        if search_k == 0:
            return ([], np.array([])) if return_scores else []
        
        # Perform FAISS search
        scores, indices = self.index.search(query_embedding, search_k)
        scores = scores[0]  # Remove batch dimension
        indices = indices[0]  # Remove batch dimension
        
        # Filter by metadata and collect results
        results = []
        result_scores = []
        
        for score, idx in zip(scores, indices):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
                
            metadata = self.metadata_store.get(idx, {})
            
            # Apply metadata filter
            if metadata_filter and not metadata_filter.matches(metadata):
                continue
            
            # Add document with metadata
            result_doc = {
                "id": int(idx),
                "score": float(score),
                **metadata
            }
            results.append(result_doc)
            result_scores.append(score)
            
            # Stop when we have enough results
            if len(results) >= k:
                break
        
        search_time = time.time() - start_time
        
        # Update search statistics
        self.search_stats["total_searches"] += 1
        self.search_stats["total_search_time"] += search_time
        self.search_stats["avg_search_time"] = (
            self.search_stats["total_search_time"] / self.search_stats["total_searches"]
        )
        
        logger.debug(f"Search completed in {search_time:.3f}s, found {len(results)} results")
        
        if return_scores:
            return results, np.array(result_scores)
        else:
            return results
    
    def batch_search(
        self,
        query_embeddings: np.ndarray,
        k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None
    ) -> List[List[Dict[str, Any]]]:
        """
        Perform batch search for multiple queries
        
        Args:
            query_embeddings: Array of query embeddings
            k: Number of results per query
            metadata_filter: Optional metadata filter
            
        Returns:
            List of result lists, one per query
        """
        logger.info(f"Performing batch search for {len(query_embeddings)} queries")
        
        all_results = []
        for i, query_embedding in enumerate(query_embeddings):
            results = self.search(
                query_embedding, 
                k=k, 
                metadata_filter=metadata_filter,
                return_scores=False
            )
            all_results.append(results)
        
        return all_results
    
    def get_document_by_id(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Get document metadata by ID"""
        return self.metadata_store.get(doc_id)
    
    def remove_documents(self, doc_ids: List[int]):
        """Remove documents from metadata store (FAISS doesn't support removal)"""
        for doc_id in doc_ids:
            if doc_id in self.metadata_store:
                del self.metadata_store[doc_id]
        
        logger.info(f"Removed {len(doc_ids)} documents from metadata store")
        logger.warning("Note: Vectors remain in FAISS index (rebuild required for full removal)")
    
    def save(self, save_path: Optional[str] = None):
        """Save index and metadata to disk"""
        save_path = save_path or self.config.save_path
        if not save_path:
            raise ValueError("No save path specified")
        
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving vector store to {save_path}")
        
        # Save FAISS index
        index_path = save_path / "faiss_index.bin"
        if self.config.use_gpu:
            # Move to CPU before saving
            cpu_index = faiss.index_gpu_to_cpu(self.index)
            faiss.write_index(cpu_index, str(index_path))
        else:
            faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata_path = save_path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata_store, f)
        
        # Save configuration
        config_path = save_path / "config.json"
        config_dict = {
            "embedding_dim": self.embedding_dim,
            "index_type": self.config.index_type,
            "nlist": self.config.nlist,
            "nprobe": self.config.nprobe,
            "id_counter": self.id_counter,
            "total_vectors": self.index.ntotal
        }
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"✅ Saved vector store with {self.index.ntotal} vectors")
    
    @classmethod
    def load(
        cls, 
        load_path: str, 
        embedding_pipeline: Optional[EmbeddingPipeline] = None
    ) -> 'FAISSVectorStore':
        """Load vector store from disk"""
        load_path = Path(load_path)
        logger.info(f"Loading vector store from {load_path}")
        
        # Load configuration
        config_path = load_path / "config.json"
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Create index config
        index_config = IndexConfig(
            index_type=config_dict["index_type"],
            nlist=config_dict["nlist"],
            nprobe=config_dict["nprobe"]
        )
        
        # Create vector store instance
        vector_store = cls(
            embedding_dim=config_dict["embedding_dim"],
            index_config=index_config,
            embedding_pipeline=embedding_pipeline
        )
        
        # Load FAISS index
        index_path = load_path / "faiss_index.bin"
        vector_store.index = faiss.read_index(str(index_path))
        
        # Setup GPU if configured
        if index_config.use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            vector_store.index = faiss.index_cpu_to_gpu(res, 0, vector_store.index)
        
        # Load metadata
        metadata_path = load_path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            vector_store.metadata_store = pickle.load(f)
        
        # Restore ID counter
        vector_store.id_counter = config_dict["id_counter"]
        
        logger.info(f"✅ Loaded vector store with {vector_store.index.ntotal} vectors")
        return vector_store
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "index_type": self.config.index_type,
            "metadata_entries": len(self.metadata_store),
            "search_stats": self.search_stats.copy(),
            "is_trained": getattr(self.index, 'is_trained', True),
            "config": {
                "nlist": self.config.nlist,
                "nprobe": self.config.nprobe,
                "use_gpu": self.config.use_gpu
            }
        }


def create_legal_index_config(
    index_type: str = "IVF",
    use_gpu: bool = None,
    nlist: int = 1000,
    nprobe: int = 10
) -> IndexConfig:
    """
    Create optimized index configuration for legal documents
    
    Args:
        index_type: Type of FAISS index (IVF, HNSW, Flat)
        use_gpu: Whether to use GPU acceleration
        nlist: Number of clusters for IVF index
        nprobe: Number of clusters to search in IVF index
        
    Returns:
        Configured IndexConfig instance
    """
    if use_gpu is None:
        use_gpu = faiss.get_num_gpus() > 0
    
    return IndexConfig(
        index_type=index_type,
        nlist=nlist,
        nprobe=nprobe,
        use_gpu=use_gpu,
        train_size=min(10000, nlist * 10)  # Ensure sufficient training data
    )
