"""
Vector Database Module for Legal Document Retrieval

This module provides FAISS-based vector storage with BGE embeddings,
optimized for legal document search and retrieval with tiered indexing.
"""

# Core vector store components
from .faiss_store import (
    FAISSVectorStore, 
    IndexConfig, 
    MetadataFilter,
    create_legal_index_config
)

# BGE embedding components
from .embeddings import (
    BGEEmbeddings,
    EmbeddingConfig,
    EmbeddingPipeline,
    create_legal_embedding_config
)

# Tiered indexing components
from .index_manager import (
    TieredIndexManager,
    TieredIndexConfig,
    DocumentTier,
    create_tiered_index_config
)

__all__ = [
    # Vector store
    'FAISSVectorStore',
    'IndexConfig', 
    'MetadataFilter',
    'create_legal_index_config',
    
    # Embeddings
    'BGEEmbeddings',
    'EmbeddingConfig',
    'EmbeddingPipeline',
    'create_legal_embedding_config',
    
    # Tiered indexing
    'TieredIndexManager',
    'TieredIndexConfig', 
    'DocumentTier',
    'create_tiered_index_config'
]
