"""
Index Manager for Tiered Legal Document Indexing

This module manages separate FAISS indices for different tiers of legal documents
with optimized configurations and unified search capabilities.
"""

import os
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
from enum import Enum
import time

from .faiss_store import FAISSVectorStore, IndexConfig, MetadataFilter, create_legal_index_config
from .embeddings import EmbeddingPipeline, EmbeddingConfig, create_legal_embedding_config

logger = logging.getLogger(__name__)


class DocumentTier(Enum):
    """Document tier classification"""
    TIER_1 = "tier_1"  # High-value: Supreme Court, Circuit Court opinions
    TIER_2 = "tier_2"  # Standard: District Court, State Court opinions
    TIER_3 = "tier_3"  # Supplementary: Briefs, filings, other documents


@dataclass
class TieredIndexConfig:
    """Configuration for tiered indexing system"""
    
    # Base paths
    base_index_path: str
    embedding_config: EmbeddingConfig
    
    # Tier-specific configurations
    tier_1_config: IndexConfig
    tier_2_config: IndexConfig
    tier_3_config: Optional[IndexConfig] = None
    
    # Search behavior
    default_search_tiers: List[DocumentTier] = None
    tier_1_weight: float = 1.0    # Weight for Tier 1 results
    tier_2_weight: float = 0.8    # Weight for Tier 2 results
    tier_3_weight: float = 0.6    # Weight for Tier 3 results
    
    # Performance settings
    enable_parallel_search: bool = True
    cache_embeddings: bool = True
    
    def __post_init__(self):
        """Post-initialization setup"""
        if self.default_search_tiers is None:
            self.default_search_tiers = [DocumentTier.TIER_1, DocumentTier.TIER_2]
        
        # Ensure base path exists
        Path(self.base_index_path).mkdir(parents=True, exist_ok=True)


class TieredIndexManager:
    """
    Manager for tiered legal document indexing system
    
    Features:
    - Separate optimized indices for different document tiers
    - Unified search across multiple tiers with weighting
    - Automatic tier classification based on metadata
    - Performance optimization per tier
    """
    
    def __init__(self, config: TieredIndexConfig):
        self.config = config
        self.embedding_pipeline = EmbeddingPipeline(config.embedding_config)
        
        # Initialize tier-specific vector stores
        self.tier_stores: Dict[DocumentTier, FAISSVectorStore] = {}
        self.tier_paths: Dict[DocumentTier, str] = {}
        
        # Performance tracking
        self.indexing_stats = {
            "total_documents": 0,
            "documents_by_tier": {tier.value: 0 for tier in DocumentTier},
            "indexing_time": 0.0
        }
        
        logger.info("Initializing tiered index manager")
        self._initialize_tier_stores()
    
    def _initialize_tier_stores(self):
        """Initialize vector stores for each tier"""
        embedding_dim = self.embedding_pipeline.embedder.get_embedding_dimension()
        
        # Tier 1: High-performance index for premium documents
        self.tier_paths[DocumentTier.TIER_1] = os.path.join(
            self.config.base_index_path, "tier_1"
        )
        self.tier_stores[DocumentTier.TIER_1] = FAISSVectorStore(
            embedding_dim=embedding_dim,
            index_config=self.config.tier_1_config,
            embedding_pipeline=self.embedding_pipeline
        )
        
        # Tier 2: Balanced index for standard documents
        self.tier_paths[DocumentTier.TIER_2] = os.path.join(
            self.config.base_index_path, "tier_2"
        )
        self.tier_stores[DocumentTier.TIER_2] = FAISSVectorStore(
            embedding_dim=embedding_dim,
            index_config=self.config.tier_2_config,
            embedding_pipeline=self.embedding_pipeline
        )
        
        # Tier 3: Optional efficiency-focused index
        if self.config.tier_3_config:
            self.tier_paths[DocumentTier.TIER_3] = os.path.join(
                self.config.base_index_path, "tier_3"
            )
            self.tier_stores[DocumentTier.TIER_3] = FAISSVectorStore(
                embedding_dim=embedding_dim,
                index_config=self.config.tier_3_config,
                embedding_pipeline=self.embedding_pipeline
            )
        
        logger.info(f"✅ Initialized {len(self.tier_stores)} tier stores")
    
    def _classify_document_tier(self, metadata: Dict[str, Any]) -> DocumentTier:
        """
        Classify document into appropriate tier based on metadata
        
        Args:
            metadata: Document metadata
            
        Returns:
            Appropriate DocumentTier
        """
        court = metadata.get("court", "").lower()
        jurisdiction = metadata.get("jurisdiction", "").lower()
        document_type = metadata.get("document_type", "").lower()
        
        # Tier 1: Supreme Court and Circuit Court opinions
        if ("supreme" in court or 
            "circuit" in court or 
            "appellate" in court or
            jurisdiction == "federal" and "opinion" in document_type):
            return DocumentTier.TIER_1
        
        # Tier 3: Briefs and other non-opinion documents
        if (document_type in ["brief", "filing", "motion", "pleading"] or
            "brief" in document_type):
            return DocumentTier.TIER_3 if DocumentTier.TIER_3 in self.tier_stores else DocumentTier.TIER_2
        
        # Tier 2: Everything else (District Court, State Court opinions, etc.)
        return DocumentTier.TIER_2
    
    def add_documents(
        self, 
        documents: List[Dict[str, Any]], 
        text_field: str = "text"
    ) -> Dict[DocumentTier, List[int]]:
        """
        Add documents to appropriate tier indices
        
        Args:
            documents: List of document dictionaries with text and metadata
            text_field: Field name containing the text content
            
        Returns:
            Dictionary mapping tiers to lists of assigned document IDs
        """
        if not documents:
            return {}
        
        logger.info(f"Adding {len(documents)} documents to tiered indices")
        start_time = time.time()
        
        # Group documents by tier
        tier_documents: Dict[DocumentTier, List[Dict[str, Any]]] = {
            tier: [] for tier in self.tier_stores.keys()
        }
        
        for doc in documents:
            tier = self._classify_document_tier(doc)
            if tier in tier_documents:
                tier_documents[tier].append(doc)
        
        # Log tier distribution
        for tier, docs in tier_documents.items():
            if docs:
                logger.info(f"📊 {tier.value}: {len(docs)} documents")
        
        # Process each tier
        tier_doc_ids: Dict[DocumentTier, List[int]] = {}
        
        for tier, docs in tier_documents.items():
            if not docs:
                tier_doc_ids[tier] = []
                continue
            
            logger.info(f"Processing {len(docs)} documents for {tier.value}")
            
            # Generate embeddings for this tier
            embedding_result = self.embedding_pipeline.embed_legal_chunks(
                docs, text_field=text_field, show_progress=True
            )
            
            if embedding_result["embeddings"].size == 0:
                tier_doc_ids[tier] = []
                continue
            
            # Add tier information to metadata
            enhanced_metadata = []
            for metadata in embedding_result["metadata"]:
                enhanced_metadata.append({
                    **metadata,
                    "tier": tier.value,
                    "tier_classification_timestamp": time.time()
                })
            
            # Add to tier-specific vector store
            doc_ids = self.tier_stores[tier].add_documents(
                embedding_result["embeddings"],
                enhanced_metadata
            )
            
            tier_doc_ids[tier] = doc_ids
            
            # Update statistics
            self.indexing_stats["documents_by_tier"][tier.value] += len(docs)
        
        # Update total statistics
        total_processed = sum(len(ids) for ids in tier_doc_ids.values())
        self.indexing_stats["total_documents"] += total_processed
        self.indexing_stats["indexing_time"] += time.time() - start_time
        
        logger.info(f"✅ Added {total_processed} documents across {len([t for t, docs in tier_doc_ids.items() if docs])} tiers")
        
        return tier_doc_ids
    
    def search(
        self,
        query: str,
        k: int = 10,
        tiers: Optional[List[DocumentTier]] = None,
        metadata_filter: Optional[MetadataFilter] = None,
        return_tier_info: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search across specified tiers with weighted results
        
        Args:
            query: Search query text
            k: Number of results to return
            tiers: List of tiers to search (default: tier 1 and 2)
            metadata_filter: Optional metadata filter
            return_tier_info: Whether to include tier information in results
            
        Returns:
            List of search results with metadata and scores
        """
        tiers = tiers or self.config.default_search_tiers
        
        # Generate query embedding
        query_embedding = self.embedding_pipeline.embedder.embed_query(query)
        
        logger.debug(f"Searching query across {len(tiers)} tiers: {[t.value for t in tiers]}")
        
        # Search each tier
        all_results = []
        tier_weights = {
            DocumentTier.TIER_1: self.config.tier_1_weight,
            DocumentTier.TIER_2: self.config.tier_2_weight,
            DocumentTier.TIER_3: self.config.tier_3_weight
        }
        
        for tier in tiers:
            if tier not in self.tier_stores:
                continue
            
            # Search this tier
            tier_results, scores = self.tier_stores[tier].search(
                query_embedding,
                k=k * 2,  # Get more results for better ranking
                metadata_filter=metadata_filter,
                return_scores=True
            )
            
            # Apply tier weighting to scores
            weight = tier_weights.get(tier, 1.0)
            
            for i, result in enumerate(tier_results):
                weighted_score = scores[i] * weight
                
                enhanced_result = {
                    **result,
                    "weighted_score": float(weighted_score),
                    "raw_score": float(scores[i]),
                    "tier_weight": weight
                }
                
                if return_tier_info:
                    enhanced_result["search_tier"] = tier.value
                
                all_results.append(enhanced_result)
        
        # Sort by weighted score and return top k
        all_results.sort(key=lambda x: x["weighted_score"], reverse=True)
        
        final_results = all_results[:k]
        
        logger.debug(f"Found {len(final_results)} results across tiers")
        
        return final_results
    
    def search_tier_specific(
        self,
        query: str,
        tier: DocumentTier,
        k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None
    ) -> List[Dict[str, Any]]:
        """
        Search within a specific tier only
        
        Args:
            query: Search query text
            tier: Specific tier to search
            k: Number of results to return
            metadata_filter: Optional metadata filter
            
        Returns:
            List of search results from the specified tier
        """
        if tier not in self.tier_stores:
            logger.warning(f"Tier {tier.value} not available")
            return []
        
        query_embedding = self.embedding_pipeline.embedder.embed_query(query)
        
        results = self.tier_stores[tier].search(
            query_embedding,
            k=k,
            metadata_filter=metadata_filter,
            return_scores=False
        )
        
        # Add tier information
        for result in results:
            result["search_tier"] = tier.value
        
        return results
    
    def get_tier_stats(self) -> Dict[str, Any]:
        """Get statistics for all tiers"""
        tier_stats = {}
        
        for tier, store in self.tier_stores.items():
            tier_stats[tier.value] = store.get_stats()
        
        return {
            "tier_statistics": tier_stats,
            "indexing_statistics": self.indexing_stats.copy(),
            "total_tiers": len(self.tier_stores),
            "embedding_pipeline": self.embedding_pipeline.get_stats()
        }
    
    def save_all_tiers(self):
        """Save all tier indices to disk"""
        logger.info("Saving all tier indices")
        
        for tier, store in self.tier_stores.items():
            tier_path = self.tier_paths[tier]
            store.save(tier_path)
            logger.info(f"✅ Saved {tier.value} index to {tier_path}")
    
    def load_tier(self, tier: DocumentTier) -> bool:
        """
        Load a specific tier from disk
        
        Args:
            tier: Tier to load
            
        Returns:
            True if loaded successfully, False otherwise
        """
        tier_path = self.tier_paths.get(tier)
        if not tier_path or not Path(tier_path).exists():
            logger.warning(f"No saved index found for {tier.value} at {tier_path}")
            return False
        
        try:
            self.tier_stores[tier] = FAISSVectorStore.load(
                tier_path, 
                embedding_pipeline=self.embedding_pipeline
            )
            logger.info(f"✅ Loaded {tier.value} index from {tier_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load {tier.value} index: {e}")
            return False
    
    def load_all_tiers(self) -> Dict[DocumentTier, bool]:
        """
        Load all available tier indices from disk
        
        Returns:
            Dictionary mapping tiers to load success status
        """
        logger.info("Loading all available tier indices")
        
        load_results = {}
        for tier in self.tier_stores.keys():
            load_results[tier] = self.load_tier(tier)
        
        successful_loads = sum(load_results.values())
        logger.info(f"✅ Successfully loaded {successful_loads}/{len(load_results)} tier indices")
        
        return load_results


def create_tiered_index_config(
    base_index_path: str,
    use_gpu: bool = None,
    embedding_batch_size: int = 32
) -> TieredIndexConfig:
    """
    Create optimized tiered index configuration for legal documents
    
    Args:
        base_index_path: Base directory for storing indices
        use_gpu: Whether to use GPU acceleration
        embedding_batch_size: Batch size for embedding generation
        
    Returns:
        Configured TieredIndexConfig instance
    """
    # Create embedding configuration
    embedding_config = create_legal_embedding_config(
        device="auto",
        batch_size=embedding_batch_size,
        enable_cache=True
    )
    
    # Tier 1: High-performance index for premium documents
    tier_1_config = create_legal_index_config(
        index_type="HNSW",  # Fast, high-quality search
        use_gpu=use_gpu,
        nlist=500,  # Smaller for faster search
        nprobe=20   # Higher precision
    )
    
    # Tier 2: Balanced index for standard documents
    tier_2_config = create_legal_index_config(
        index_type="IVF",   # Good balance of speed and memory
        use_gpu=use_gpu,
        nlist=1000,
        nprobe=10
    )
    
    # Tier 3: Efficiency-focused index for supplementary documents
    tier_3_config = create_legal_index_config(
        index_type="IVF",   # Memory efficient
        use_gpu=False,      # Use CPU to save GPU memory
        nlist=2000,         # Larger clusters for efficiency
        nprobe=5            # Faster search, lower precision
    )
    
    return TieredIndexConfig(
        base_index_path=base_index_path,
        embedding_config=embedding_config,
        tier_1_config=tier_1_config,
        tier_2_config=tier_2_config,
        tier_3_config=tier_3_config,
        default_search_tiers=[DocumentTier.TIER_1, DocumentTier.TIER_2],
        tier_1_weight=1.0,
        tier_2_weight=0.8,
        tier_3_weight=0.6,
        enable_parallel_search=True,
        cache_embeddings=True
    )
