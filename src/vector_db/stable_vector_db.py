"""
Production Vector Database Implementation

This module provides a stable FAISS vector database implementation using 
DistilBERT embeddings, avoiding the BGE model segmentation fault issues.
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
from enum import Enum

import faiss
import torch
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger(__name__)


class DocumentTier(Enum):
    """Document tier classification"""
    TIER_1 = "tier_1"  # High-value: Supreme Court, Circuit Court opinions
    TIER_2 = "tier_2"  # Standard: District Court, State Court opinions
    TIER_3 = "tier_3"  # Supplementary: Briefs, filings, other documents


@dataclass
class EmbeddingConfig:
    """Configuration for embeddings"""
    model_name: str = "distilbert-base-uncased"
    device: str = "cpu"  # Force CPU for stability
    max_length: int = 512
    normalize_embeddings: bool = True
    batch_size: int = 16  # Smaller batch for stability
    cache_dir: Optional[str] = None


@dataclass
class IndexConfig:
    """Configuration for FAISS index"""
    index_type: str = "Flat"  # Use Flat for reliability
    save_path: Optional[str] = None


@dataclass 
class MetadataFilter:
    """Metadata-based filtering for vector search"""
    
    # Document type filters
    document_types: Optional[List[str]] = None
    jurisdictions: Optional[List[str]] = None
    courts: Optional[List[str]] = None
    
    # Date range filters
    date_after: Optional[str] = None
    date_before: Optional[str] = None
    
    # Content filters
    min_text_length: Optional[int] = None
    max_text_length: Optional[int] = None
    
    # Legal-specific filters
    case_types: Optional[List[str]] = None
    practice_areas: Optional[List[str]] = None
    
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


class StableEmbeddings:
    """
    Stable embedding generator using DistilBERT
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.dimension = 768  # DistilBERT dimension
        
        logger.info(f"Initializing embeddings with {config.model_name}")
        self._load_model()
    
    def _load_model(self):
        """Load tokenizer and model"""
        try:
            logger.info(f"Loading {self.config.model_name}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                cache_dir=self.config.cache_dir
            )
            self.model = AutoModel.from_pretrained(
                self.config.model_name,
                cache_dir=self.config.cache_dir
            )
            
            # Set to eval mode and move to device
            self.model.eval()
            if self.config.device != "cpu":
                self.model = self.model.to(self.config.device)
            
            logger.info(f"✅ {self.config.model_name} loaded successfully on {self.config.device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode a batch of texts to embeddings
        
        Args:
            texts: List of text strings
            
        Returns:
            Numpy array of embeddings
        """
        embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), self.config.batch_size):
                batch_texts = texts[i:i + self.config.batch_size]
                
                # Tokenize batch
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt"
                )
                
                # Move to device if needed
                if self.config.device != "cpu":
                    inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
                
                # Get embeddings
                outputs = self.model(**inputs)
                
                # Mean pooling
                hidden_state = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                
                # Mean pooling with attention mask
                masked_hidden = hidden_state * attention_mask.unsqueeze(-1)
                summed = torch.sum(masked_hidden, dim=1)
                counts = torch.sum(attention_mask, dim=1, keepdim=True)
                batch_embeddings = summed / counts
                
                # Move back to CPU and convert to numpy
                batch_embeddings = batch_embeddings.cpu().numpy()
                embeddings.extend(batch_embeddings)
        
        embeddings = np.array(embeddings)
        
        # Normalize if requested
        if self.config.normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query"""
        embeddings = self.encode_batch([query])
        return embeddings[0]


class StableVectorStore:
    """
    Stable FAISS vector store implementation
    """
    
    def __init__(
        self, 
        embedding_dim: int,
        index_config: IndexConfig,
        embedder: Optional[StableEmbeddings] = None
    ):
        self.embedding_dim = embedding_dim
        self.config = index_config
        self.embedder = embedder
        
        # FAISS index and metadata storage
        self.index = None
        self.metadata_store = {}
        self.id_counter = 0
        
        logger.info(f"Initializing stable vector store")
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index"""
        # Use flat index for reliability
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        logger.info(f"✅ Created Flat index with dimension {self.embedding_dim}")
    
    def add_documents(
        self, 
        embeddings: np.ndarray, 
        metadata_list: List[Dict[str, Any]]
    ) -> List[int]:
        """Add documents to the vector store"""
        if len(embeddings) != len(metadata_list):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        if embeddings.size == 0:
            return []
        
        logger.info(f"Adding {len(embeddings)} documents to vector store")
        
        # Ensure correct dtype
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # Generate document IDs
        doc_ids = list(range(self.id_counter, self.id_counter + len(embeddings)))
        self.id_counter += len(embeddings)
        
        # Store metadata
        for doc_id, metadata in zip(doc_ids, metadata_list):
            self.metadata_store[doc_id] = metadata
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        logger.info(f"✅ Added {len(embeddings)} documents, total: {self.index.ntotal}")
        return doc_ids
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        
        # Search with larger k if filtering
        search_k = k * 3 if metadata_filter else k
        search_k = min(search_k, self.index.ntotal)
        
        if search_k == 0:
            return []
        
        # Perform search
        scores, indices = self.index.search(query_embedding, search_k)
        scores = scores[0]
        indices = indices[0]
        
        # Collect and filter results
        results = []
        
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
                
            metadata = self.metadata_store.get(idx, {})
            
            # Apply metadata filter
            if metadata_filter and not metadata_filter.matches(metadata):
                continue
            
            result = {
                "id": int(idx),
                "score": float(score),
                **metadata
            }
            results.append(result)
            
            if len(results) >= k:
                break
        
        return results
    
    def save(self, save_path: str):
        """Save index and metadata"""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = save_path / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata_path = save_path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata_store, f)
        
        # Save configuration
        config_path = save_path / "config.json"
        config_dict = {
            "embedding_dim": self.embedding_dim,
            "id_counter": self.id_counter,
            "total_vectors": self.index.ntotal
        }
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"✅ Saved vector store to {save_path}")
    
    @classmethod
    def load(cls, load_path: str, embedder: Optional[StableEmbeddings] = None):
        """Load vector store from disk"""
        load_path = Path(load_path)
        
        # Load configuration
        config_path = load_path / "config.json"
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Create instance
        index_config = IndexConfig()
        vector_store = cls(
            embedding_dim=config_dict["embedding_dim"],
            index_config=index_config,
            embedder=embedder
        )
        
        # Load FAISS index
        index_path = load_path / "index.faiss"
        vector_store.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = load_path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            vector_store.metadata_store = pickle.load(f)
        
        vector_store.id_counter = config_dict["id_counter"]
        
        logger.info(f"✅ Loaded vector store from {load_path}")
        return vector_store
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "metadata_entries": len(self.metadata_store)
        }


class TieredVectorDatabase:
    """
    Tiered vector database for legal documents
    """
    
    def __init__(self, base_path: str, embedding_config: Optional[EmbeddingConfig] = None):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize embedder
        if embedding_config is None:
            embedding_config = EmbeddingConfig()
        
        self.embedder = StableEmbeddings(embedding_config)
        
        # Initialize tier stores
        self.tier_stores: Dict[DocumentTier, StableVectorStore] = {}
        self._initialize_tiers()
        
        # Statistics
        self.stats = {
            "documents_by_tier": {tier.value: 0 for tier in DocumentTier},
            "total_documents": 0
        }
    
    def _initialize_tiers(self):
        """Initialize tier-specific vector stores"""
        index_config = IndexConfig()
        
        for tier in [DocumentTier.TIER_1, DocumentTier.TIER_2]:
            self.tier_stores[tier] = StableVectorStore(
                embedding_dim=self.embedder.dimension,
                index_config=index_config,
                embedder=self.embedder
            )
        
        logger.info(f"✅ Initialized {len(self.tier_stores)} tier stores")
    
    def _classify_document_tier(self, metadata: Dict[str, Any]) -> DocumentTier:
        """Classify document into appropriate tier"""
        court = metadata.get("court", "").lower()
        jurisdiction = metadata.get("jurisdiction", "").lower()
        document_type = metadata.get("document_type", "").lower()
        
        # Tier 1: High-value courts
        if ("supreme" in court or 
            "circuit" in court or 
            "appellate" in court):
            return DocumentTier.TIER_1
        
        # Tier 2: Everything else
        return DocumentTier.TIER_2
    
    def add_documents(self, documents: List[Dict[str, Any]], text_field: str = "text") -> Dict[DocumentTier, List[int]]:
        """Add documents to appropriate tiers"""
        if not documents:
            return {}
        
        logger.info(f"Adding {len(documents)} documents to tiered database")
        
        # Group by tier
        tier_documents = {tier: [] for tier in self.tier_stores.keys()}
        
        for doc in documents:
            tier = self._classify_document_tier(doc)
            if tier in tier_documents:
                tier_documents[tier].append(doc)
        
        # Process each tier
        tier_doc_ids = {}
        
        for tier, docs in tier_documents.items():
            if not docs:
                tier_doc_ids[tier] = []
                continue
            
            logger.info(f"Processing {len(docs)} documents for {tier.value}")
            
            # Extract texts and generate embeddings
            texts = [doc.get(text_field, "") for doc in docs]
            embeddings = self.embedder.encode_batch(texts)
            
            # Add tier info to metadata
            enhanced_metadata = []
            for doc in docs:
                enhanced_doc = doc.copy()
                enhanced_doc["tier"] = tier.value
                enhanced_doc["text_length"] = len(enhanced_doc.get(text_field, ""))
                enhanced_metadata.append(enhanced_doc)
            
            # Add to tier store
            doc_ids = self.tier_stores[tier].add_documents(embeddings, enhanced_metadata)
            tier_doc_ids[tier] = doc_ids
            
            # Update stats
            self.stats["documents_by_tier"][tier.value] += len(docs)
        
        self.stats["total_documents"] = sum(self.stats["documents_by_tier"].values())
        
        total_added = sum(len(ids) for ids in tier_doc_ids.values())
        logger.info(f"✅ Added {total_added} documents across tiers")
        
        return tier_doc_ids
    
    def search(
        self,
        query: str,
        k: int = 10,
        tiers: Optional[List[DocumentTier]] = None,
        metadata_filter: Optional[MetadataFilter] = None
    ) -> List[Dict[str, Any]]:
        """Search across specified tiers"""
        if tiers is None:
            tiers = [DocumentTier.TIER_1, DocumentTier.TIER_2]
        
        # Generate query embedding
        query_embedding = self.embedder.encode_query(query)
        
        # Search each tier
        all_results = []
        tier_weights = {
            DocumentTier.TIER_1: 1.0,
            DocumentTier.TIER_2: 0.8,
            DocumentTier.TIER_3: 0.6
        }
        
        for tier in tiers:
            if tier not in self.tier_stores:
                continue
            
            tier_results = self.tier_stores[tier].search(
                query_embedding,
                k=k,
                metadata_filter=metadata_filter
            )
            
            # Apply tier weighting
            weight = tier_weights.get(tier, 1.0)
            for result in tier_results:
                result["weighted_score"] = result["score"] * weight
                result["tier_weight"] = weight
                result["search_tier"] = tier.value
                all_results.append(result)
        
        # Sort by weighted score
        all_results.sort(key=lambda x: x["weighted_score"], reverse=True)
        
        return all_results[:k]
    
    def save_all_tiers(self):
        """Save all tier indices"""
        for tier, store in self.tier_stores.items():
            tier_path = self.base_path / tier.value
            store.save(str(tier_path))
        
        logger.info("✅ Saved all tier indices")
    
    def load_all_tiers(self):
        """Load all tier indices"""
        for tier in self.tier_stores.keys():
            tier_path = self.base_path / tier.value
            if tier_path.exists():
                self.tier_stores[tier] = StableVectorStore.load(str(tier_path), self.embedder)
        
        logger.info("✅ Loaded available tier indices")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        tier_stats = {}
        for tier, store in self.tier_stores.items():
            tier_stats[tier.value] = store.get_stats()
        
        return {
            "tier_statistics": tier_stats,
            "document_statistics": self.stats,
            "total_tiers": len(self.tier_stores)
        }
