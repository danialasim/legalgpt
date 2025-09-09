#!/usr/bin/env python3
"""
Hybrid Retrieval System: Dense + Sparse (BM25) 

Combines TF-IDF dense vectors with BM25 sparse retrieval for optimal performance.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import pickle
import json
from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

# Try to download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Structured retrieval result."""
    document_id: str
    chunk_id: str
    text: str
    dense_score: float
    sparse_score: float
    combined_score: float
    metadata: Dict[str, Any]
    rank_dense: int
    rank_sparse: int
    tier: str

class BM25Retriever:
    """BM25-based sparse retrieval system."""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever.
        
        Args:
            k1: Controls term frequency impact (typical: 1.2-2.0)
            b: Controls document length normalization (typical: 0.75)
        """
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.documents = []
        self.metadata = []
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        self.is_fitted = False
        
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25."""
        # Convert to lowercase and remove special characters
        text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and apply stemming
        tokens = [
            self.stemmer.stem(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        return tokens
    
    def fit(self, documents: List[str], metadata: List[Dict[str, Any]]):
        """Fit BM25 on document corpus."""
        logger.info(f"Fitting BM25 on {len(documents)} documents")
        
        self.documents = documents
        self.metadata = metadata
        
        # Preprocess all documents
        processed_docs = [self._preprocess_text(doc) for doc in documents]
        
        # Fit BM25
        self.bm25 = BM25Okapi(processed_docs, k1=self.k1, b=self.b)
        self.is_fitted = True
        
        logger.info("✅ BM25 fitting completed")
    
    def search(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        """Search using BM25."""
        if not self.is_fitted:
            raise ValueError("BM25 not fitted. Call fit() first.")
        
        # Preprocess query
        query_tokens = self._preprocess_text(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top k results
        top_indices = np.argsort(scores)[::-1][:k]
        results = [(idx, scores[idx]) for idx in top_indices]
        
        return results
    
    def save(self, save_path: str):
        """Save BM25 model."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save BM25 model
        with open(save_path / "bm25_model.pkl", 'wb') as f:
            pickle.dump(self.bm25, f)
        
        # Save metadata
        with open(save_path / "bm25_metadata.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata,
                'k1': self.k1,
                'b': self.b,
                'is_fitted': self.is_fitted
            }, f)
        
        logger.info(f"BM25 model saved to {save_path}")
    
    def load(self, load_path: str):
        """Load BM25 model."""
        load_path = Path(load_path)
        
        # Load BM25 model
        with open(load_path / "bm25_model.pkl", 'rb') as f:
            self.bm25 = pickle.load(f)
        
        # Load metadata
        with open(load_path / "bm25_metadata.pkl", 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
            self.k1 = data['k1']
            self.b = data['b']
            self.is_fitted = data['is_fitted']
        
        logger.info(f"BM25 model loaded from {load_path}")

class HybridRetriever:
    """Hybrid retrieval combining dense (TF-IDF) and sparse (BM25) methods."""
    
    def __init__(
        self,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        normalize_scores: bool = True
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_weight: Weight for dense retrieval scores
            sparse_weight: Weight for sparse retrieval scores  
            normalize_scores: Whether to normalize scores before combining
        """
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.normalize_scores = normalize_scores
        
        # Retrieval components
        self.dense_retriever = None  # Will be set externally
        self.sparse_retriever = BM25Retriever()
        
        self.is_fitted = False
        
    def fit(
        self,
        documents: List[str],
        metadata: List[Dict[str, Any]],
        dense_retriever=None
    ):
        """Fit both dense and sparse retrievers."""
        logger.info(f"Fitting hybrid retriever on {len(documents)} documents")
        
        # Set dense retriever
        if dense_retriever is not None:
            self.dense_retriever = dense_retriever
        
        # Fit BM25 sparse retriever
        self.sparse_retriever.fit(documents, metadata)
        
        self.is_fitted = True
        logger.info("✅ Hybrid retriever fitting completed")
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        if len(scores) == 0:
            return scores
        
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        if max_score == min_score:
            return np.ones_like(scores)
        
        return (scores - min_score) / (max_score - min_score)
    
    def search(
        self,
        query: str,
        k: int = 10,
        dense_k: int = None,
        sparse_k: int = None
    ) -> List[RetrievalResult]:
        """
        Hybrid search combining dense and sparse retrieval.
        
        Args:
            query: Search query
            k: Final number of results to return
            dense_k: Number of results from dense retrieval (default: 2*k)
            sparse_k: Number of results from sparse retrieval (default: 2*k)
        """
        if not self.is_fitted:
            raise ValueError("Hybrid retriever not fitted. Call fit() first.")
        
        if dense_k is None:
            dense_k = min(2 * k, 50)
        if sparse_k is None:
            sparse_k = min(2 * k, 50)
        
        # Get dense retrieval results
        dense_results = []
        if self.dense_retriever is not None:
            try:
                dense_raw = self.dense_retriever.search(query, k=dense_k)
                dense_results = [
                    (i, result.get('score', 0), result) 
                    for i, result in enumerate(dense_raw)
                ]
            except Exception as e:
                logger.warning(f"Dense retrieval failed: {e}")
        
        # Get sparse retrieval results  
        sparse_results = []
        try:
            sparse_raw = self.sparse_retriever.search(query, k=sparse_k)
            sparse_results = [
                (idx, score, {
                    'text': self.sparse_retriever.documents[idx],
                    'metadata': self.sparse_retriever.metadata[idx],
                    'document_id': self.sparse_retriever.metadata[idx].get('document_id', f'doc_{idx}'),
                    'chunk_id': self.sparse_retriever.metadata[idx].get('chunk_id', f'chunk_{idx}')
                })
                for idx, score in sparse_raw
            ]
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")
        
        # Combine and score results
        combined_results = self._combine_results(
            dense_results, sparse_results, query
        )
        
        # Sort by combined score and return top k
        combined_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        return combined_results[:k]
    
    def _combine_results(
        self,
        dense_results: List[Tuple[int, float, Dict]],
        sparse_results: List[Tuple[int, float, Dict]],
        query: str
    ) -> List[RetrievalResult]:
        """Combine dense and sparse results."""
        
        # Create document ID to result mapping
        all_docs = {}
        
        # Process dense results
        dense_scores = {}
        if dense_results:
            scores = [score for _, score, _ in dense_results]
            if self.normalize_scores:
                scores = self._normalize_scores(np.array(scores))
            
            for rank, (_, raw_score, result) in enumerate(dense_results):
                doc_id = result.get('document_id', result.get('id', f'dense_{rank}'))
                chunk_id = result.get('chunk_id', f'chunk_{rank}')
                
                dense_scores[doc_id] = scores[rank] if self.normalize_scores else raw_score
                
                if doc_id not in all_docs:
                    all_docs[doc_id] = {
                        'document_id': doc_id,
                        'chunk_id': chunk_id,
                        'text': result.get('text', ''),
                        'metadata': result.get('metadata', {}),
                        'dense_score': scores[rank] if self.normalize_scores else raw_score,
                        'sparse_score': 0.0,
                        'rank_dense': rank,
                        'rank_sparse': float('inf'),
                        'tier': result.get('search_tier', result.get('tier', 'unknown'))
                    }
        
        # Process sparse results
        sparse_scores = {}
        if sparse_results:
            scores = [score for _, score, _ in sparse_results]
            if self.normalize_scores:
                scores = self._normalize_scores(np.array(scores))
            
            for rank, (_, raw_score, result) in enumerate(sparse_results):
                doc_id = result.get('document_id', f'sparse_{rank}')
                chunk_id = result.get('chunk_id', f'chunk_{rank}')
                
                sparse_scores[doc_id] = scores[rank] if self.normalize_scores else raw_score
                
                if doc_id not in all_docs:
                    all_docs[doc_id] = {
                        'document_id': doc_id,
                        'chunk_id': chunk_id,
                        'text': result.get('text', ''),
                        'metadata': result.get('metadata', {}),
                        'dense_score': 0.0,
                        'sparse_score': scores[rank] if self.normalize_scores else raw_score,
                        'rank_dense': float('inf'),
                        'rank_sparse': rank,
                        'tier': result.get('tier', 'unknown')
                    }
                else:
                    all_docs[doc_id]['sparse_score'] = scores[rank] if self.normalize_scores else raw_score
                    all_docs[doc_id]['rank_sparse'] = rank
        
        # Calculate combined scores
        results = []
        for doc_id, doc_data in all_docs.items():
            combined_score = (
                self.dense_weight * doc_data['dense_score'] +
                self.sparse_weight * doc_data['sparse_score']
            )
            
            result = RetrievalResult(
                document_id=doc_data['document_id'],
                chunk_id=doc_data['chunk_id'],
                text=doc_data['text'],
                dense_score=doc_data['dense_score'],
                sparse_score=doc_data['sparse_score'],
                combined_score=combined_score,
                metadata=doc_data['metadata'],
                rank_dense=doc_data['rank_dense'],
                rank_sparse=doc_data['rank_sparse'],
                tier=doc_data['tier']
            )
            
            results.append(result)
        
        return results
    
    def save(self, save_path: str):
        """Save hybrid retriever."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save sparse retriever
        self.sparse_retriever.save(save_path / "sparse")
        
        # Save hybrid config
        config = {
            'dense_weight': self.dense_weight,
            'sparse_weight': self.sparse_weight,
            'normalize_scores': self.normalize_scores,
            'is_fitted': self.is_fitted
        }
        
        with open(save_path / "hybrid_config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Hybrid retriever saved to {save_path}")
    
    def load(self, load_path: str):
        """Load hybrid retriever."""
        load_path = Path(load_path)
        
        # Load sparse retriever
        self.sparse_retriever.load(load_path / "sparse")
        
        # Load hybrid config
        with open(load_path / "hybrid_config.json", 'r') as f:
            config = json.load(f)
            
        self.dense_weight = config['dense_weight']
        self.sparse_weight = config['sparse_weight']
        self.normalize_scores = config['normalize_scores']
        self.is_fitted = config['is_fitted']
        
        logger.info(f"Hybrid retriever loaded from {load_path}")

def create_hybrid_retriever_from_vector_db(
    vector_db_path: str,
    dense_weight: float = 0.7,
    sparse_weight: float = 0.3
) -> HybridRetriever:
    """Create hybrid retriever from existing vector database."""
    
    # Import here to avoid circular imports
    from demo_minimal_vector_db import MinimalTieredDB
    
    # Load dense retriever
    dense_db = MinimalTieredDB(base_path=vector_db_path, max_features=10000)
    dense_db.load_all_tiers()
    
    # Extract documents and metadata for BM25
    documents = []
    metadata = []
    
    # Get data from tier 2 (where all our data is)
    tier_2_store = dense_db.tier_stores.get('tier_2')
    if tier_2_store and hasattr(tier_2_store, 'metadata'):
        for meta in tier_2_store.metadata:
            documents.append(meta.get('text', ''))
            metadata.append(meta)
    
    # Create hybrid retriever
    hybrid_retriever = HybridRetriever(
        dense_weight=dense_weight,
        sparse_weight=sparse_weight
    )
    
    # Fit with documents and set dense retriever
    hybrid_retriever.fit(documents, metadata, dense_retriever=dense_db)
    
    logger.info(f"✅ Created hybrid retriever with {len(documents)} documents")
    
    return hybrid_retriever
