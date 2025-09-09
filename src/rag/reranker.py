#!/usr/bin/env python3
"""
Cross-Encoder Reranker for Legal Document Retrieval

Reranks retrieval results using cross-encoder models for improved relevance.
Includes both transformer-based and lightweight alternatives.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import re
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)

# Try to import transformers, fall back to lightweight reranking if not available
try:
    from sentence_transformers import CrossEncoder
    HAS_TRANSFORMERS = True
except ImportError:
    logger.warning("sentence-transformers not available. Using lightweight reranker.")
    HAS_TRANSFORMERS = False

@dataclass
class RerankResult:
    """Reranked retrieval result."""
    document_id: str
    chunk_id: str
    text: str
    original_score: float
    rerank_score: float
    final_score: float
    metadata: Dict[str, Any]
    original_rank: int
    final_rank: int
    tier: str

class LightweightReranker:
    """Lightweight reranker using lexical and legal-specific features."""
    
    def __init__(self):
        """Initialize lightweight reranker."""
        
        # Legal term weights
        self.legal_terms = {
            # High-value legal terms
            'constitutional': 2.0,
            'precedent': 2.0,
            'statute': 1.8,
            'regulation': 1.5,
            'holding': 1.8,
            'ruling': 1.5,
            'decision': 1.3,
            'opinion': 1.3,
            'judgment': 1.5,
            'order': 1.2,
            
            # Legal concepts
            'due process': 2.0,
            'equal protection': 2.0,
            'commerce clause': 1.8,
            'first amendment': 2.0,
            'fourth amendment': 2.0,
            'fifth amendment': 2.0,
            'fourteenth amendment': 2.0,
            
            # Legal procedures
            'motion': 1.2,
            'appeal': 1.5,
            'certiorari': 2.0,
            'remand': 1.5,
            'affirm': 1.3,
            'reverse': 1.5,
            'overrule': 2.0,
            
            # Legal standards
            'strict scrutiny': 2.0,
            'rational basis': 1.8,
            'intermediate scrutiny': 1.8,
            'compelling interest': 1.8,
            'substantial burden': 1.5
        }
        
        # Citation patterns (boost relevance)
        self.citation_patterns = [
            r'\d+\s+U\.S\.\s+\d+',  # Supreme Court
            r'\d+\s+F\.\d+d\s+\d+',  # Federal Circuit
            r'\d+\s+F\.Supp\.\d*\s+\d+',  # District Court
            r'\d+\s+S\.Ct\.\s+\d+',  # Supreme Court (S.Ct.)
            r'\d+\s+L\.Ed\.\d*\s+\d+'  # Lawyer's Edition
        ]
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        alpha: float = 0.7
    ) -> List[RerankResult]:
        """
        Rerank results using lightweight features.
        
        Args:
            query: Original search query
            results: List of retrieval results
            alpha: Weight for original score vs rerank score
            
        Returns:
            List of reranked results
        """
        
        query_lower = query.lower()
        query_terms = set(query_lower.split())
        
        reranked = []
        
        for rank, result in enumerate(results):
            text = result.get('text', '').lower()
            original_score = result.get('score', result.get('combined_score', 0))
            
            # Calculate rerank score
            rerank_score = self._calculate_rerank_score(query_terms, text, result)
            
            # Combine scores
            final_score = alpha * original_score + (1 - alpha) * rerank_score
            
            rerank_result = RerankResult(
                document_id=result.get('document_id', ''),
                chunk_id=result.get('chunk_id', ''),
                text=result.get('text', ''),
                original_score=original_score,
                rerank_score=rerank_score,
                final_score=final_score,
                metadata=result.get('metadata', {}),
                original_rank=rank,
                final_rank=-1,  # Will be set after sorting
                tier=result.get('tier', 'unknown')
            )
            
            reranked.append(rerank_result)
        
        # Sort by final score and update final ranks
        reranked.sort(key=lambda x: x.final_score, reverse=True)
        for new_rank, result in enumerate(reranked):
            result.final_rank = new_rank
        
        return reranked
    
    def _calculate_rerank_score(
        self,
        query_terms: set,
        text: str,
        result: Dict[str, Any]
    ) -> float:
        """Calculate rerank score based on multiple features."""
        
        score = 0.0
        
        # 1. Exact term matching
        text_terms = set(text.split())
        exact_matches = len(query_terms.intersection(text_terms))
        score += exact_matches * 0.2
        
        # 2. Legal term weighting
        for legal_term, weight in self.legal_terms.items():
            if legal_term in text:
                score += weight * 0.1
        
        # 3. Citation presence (indicates authoritative content)
        citation_count = sum(
            len(re.findall(pattern, text, re.IGNORECASE))
            for pattern in self.citation_patterns
        )
        score += min(citation_count * 0.15, 0.3)  # Cap citation boost
        
        # 4. Position bias (earlier chunks often more important)
        chunk_index = result.get('chunk_index', 0)
        if chunk_index < 5:  # Early chunks get boost
            score += (5 - chunk_index) * 0.05
        
        # 5. Content density
        content_density = result.get('content_density', 0.5)
        score += content_density * 0.1
        
        # 6. Legal concept matching
        legal_concepts = result.get('legal_concepts', [])
        if legal_concepts:
            concept_boost = min(len(legal_concepts) * 0.05, 0.2)
            score += concept_boost
        
        # 7. Section type relevance
        section_type = result.get('section_type', '')
        section_weights = {
            'holding': 0.2,
            'opinion': 0.15,
            'facts': 0.1,
            'procedure': 0.05,
            'dissent': 0.08
        }
        score += section_weights.get(section_type, 0.0)
        
        # Normalize score to [0, 1]
        return min(score, 1.0)

class CrossEncoderReranker:
    """Transformer-based cross-encoder reranker."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder reranker.
        
        Args:
            model_name: Name of the cross-encoder model to use
        """
        self.model_name = model_name
        self.model = None
        self.fallback_reranker = LightweightReranker()
        
        if HAS_TRANSFORMERS:
            try:
                self.model = CrossEncoder(model_name)
                logger.info(f"✅ Loaded cross-encoder model: {model_name}")
            except Exception as e:
                logger.warning(f"Failed to load transformer model: {e}")
                logger.info("Falling back to lightweight reranker")
        else:
            logger.info("Using lightweight reranker (transformers not available)")
    
    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        alpha: float = 0.6,
        batch_size: int = 32
    ) -> List[RerankResult]:
        """
        Rerank results using cross-encoder or fallback method.
        
        Args:
            query: Original search query
            results: List of retrieval results
            alpha: Weight for original score vs rerank score
            batch_size: Batch size for transformer inference
            
        Returns:
            List of reranked results
        """
        
        if self.model is None:
            # Use lightweight reranker as fallback
            return self.fallback_reranker.rerank(query, results, alpha)
        
        try:
            return self._transformer_rerank(query, results, alpha, batch_size)
        except Exception as e:
            logger.warning(f"Transformer reranking failed: {e}")
            logger.info("Falling back to lightweight reranker")
            return self.fallback_reranker.rerank(query, results, alpha)
    
    def _transformer_rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        alpha: float,
        batch_size: int
    ) -> List[RerankResult]:
        """Rerank using transformer cross-encoder."""
        
        # Prepare query-document pairs
        pairs = []
        for result in results:
            text = result.get('text', '')[:512]  # Truncate for efficiency
            pairs.append([query, text])
        
        # Get cross-encoder scores in batches
        rerank_scores = []
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i + batch_size]
            batch_scores = self.model.predict(batch_pairs)
            rerank_scores.extend(batch_scores)
        
        # Normalize rerank scores
        rerank_scores = np.array(rerank_scores)
        rerank_scores = (rerank_scores - rerank_scores.min()) / (rerank_scores.max() - rerank_scores.min() + 1e-8)
        
        # Create reranked results
        reranked = []
        for rank, (result, rerank_score) in enumerate(zip(results, rerank_scores)):
            original_score = result.get('score', result.get('combined_score', 0))
            final_score = alpha * original_score + (1 - alpha) * rerank_score
            
            rerank_result = RerankResult(
                document_id=result.get('document_id', ''),
                chunk_id=result.get('chunk_id', ''),
                text=result.get('text', ''),
                original_score=original_score,
                rerank_score=float(rerank_score),
                final_score=final_score,
                metadata=result.get('metadata', {}),
                original_rank=rank,
                final_rank=-1,
                tier=result.get('tier', 'unknown')
            )
            
            reranked.append(rerank_result)
        
        # Sort by final score and update final ranks
        reranked.sort(key=lambda x: x.final_score, reverse=True)
        for new_rank, result in enumerate(reranked):
            result.final_rank = new_rank
        
        return reranked

def create_reranker(
    use_transformer: bool = True,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
) -> CrossEncoderReranker:
    """
    Create reranker with automatic fallback.
    
    Args:
        use_transformer: Whether to try using transformer model
        model_name: Transformer model name to use
        
    Returns:
        Configured reranker
    """
    if use_transformer and HAS_TRANSFORMERS:
        return CrossEncoderReranker(model_name)
    else:
        # Return reranker that will use lightweight method
        reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
        reranker.model_name = "lightweight"
        reranker.model = None
        reranker.fallback_reranker = LightweightReranker()
        return reranker

def test_reranker():
    """Test reranker functionality."""
    
    # Sample results
    sample_results = [
        {
            'document_id': 'doc1',
            'chunk_id': 'chunk1',
            'text': 'The Supreme Court held that the constitutional right to due process was violated in this landmark case.',
            'score': 0.7,
            'metadata': {'court': 'Supreme Court'},
            'section_type': 'holding',
            'legal_concepts': ['constitutional:due process']
        },
        {
            'document_id': 'doc2',
            'chunk_id': 'chunk2', 
            'text': 'In the motion to dismiss, plaintiff failed to state a claim upon which relief can be granted.',
            'score': 0.8,
            'metadata': {'court': 'District Court'},
            'section_type': 'procedure',
            'legal_concepts': ['procedural:motion']
        },
        {
            'document_id': 'doc3',
            'chunk_id': 'chunk3',
            'text': 'The constitutional analysis requires strict scrutiny when fundamental rights are at stake.',
            'score': 0.6,
            'metadata': {'court': 'Circuit Court'},
            'section_type': 'opinion',
            'legal_concepts': ['constitutional:strict scrutiny']
        }
    ]
    
    query = "constitutional due process Supreme Court"
    
    # Test lightweight reranker
    print("🔄 RERANKER TEST RESULTS")
    print("=" * 50)
    
    reranker = create_reranker(use_transformer=False)
    reranked = reranker.rerank(query, sample_results)
    
    print(f"Query: '{query}'\n")
    print("Reranked Results:")
    for i, result in enumerate(reranked):
        print(f"{i+1}. Doc: {result.document_id}")
        print(f"   Original Score: {result.original_score:.3f}")
        print(f"   Rerank Score: {result.rerank_score:.3f}")
        print(f"   Final Score: {result.final_score:.3f}")
        print(f"   Rank Change: {result.original_rank} → {result.final_rank}")
        print(f"   Text: {result.text[:100]}...\n")

if __name__ == "__main__":
    test_reranker()
