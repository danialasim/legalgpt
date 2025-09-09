#!/usr/bin/env python3
"""
Advanced RAG Pipeline for Legal Document Retrieval

Integrates all components into a cohesive retrieval system:
- Hybrid retrieval (dense + sparse)
- Query routing between tiers
- Cross-encoder reranking
- Advanced metadata filtering
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

from .hybrid_retriever import HybridRetriever, create_hybrid_retriever_from_vector_db
from .query_router import QueryRouter, RoutingDecision
from .reranker import CrossEncoderReranker, create_reranker
from .metadata_filter import AdvancedMetadataFilter

logger = logging.getLogger(__name__)

@dataclass
class RAGResult:
    """Final RAG pipeline result."""
    document_id: str
    chunk_id: str
    text: str
    final_score: float
    tier: str
    metadata: Dict[str, Any]
    
    # Scoring breakdown
    dense_score: float
    sparse_score: float
    combined_score: float
    rerank_score: float
    
    # Ranking information
    original_rank: int
    final_rank: int
    
    # Pipeline metadata
    routing_decision: Optional[RoutingDecision] = None
    processing_time_ms: float = 0.0

@dataclass
class RAGPipelineConfig:
    """Configuration for RAG pipeline."""
    
    # Hybrid retrieval settings
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    hybrid_k: int = 50  # Initial retrieval size
    
    # Query routing settings
    use_query_routing: bool = True
    routing_threshold: float = 0.6  # Confidence threshold for routing
    
    # Reranking settings
    use_reranking: bool = True
    rerank_alpha: float = 0.6  # Weight for original vs rerank scores
    rerank_top_k: int = 20  # Number of results to rerank
    
    # Final output settings
    final_k: int = 10  # Final number of results to return
    min_score_threshold: float = 0.0  # Minimum score to include
    
    # Performance settings
    enable_caching: bool = False
    cache_ttl_seconds: int = 3600

class AdvancedRAGPipeline:
    """Advanced RAG pipeline integrating all retrieval components."""
    
    def __init__(
        self,
        vector_db_path: str,
        config: Optional[RAGPipelineConfig] = None
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            vector_db_path: Path to the vector database
            config: Pipeline configuration
        """
        self.vector_db_path = Path(vector_db_path)
        self.config = config or RAGPipelineConfig()
        
        # Initialize components
        self.hybrid_retriever = None
        self.query_router = QueryRouter()
        self.reranker = None
        self.query_cache = {} if self.config.enable_caching else None
        
        self._initialize_components()
        
    def _initialize_components(self):
        """Initialize all pipeline components."""
        logger.info("Initializing RAG pipeline components...")
        
        try:
            # Initialize hybrid retriever
            logger.info("Loading hybrid retriever...")
            self.hybrid_retriever = create_hybrid_retriever_from_vector_db(
                str(self.vector_db_path),
                dense_weight=self.config.dense_weight,
                sparse_weight=self.config.sparse_weight
            )
            logger.info("✅ Hybrid retriever loaded")
            
            # Initialize reranker
            if self.config.use_reranking:
                logger.info("Initializing reranker...")
                self.reranker = create_reranker(use_transformer=True)
                logger.info("✅ Reranker initialized")
            
            logger.info("🎯 RAG pipeline initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise
    
    def search(
        self,
        query: str,
        metadata_filter: Optional[AdvancedMetadataFilter] = None,
        override_k: Optional[int] = None
    ) -> List[RAGResult]:
        """
        Execute advanced RAG search pipeline.
        
        Args:
            query: Search query
            metadata_filter: Optional metadata filtering
            override_k: Override for final number of results
            
        Returns:
            List of RAG results with full scoring breakdown
        """
        start_time = time.time()
        
        # Check cache
        if self.query_cache is not None:
            cache_key = self._get_cache_key(query, metadata_filter, override_k)
            if cache_key in self.query_cache:
                cached_result, cache_time = self.query_cache[cache_key]
                if time.time() - cache_time < self.config.cache_ttl_seconds:
                    logger.info("📋 Returning cached results")
                    return cached_result
        
        final_k = override_k or self.config.final_k
        
        logger.info(f"🔍 Starting RAG search: '{query}'")
        
        # Step 1: Query Routing
        routing_decision = None
        if self.config.use_query_routing:
            routing_decision = self.query_router.route_query(query)
            logger.info(f"🧭 Query routed to {routing_decision.primary_tier} "
                       f"(confidence: {routing_decision.confidence:.2f})")
        
        # Step 2: Hybrid Retrieval
        logger.info("🔄 Executing hybrid retrieval...")
        retrieval_results = self.hybrid_retriever.search(
            query=query,
            k=self.config.hybrid_k
        )
        logger.info(f"📊 Retrieved {len(retrieval_results)} initial results")
        
        # Step 3: Apply Metadata Filtering
        if metadata_filter is not None:
            logger.info("🔍 Applying metadata filters...")
            # Convert hybrid results to dict format for filtering
            filter_input = [self._hybrid_result_to_dict(result) for result in retrieval_results]
            filtered_dicts = metadata_filter.apply(filter_input)
            # Convert back to hybrid results
            retrieval_results = [
                result for result in retrieval_results
                if result.document_id in [d['document_id'] for d in filtered_dicts]
            ]
            logger.info(f"🔍 Filtered to {len(retrieval_results)} results")
        
        # Step 4: Reranking
        if self.config.use_reranking and self.reranker is not None:
            logger.info("🔄 Reranking results...")
            # Limit to top results for reranking efficiency
            rerank_candidates = retrieval_results[:self.config.rerank_top_k]
            
            # Convert to dict format for reranker
            rerank_input = [self._hybrid_result_to_dict(result) for result in rerank_candidates]
            reranked_results = self.reranker.rerank(
                query=query,
                results=rerank_input,
                alpha=self.config.rerank_alpha
            )
            
            # Combine reranked and non-reranked results
            reranked_ids = {r.document_id for r in reranked_results}
            non_reranked = [
                result for result in retrieval_results[self.config.rerank_top_k:]
                if result.document_id not in reranked_ids
            ]
            
            logger.info(f"🔄 Reranked {len(reranked_results)} results")
        else:
            # Convert hybrid results to rerank format without actual reranking
            reranked_results = [
                self._hybrid_to_rerank_result(result, rank)
                for rank, result in enumerate(retrieval_results[:self.config.rerank_top_k])
            ]
            non_reranked = retrieval_results[self.config.rerank_top_k:]
        
        # Step 5: Final Scoring and Ranking
        final_results = self._create_final_results(
            reranked_results,
            non_reranked,
            routing_decision,
            query,
            final_k,
            start_time
        )
        
        # Apply final score threshold
        if self.config.min_score_threshold > 0:
            final_results = [
                result for result in final_results
                if result.final_score >= self.config.min_score_threshold
            ]
        
        total_time = (time.time() - start_time) * 1000
        logger.info(f"✅ RAG search completed in {total_time:.1f}ms, returning {len(final_results)} results")
        
        # Cache results
        if self.query_cache is not None:
            self.query_cache[cache_key] = (final_results, time.time())
        
        return final_results
    
    def _hybrid_result_to_dict(self, result) -> Dict[str, Any]:
        """Convert hybrid retrieval result to dict format."""
        return {
            'document_id': result.document_id,
            'chunk_id': result.chunk_id,
            'text': result.text,
            'score': result.combined_score,
            'combined_score': result.combined_score,
            'dense_score': result.dense_score,
            'sparse_score': result.sparse_score,
            'metadata': result.metadata,
            'tier': result.tier,
            'rank_dense': result.rank_dense,
            'rank_sparse': result.rank_sparse
        }
    
    def _hybrid_to_rerank_result(self, hybrid_result, rank):
        """Convert hybrid result to rerank result format."""
        from .reranker import RerankResult
        
        return RerankResult(
            document_id=hybrid_result.document_id,
            chunk_id=hybrid_result.chunk_id,
            text=hybrid_result.text,
            original_score=hybrid_result.combined_score,
            rerank_score=hybrid_result.combined_score,  # No actual reranking
            final_score=hybrid_result.combined_score,
            metadata=hybrid_result.metadata,
            original_rank=rank,
            final_rank=rank,
            tier=hybrid_result.tier
        )
    
    def _create_final_results(
        self,
        reranked_results,
        non_reranked_results,
        routing_decision,
        query,
        final_k,
        start_time
    ) -> List[RAGResult]:
        """Create final RAG results."""
        
        final_results = []
        processing_time = (time.time() - start_time) * 1000
        
        # Add reranked results
        for rank, result in enumerate(reranked_results[:final_k]):
            rag_result = RAGResult(
                document_id=result.document_id,
                chunk_id=result.chunk_id,
                text=result.text,
                final_score=result.final_score,
                tier=result.tier,
                metadata=result.metadata,
                dense_score=getattr(result, 'dense_score', 0.0) or result.metadata.get('dense_score', 0.0),
                sparse_score=getattr(result, 'sparse_score', 0.0) or result.metadata.get('sparse_score', 0.0),
                combined_score=result.original_score,
                rerank_score=result.rerank_score,
                original_rank=result.original_rank,
                final_rank=rank,
                routing_decision=routing_decision,
                processing_time_ms=processing_time
            )
            final_results.append(rag_result)
        
        # Add non-reranked results if needed
        remaining_slots = final_k - len(final_results)
        if remaining_slots > 0:
            for i, result in enumerate(non_reranked_results[:remaining_slots]):
                rank = len(final_results)
                rag_result = RAGResult(
                    document_id=result.document_id,
                    chunk_id=result.chunk_id,
                    text=result.text,
                    final_score=result.combined_score,
                    tier=result.tier,
                    metadata=result.metadata,
                    dense_score=result.dense_score,
                    sparse_score=result.sparse_score,
                    combined_score=result.combined_score,
                    rerank_score=result.combined_score,  # No reranking applied
                    original_rank=self.config.rerank_top_k + i,
                    final_rank=rank,
                    routing_decision=routing_decision,
                    processing_time_ms=processing_time
                )
                final_results.append(rag_result)
        
        return final_results
    
    def _get_cache_key(
        self,
        query: str,
        metadata_filter: Optional[AdvancedMetadataFilter],
        override_k: Optional[int]
    ) -> str:
        """Generate cache key for query."""
        key_parts = [query]
        
        if metadata_filter is not None:
            key_parts.append(str(hash(str(metadata_filter))))
        
        if override_k is not None:
            key_parts.append(str(override_k))
        
        return "|".join(key_parts)
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        stats = {
            'config': {
                'dense_weight': self.config.dense_weight,
                'sparse_weight': self.config.sparse_weight,
                'use_query_routing': self.config.use_query_routing,
                'use_reranking': self.config.use_reranking,
                'final_k': self.config.final_k
            },
            'components': {
                'hybrid_retriever': self.hybrid_retriever is not None,
                'query_router': True,
                'reranker': self.reranker is not None
            }
        }
        
        if self.query_cache is not None:
            stats['cache'] = {
                'enabled': True,
                'size': len(self.query_cache),
                'ttl_seconds': self.config.cache_ttl_seconds
            }
        
        return stats
    
    def clear_cache(self):
        """Clear query cache."""
        if self.query_cache is not None:
            self.query_cache.clear()
            logger.info("🗑️ Query cache cleared")

def create_rag_pipeline(
    vector_db_path: str,
    dense_weight: float = 0.7,
    sparse_weight: float = 0.3,
    use_reranking: bool = True,
    final_k: int = 10
) -> AdvancedRAGPipeline:
    """
    Create RAG pipeline with common configuration.
    
    Args:
        vector_db_path: Path to vector database
        dense_weight: Weight for dense retrieval
        sparse_weight: Weight for sparse retrieval
        use_reranking: Whether to use reranking
        final_k: Number of final results
        
    Returns:
        Configured RAG pipeline
    """
    config = RAGPipelineConfig(
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        use_reranking=use_reranking,
        final_k=final_k
    )
    
    return AdvancedRAGPipeline(vector_db_path, config)

def test_rag_pipeline():
    """Test RAG pipeline functionality."""
    
    print("🎯 RAG PIPELINE TEST")
    print("=" * 50)
    
    # Test configuration
    vector_db_path = "data/vector_db_legal"
    test_queries = [
        "constitutional privacy rights Fourth Amendment",
        "employment discrimination workplace harassment",
        "contract breach remedies damages",
        "Supreme Court precedent constitutional challenge"
    ]
    
    try:
        # Create pipeline
        pipeline = create_rag_pipeline(
            vector_db_path=vector_db_path,
            use_reranking=True,
            final_k=5
        )
        
        print("✅ Pipeline initialized successfully")
        print(f"📊 Pipeline stats: {pipeline.get_pipeline_stats()}")
        
        # Test queries
        for query in test_queries:
            print(f"\n🔍 Testing query: '{query}'")
            
            start_time = time.time()
            results = pipeline.search(query)
            search_time = (time.time() - start_time) * 1000
            
            print(f"⏱️ Search completed in {search_time:.1f}ms")
            print(f"📊 Results: {len(results)}")
            
            # Show top 3 results
            for i, result in enumerate(results[:3]):
                print(f"\n{i+1}. Doc: {result.document_id}")
                print(f"   Final Score: {result.final_score:.3f}")
                print(f"   Dense: {result.dense_score:.3f} | Sparse: {result.sparse_score:.3f}")
                print(f"   Rerank: {result.rerank_score:.3f}")
                print(f"   Tier: {result.tier}")
                print(f"   Text: {result.text[:100]}...")
                
                if result.routing_decision:
                    print(f"   Routing: {result.routing_decision.primary_tier} "
                          f"(confidence: {result.routing_decision.confidence:.2f})")
    
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        logger.exception("Pipeline test error")

if __name__ == "__main__":
    test_rag_pipeline()
