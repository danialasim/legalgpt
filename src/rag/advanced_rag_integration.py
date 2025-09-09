#!/usr/bin/env python3
"""
Advanced Legal Query Processing Integration Module

Complete integration of all advanced query processing components:
- Legal query preprocessing 
- Query expansion for legal terminology
- Context window optimization
- Performance testing and evaluation

This module provides the main interface for the enhanced RAG system.
"""

import logging
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import time
import json

# Import all our advanced query processing components
from .query_processor import LegalQueryProcessor, ProcessedQuery
from .query_expansion import LegalQueryExpander, ExpandedQuery
from .context_optimizer import ContextOptimizer, OptimizedContext
from .performance_tester import RetrievalChainTester, BenchmarkResults

# Import existing RAG components
from .hybrid_retriever import HybridRetriever
from .query_router import QueryRouter
from .reranker import CrossEncoderReranker
from .metadata_filter import AdvancedMetadataFilter

logger = logging.getLogger(__name__)

@dataclass
class EnhancedRAGResponse:
    """Complete response from enhanced RAG system."""
    # Original query and processing
    original_query: str
    processed_query: ProcessedQuery
    expanded_query: ExpandedQuery
    
    # Retrieval results
    retrieved_documents: List[Dict[str, Any]]
    filtered_documents: List[Dict[str, Any]]
    reranked_documents: List[Dict[str, Any]]
    
    # Optimized context
    optimized_context: OptimizedContext
    
    # Performance metrics
    total_time: float
    processing_time: float
    expansion_time: float
    retrieval_time: float
    optimization_time: float
    
    # Quality metrics
    confidence_score: float
    coverage_score: float
    relevance_score: float

class AdvancedLegalRAG:
    """
    Advanced Legal RAG system with enhanced query processing.
    
    Integrates all components for complete legal document retrieval with:
    - Legal query preprocessing and understanding
    - Domain-specific query expansion
    - Intelligent context optimization
    - Performance monitoring and evaluation
    """
    
    def __init__(self, vector_db_path: str = "data/vector_db_legal", enable_retrieval: bool = True):
        """
        Initialize the Advanced Legal RAG system.
        
        Args:
            vector_db_path: Path to vector database
            enable_retrieval: Whether to enable actual document retrieval
        """
        self.vector_db_path = vector_db_path
        self.enable_retrieval = enable_retrieval
        
        logger.info("🚀 Initializing Advanced Legal RAG System...")
        
        # Initialize core query processing components
        self.query_processor = LegalQueryProcessor()
        self.query_expander = LegalQueryExpander()
        self.context_optimizer = ContextOptimizer(max_tokens=4000)
        
        # Initialize retrieval components if enabled
        if enable_retrieval:
            self._initialize_retrieval_components()
        else:
            logger.info("📝 Running in mock mode (retrieval disabled)")
            self.retrieval_available = False
        
        # Initialize performance tester
        self.performance_tester = RetrievalChainTester(vector_db_path)
        
        logger.info("✅ Advanced Legal RAG System initialized successfully!")
    
    def _initialize_retrieval_components(self):
        """Initialize retrieval components with error handling."""
        try:
            self.hybrid_retriever = HybridRetriever(self.vector_db_path)
            self.query_router = QueryRouter()  # Fixed constructor call
            self.reranker = CrossEncoderReranker()
            self.metadata_filter = AdvancedMetadataFilter()
            
            self.retrieval_available = True
            logger.info("✅ Retrieval components initialized")
            
        except Exception as e:
            logger.warning(f"⚠️ Retrieval components not available: {e}")
            self.retrieval_available = False
    
    async def process_query(
        self,
        query: str,
        optimization_strategy: str = "balanced",
        max_documents: int = 10,
        include_debug: bool = False
    ) -> EnhancedRAGResponse:
        """
        Process a legal query through the complete enhanced RAG pipeline.
        
        Args:
            query: Legal query string
            optimization_strategy: Context optimization strategy
            max_documents: Maximum documents to retrieve
            include_debug: Include detailed debug information
            
        Returns:
            EnhancedRAGResponse with complete results
        """
        start_time = time.time()
        
        logger.info(f"🔍 Processing query: {query[:100]}...")
        
        # 1. Legal Query Processing
        processing_start = time.time()
        processed_query = self.query_processor.process_query(query)
        processing_time = time.time() - processing_start
        
        if include_debug:
            logger.info(f"📋 Query Type: {processed_query.query_type.value}")
            logger.info(f"🔑 Key Terms: {processed_query.key_terms}")
            logger.info(f"📖 Citations: {len(processed_query.extracted_citations)}")
        
        # 2. Query Expansion
        expansion_start = time.time()
        expanded_query = self.query_expander.expand_query(processed_query)
        expansion_time = time.time() - expansion_start
        
        if include_debug:
            logger.info(f"🔄 Expanded Terms: {len(expanded_query.expanded_terms)}")
            logger.info(f"📈 Expansion Confidence: {expanded_query.total_confidence:.2f}")
            logger.info(f"🎯 Primary Query: {expanded_query.primary_query[:100]}...")
        
        # 3. Document Retrieval
        retrieval_start = time.time()
        
        if self.retrieval_available:
            retrieved_docs, filtered_docs, reranked_docs = await self._retrieve_documents(
                expanded_query, max_documents, include_debug
            )
        else:
            # Use mock documents for testing
            retrieved_docs = self._create_mock_documents(processed_query)
            filtered_docs = retrieved_docs
            reranked_docs = retrieved_docs
        
        retrieval_time = time.time() - retrieval_start
        
        # 4. Context Optimization
        optimization_start = time.time()
        optimized_context = self.context_optimizer.optimize_context(
            reranked_docs,
            expanded_query,
            strategy=optimization_strategy
        )
        optimization_time = time.time() - optimization_start
        
        if include_debug:
            logger.info(f"📄 Final Segments: {len(optimized_context.segments)}")
            logger.info(f"🎯 Final Tokens: {optimized_context.total_tokens}")
            logger.info(f"📊 Coverage Score: {optimized_context.coverage_score:.3f}")
        
        total_time = time.time() - start_time
        
        # Calculate quality metrics
        confidence_score = expanded_query.total_confidence
        coverage_score = optimized_context.coverage_score
        relevance_score = optimized_context.total_relevance / max(1, len(optimized_context.segments))
        
        logger.info(f"✅ Query processed in {total_time:.3f}s")
        
        return EnhancedRAGResponse(
            original_query=query,
            processed_query=processed_query,
            expanded_query=expanded_query,
            retrieved_documents=retrieved_docs,
            filtered_documents=filtered_docs,
            reranked_documents=reranked_docs,
            optimized_context=optimized_context,
            total_time=total_time,
            processing_time=processing_time,
            expansion_time=expansion_time,
            retrieval_time=retrieval_time,
            optimization_time=optimization_time,
            confidence_score=confidence_score,
            coverage_score=coverage_score,
            relevance_score=relevance_score
        )
    
    async def _retrieve_documents(
        self,
        expanded_query: ExpandedQuery,
        max_documents: int,
        include_debug: bool
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Retrieve and process documents through the pipeline."""
        
        # Route query to appropriate tier
        tier = self.query_router.route_query(expanded_query.primary_query)
        
        if include_debug:
            logger.info(f"📍 Routed to tier: {tier.primary_tier}")
        
        # Retrieve documents using hybrid retrieval
        retrieved_docs = self.hybrid_retriever.search(
            query=expanded_query.primary_query,
            k=max_documents * 2  # Retrieve more for filtering
        )
        
        # Apply metadata filtering
        filter_criteria = {
            "query_type": expanded_query.processed_query.query_type.value,
            "legal_concepts": expanded_query.processed_query.legal_entities
        }
        
        filtered_docs = self.metadata_filter.filter_documents(
            retrieved_docs, filter_criteria
        )
        
        # Rerank filtered documents
        reranked_docs = self.reranker.rerank_documents(
            expanded_query.primary_query,
            filtered_docs[:max_documents]
        )
        
        return retrieved_docs, filtered_docs, reranked_docs
    
    def _create_mock_documents(self, processed_query: ProcessedQuery) -> List[Dict[str, Any]]:
        """Create mock documents when retrieval is not available."""
        mock_content_map = {
            "constitutional": "Constitutional law governs fundamental rights and government powers. Due process and equal protection are core principles.",
            "statutory": "Statutory interpretation involves analyzing legislative text and intent. Courts apply various canons of construction.",
            "case_law": "Case law establishes precedent through judicial decisions. The doctrine of stare decisis ensures consistency.",
            "procedural": "Civil procedure rules govern court processes. Summary judgment and discovery are key mechanisms.",
            "contractual": "Contract law governs agreements between parties. Formation requires offer, acceptance, and consideration.",
            "criminal": "Criminal law defines offenses and penalties. Constitutional protections safeguard defendant rights."
        }
        
        query_type = processed_query.query_type.value
        content = mock_content_map.get(query_type, "Legal document content related to the query.")
        
        return [{
            'content': content,
            'metadata': {
                'category': query_type,
                'filename': f'{query_type}_document.txt',
                'relevance': 0.85
            },
            'score': 0.85
        }]
    
    async def run_performance_benchmark(
        self,
        test_cases: Optional[List] = None,
        save_results: bool = True
    ) -> BenchmarkResults:
        """
        Run comprehensive performance benchmark.
        
        Args:
            test_cases: Custom test cases (uses defaults if None)
            save_results: Whether to save results to file
            
        Returns:
            BenchmarkResults with detailed performance metrics
        """
        logger.info("🎯 Running performance benchmark...")
        
        results = await self.performance_tester.run_comprehensive_benchmark(
            test_cases=test_cases,
            include_retrieval=self.retrieval_available
        )
        
        if save_results:
            timestamp = int(time.time())
            filename = f"advanced_rag_benchmark_{timestamp}.json"
            self.performance_tester.save_results_to_json(results, filename)
        
        return results
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        return {
            "system_name": "Advanced Legal RAG",
            "version": "1.0.0",
            "components": {
                "query_processor": "✅ Active",
                "query_expander": "✅ Active", 
                "context_optimizer": "✅ Active",
                "hybrid_retriever": "✅ Active" if self.retrieval_available else "⚠️ Mock Mode",
                "query_router": "✅ Active" if self.retrieval_available else "⚠️ Mock Mode",
                "reranker": "✅ Active" if self.retrieval_available else "⚠️ Mock Mode",
                "metadata_filter": "✅ Active" if self.retrieval_available else "⚠️ Mock Mode",
                "performance_tester": "✅ Active"
            },
            "configuration": {
                "vector_db_path": self.vector_db_path,
                "max_context_tokens": self.context_optimizer.max_tokens,
                "retrieval_enabled": self.retrieval_available
            }
        }
    
    def print_system_status(self):
        """Print formatted system status."""
        status = self.get_system_status()
        
        print("\n" + "="*60)
        print(f"🤖 {status['system_name']} v{status['version']}")
        print("="*60)
        
        print(f"\n📦 COMPONENTS:")
        for component, status_text in status['components'].items():
            print(f"  {component}: {status_text}")
        
        print(f"\n⚙️ CONFIGURATION:")
        for key, value in status['configuration'].items():
            print(f"  {key}: {value}")
        
        print("\n" + "="*60)

async def demo_advanced_legal_rag():
    """Demonstrate the Advanced Legal RAG system."""
    print("🚀 Advanced Legal RAG System Demo")
    print("="*50)
    
    # Initialize system
    rag_system = AdvancedLegalRAG(enable_retrieval=False)  # Use mock mode for demo
    
    # Print system status
    rag_system.print_system_status()
    
    # Demo queries
    demo_queries = [
        "due process constitutional rights in criminal proceedings",
        "summary judgment standard Federal Rule 56",
        "contract breach damages specific performance remedy",
        "strict scrutiny equal protection analysis",
        "Fourth Amendment search and seizure warrant requirement"
    ]
    
    print(f"\n🔍 Processing {len(demo_queries)} demo queries...")
    
    for i, query in enumerate(demo_queries, 1):
        print(f"\n--- Query {i}/{len(demo_queries)} ---")
        print(f"Query: {query}")
        
        # Process query
        response = await rag_system.process_query(
            query, 
            optimization_strategy="balanced",
            include_debug=True
        )
        
        print(f"✅ Processed in {response.total_time:.3f}s")
        print(f"📊 Confidence: {response.confidence_score:.2f}")
        print(f"🎯 Coverage: {response.coverage_score:.3f}")
        print(f"📄 Final Context: {response.optimized_context.total_tokens} tokens")
    
    # Run performance benchmark
    print(f"\n🎯 Running performance benchmark...")
    benchmark_results = await rag_system.run_performance_benchmark(
        save_results=False
    )
    
    print(f"\n✅ Advanced Legal RAG Demo completed!")
    print(f"System achieved {benchmark_results.success_rate:.1%} success rate")
    print(f"Average query time: {benchmark_results.avg_total_time:.3f}s")

if __name__ == "__main__":
    asyncio.run(demo_advanced_legal_rag())
