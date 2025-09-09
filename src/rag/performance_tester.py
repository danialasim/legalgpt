#!/usr/bin/env python3
"""
Retrieval Chain Performance Testing Module

Comprehensive performance testing and evaluation of the complete 
legal RAG retrieval chain with advanced query processing.
"""

import logging
import time
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import json
import statistics
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import pandas as pd

# Import our RAG components
from .query_processor import LegalQueryProcessor, ProcessedQuery
from .query_expansion import LegalQueryExpander, ExpandedQuery
from .context_optimizer import ContextOptimizer, OptimizedContext
from .hybrid_retriever import HybridRetriever
from .query_router import QueryRouter
from .reranker import CrossEncoderReranker
from .metadata_filter import AdvancedMetadataFilter

logger = logging.getLogger(__name__)

class PerformanceMetric(Enum):
    """Performance metrics to track."""
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    ACCURACY = "accuracy"
    RECALL = "recall"
    PRECISION = "precision"
    RELEVANCE = "relevance"
    COVERAGE = "coverage"
    DIVERSITY = "diversity"

@dataclass
class QueryTestCase:
    """Individual query test case."""
    query: str
    expected_concepts: List[str]
    expected_citations: List[str]
    expected_query_type: str
    difficulty: str  # "easy", "medium", "hard"
    category: str

@dataclass
class PerformanceResult:
    """Results from a single query test."""
    query: str
    processing_time: float
    expansion_time: float
    retrieval_time: float
    optimization_time: float
    total_time: float
    
    # Query processing metrics
    query_type_accuracy: bool
    extracted_citations: int
    key_terms_count: int
    
    # Expansion metrics
    expanded_terms_count: int
    expansion_confidence: float
    
    # Retrieval metrics
    documents_retrieved: int
    retrieval_score: float
    
    # Optimization metrics
    final_segments: int
    final_tokens: int
    coverage_score: float
    diversity_score: float
    
    # Overall metrics
    success: bool
    error_message: Optional[str]

@dataclass
class BenchmarkResults:
    """Comprehensive benchmark results."""
    test_cases_run: int
    success_rate: float
    
    # Timing statistics
    avg_processing_time: float
    avg_expansion_time: float
    avg_retrieval_time: float
    avg_optimization_time: float
    avg_total_time: float
    
    # Performance statistics
    avg_accuracy: float
    avg_coverage: float
    avg_diversity: float
    
    # Detailed results
    individual_results: List[PerformanceResult]
    performance_by_category: Dict[str, Dict[str, float]]
    performance_by_difficulty: Dict[str, Dict[str, float]]

class RetrievalChainTester:
    """Comprehensive retrieval chain performance tester."""
    
    def __init__(self, vector_db_path: str = None):
        """Initialize the performance tester."""
        self.vector_db_path = vector_db_path or "data/vector_db_legal"
        
        # Initialize all components
        self._initialize_components()
        
        # Test cases for different legal domains
        self.test_cases = self._create_test_cases()
        
    def _initialize_components(self):
        """Initialize all RAG pipeline components."""
        logger.info("Initializing retrieval chain components...")
        
        try:
            self.query_processor = LegalQueryProcessor()
            self.query_expander = LegalQueryExpander()
            self.context_optimizer = ContextOptimizer(max_tokens=3000)
            
            # Initialize retrieval components with error handling
            try:
                self.hybrid_retriever = HybridRetriever(self.vector_db_path)
                self.query_router = QueryRouter(self.vector_db_path)
                self.reranker = CrossEncoderReranker()
                self.metadata_filter = AdvancedMetadataFilter()
                
                self.retrieval_available = True
                logger.info("✅ All retrieval components initialized successfully")
                
            except Exception as e:
                logger.warning(f"⚠️ Retrieval components not available: {e}")
                self.retrieval_available = False
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize components: {e}")
            raise
    
    def _create_test_cases(self) -> List[QueryTestCase]:
        """Create comprehensive test cases."""
        return [
            # Constitutional Law - Easy
            QueryTestCase(
                query="due process constitutional rights",
                expected_concepts=["due_process", "constitutional_rights"],
                expected_citations=[],
                expected_query_type="constitutional",
                difficulty="easy",
                category="constitutional"
            ),
            
            # Constitutional Law - Medium
            QueryTestCase(
                query="equal protection strict scrutiny fundamental rights",
                expected_concepts=["equal_protection", "strict_scrutiny", "fundamental_rights"],
                expected_citations=[],
                expected_query_type="constitutional",
                difficulty="medium",
                category="constitutional"
            ),
            
            # Constitutional Law - Hard
            QueryTestCase(
                query="substantive due process liberty interest in Obergefell v. Hodges 576 U.S. 644",
                expected_concepts=["substantive_due_process", "liberty_interest"],
                expected_citations=["576 U.S. 644"],
                expected_query_type="constitutional",
                difficulty="hard",
                category="constitutional"
            ),
            
            # Contract Law - Easy
            QueryTestCase(
                query="breach of contract damages",
                expected_concepts=["breach", "contract", "damages"],
                expected_citations=[],
                expected_query_type="contractual",
                difficulty="easy",
                category="contract"
            ),
            
            # Contract Law - Medium
            QueryTestCase(
                query="specific performance remedy contract formation consideration",
                expected_concepts=["specific_performance", "consideration", "formation"],
                expected_citations=[],
                expected_query_type="contractual",
                difficulty="medium",
                category="contract"
            ),
            
            # Tort Law - Easy
            QueryTestCase(
                query="negligence duty of care breach",
                expected_concepts=["negligence", "duty_of_care", "breach"],
                expected_citations=[],
                expected_query_type="case_law",
                difficulty="easy",
                category="tort"
            ),
            
            # Civil Procedure - Easy
            QueryTestCase(
                query="summary judgment motion to dismiss",
                expected_concepts=["summary_judgment", "motion_to_dismiss"],
                expected_citations=[],
                expected_query_type="procedural",
                difficulty="easy",
                category="procedure"
            ),
            
            # Civil Procedure - Medium
            QueryTestCase(
                query="Federal Rules Civil Procedure Rule 56 genuine issue material fact",
                expected_concepts=["summary_judgment", "genuine_issue_material_fact"],
                expected_citations=["Rule 56"],
                expected_query_type="procedural",
                difficulty="medium",
                category="procedure"
            ),
            
            # Criminal Law - Easy
            QueryTestCase(
                query="Miranda rights criminal procedure",
                expected_concepts=["miranda_rights", "criminal_procedure"],
                expected_citations=[],
                expected_query_type="criminal",
                difficulty="easy",
                category="criminal"
            ),
            
            # Criminal Law - Medium
            QueryTestCase(
                query="Fourth Amendment search and seizure warrant requirement",
                expected_concepts=["fourth_amendment", "search_and_seizure", "warrant"],
                expected_citations=[],
                expected_query_type="criminal",
                difficulty="medium",
                category="criminal"
            ),
            
            # Complex Multi-Domain
            QueryTestCase(
                query="constitutional due process in civil summary judgment proceedings under Federal Rule 56",
                expected_concepts=["due_process", "summary_judgment", "constitutional"],
                expected_citations=["Rule 56"],
                expected_query_type="constitutional",
                difficulty="hard",
                category="multi_domain"
            ),
        ]
    
    async def run_comprehensive_benchmark(
        self,
        test_cases: Optional[List[QueryTestCase]] = None,
        include_retrieval: bool = None
    ) -> BenchmarkResults:
        """
        Run comprehensive benchmark on retrieval chain.
        
        Args:
            test_cases: Specific test cases to run (defaults to all)
            include_retrieval: Whether to include retrieval testing
            
        Returns:
            BenchmarkResults with detailed performance metrics
        """
        if test_cases is None:
            test_cases = self.test_cases
            
        if include_retrieval is None:
            include_retrieval = self.retrieval_available
            
        logger.info(f"🚀 Starting comprehensive benchmark with {len(test_cases)} test cases...")
        logger.info(f"📊 Retrieval testing: {'enabled' if include_retrieval else 'disabled'}")
        
        individual_results = []
        
        for i, test_case in enumerate(test_cases):
            logger.info(f"Running test case {i+1}/{len(test_cases)}: {test_case.query[:50]}...")
            
            try:
                result = await self._run_single_test(test_case, include_retrieval)
                individual_results.append(result)
                
            except Exception as e:
                logger.error(f"❌ Test case failed: {e}")
                # Create failed result
                failed_result = PerformanceResult(
                    query=test_case.query,
                    processing_time=0,
                    expansion_time=0,
                    retrieval_time=0,
                    optimization_time=0,
                    total_time=0,
                    query_type_accuracy=False,
                    extracted_citations=0,
                    key_terms_count=0,
                    expanded_terms_count=0,
                    expansion_confidence=0,
                    documents_retrieved=0,
                    retrieval_score=0,
                    final_segments=0,
                    final_tokens=0,
                    coverage_score=0,
                    diversity_score=0,
                    success=False,
                    error_message=str(e)
                )
                individual_results.append(failed_result)
        
        # Calculate benchmark statistics
        benchmark_results = self._calculate_benchmark_stats(individual_results, test_cases)
        
        logger.info("✅ Comprehensive benchmark completed!")
        self._print_benchmark_summary(benchmark_results)
        
        return benchmark_results
    
    async def _run_single_test(
        self, 
        test_case: QueryTestCase, 
        include_retrieval: bool
    ) -> PerformanceResult:
        """Run a single test case through the entire pipeline."""
        start_time = time.time()
        
        # 1. Query Processing
        processing_start = time.time()
        processed_query = self.query_processor.process_query(test_case.query)
        processing_time = time.time() - processing_start
        
        # 2. Query Expansion
        expansion_start = time.time()
        expanded_query = self.query_expander.expand_query(processed_query)
        expansion_time = time.time() - expansion_start
        
        # 3. Retrieval (if enabled)
        retrieval_time = 0
        documents_retrieved = 0
        retrieval_score = 0
        
        if include_retrieval:
            retrieval_start = time.time()
            try:
                # Route query to appropriate tier
                tier = self.query_router.route_query(expanded_query.primary_query)
                
                # Retrieve documents
                retrieved_docs = self.hybrid_retriever.retrieve_documents(
                    query=expanded_query.primary_query,
                    k=10,
                    tier=tier.recommended_tier
                )
                
                # Apply metadata filtering
                filtered_docs = self.metadata_filter.filter_documents(
                    retrieved_docs,
                    {"query_type": processed_query.query_type.value}
                )
                
                # Rerank results
                reranked_docs = self.reranker.rerank_documents(
                    expanded_query.primary_query,
                    filtered_docs[:5] if filtered_docs else []
                )
                
                documents_retrieved = len(reranked_docs)
                retrieval_score = sum(doc.get('score', 0) for doc in reranked_docs) / max(1, len(reranked_docs))
                
            except Exception as e:
                logger.warning(f"⚠️ Retrieval failed: {e}")
                reranked_docs = []
                
            retrieval_time = time.time() - retrieval_start
        else:
            # Create mock documents for optimization testing
            reranked_docs = self._create_mock_documents(test_case)
        
        # 4. Context Optimization
        optimization_start = time.time()
        optimized_context = self.context_optimizer.optimize_context(
            reranked_docs,
            expanded_query,
            strategy="balanced"
        )
        optimization_time = time.time() - optimization_start
        
        total_time = time.time() - start_time
        
        # Evaluate results
        query_type_accuracy = (processed_query.query_type.value == test_case.expected_query_type)
        
        return PerformanceResult(
            query=test_case.query,
            processing_time=processing_time,
            expansion_time=expansion_time,
            retrieval_time=retrieval_time,
            optimization_time=optimization_time,
            total_time=total_time,
            query_type_accuracy=query_type_accuracy,
            extracted_citations=len(processed_query.extracted_citations),
            key_terms_count=len(processed_query.key_terms),
            expanded_terms_count=len(expanded_query.expanded_terms),
            expansion_confidence=expanded_query.total_confidence,
            documents_retrieved=documents_retrieved,
            retrieval_score=retrieval_score,
            final_segments=len(optimized_context.segments),
            final_tokens=optimized_context.total_tokens,
            coverage_score=optimized_context.coverage_score,
            diversity_score=optimized_context.diversity_score,
            success=True,
            error_message=None
        )
    
    def _create_mock_documents(self, test_case: QueryTestCase) -> List[Dict[str, Any]]:
        """Create mock documents for testing when retrieval is not available."""
        mock_docs = []
        
        # Create documents based on test case category
        if test_case.category == "constitutional":
            mock_docs.append({
                'content': f'''Constitutional law principles regarding {' '.join(test_case.expected_concepts)}. 
                Due process guarantees fundamental fairness in legal proceedings. Equal protection ensures 
                equal treatment under the law. The Supreme Court applies strict scrutiny to fundamental rights.''',
                'metadata': {'category': 'constitutional', 'filename': 'constitutional_law.txt'},
                'score': 0.9
            })
        elif test_case.category == "contract":
            mock_docs.append({
                'content': f'''Contract law principles involving {' '.join(test_case.expected_concepts)}.
                Breach of contract occurs when a party fails to perform their obligations. Damages are the
                primary remedy for breach. Specific performance may be available for unique contracts.''',
                'metadata': {'category': 'contract', 'filename': 'contract_law.txt'},
                'score': 0.8
            })
        elif test_case.category == "procedure":
            mock_docs.append({
                'content': f'''Civil procedure rules regarding {' '.join(test_case.expected_concepts)}.
                Summary judgment is appropriate when there is no genuine issue of material fact.
                Federal Rule 56 governs summary judgment procedures.''',
                'metadata': {'category': 'procedure', 'filename': 'civil_procedure.txt'},
                'score': 0.85
            })
        
        return mock_docs
    
    def _calculate_benchmark_stats(
        self, 
        results: List[PerformanceResult], 
        test_cases: List[QueryTestCase]
    ) -> BenchmarkResults:
        """Calculate comprehensive benchmark statistics."""
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            return BenchmarkResults(
                test_cases_run=len(results),
                success_rate=0.0,
                avg_processing_time=0,
                avg_expansion_time=0,
                avg_retrieval_time=0,
                avg_optimization_time=0,
                avg_total_time=0,
                avg_accuracy=0,
                avg_coverage=0,
                avg_diversity=0,
                individual_results=results,
                performance_by_category={},
                performance_by_difficulty={}
            )
        
        # Calculate averages
        avg_processing_time = statistics.mean(r.processing_time for r in successful_results)
        avg_expansion_time = statistics.mean(r.expansion_time for r in successful_results)
        avg_retrieval_time = statistics.mean(r.retrieval_time for r in successful_results)
        avg_optimization_time = statistics.mean(r.optimization_time for r in successful_results)
        avg_total_time = statistics.mean(r.total_time for r in successful_results)
        
        avg_accuracy = statistics.mean(r.query_type_accuracy for r in successful_results)
        avg_coverage = statistics.mean(r.coverage_score for r in successful_results)
        avg_diversity = statistics.mean(r.diversity_score for r in successful_results)
        
        # Calculate performance by category and difficulty
        performance_by_category = self._calculate_category_performance(results, test_cases)
        performance_by_difficulty = self._calculate_difficulty_performance(results, test_cases)
        
        return BenchmarkResults(
            test_cases_run=len(results),
            success_rate=len(successful_results) / len(results),
            avg_processing_time=avg_processing_time,
            avg_expansion_time=avg_expansion_time,
            avg_retrieval_time=avg_retrieval_time,
            avg_optimization_time=avg_optimization_time,
            avg_total_time=avg_total_time,
            avg_accuracy=avg_accuracy,
            avg_coverage=avg_coverage,
            avg_diversity=avg_diversity,
            individual_results=results,
            performance_by_category=performance_by_category,
            performance_by_difficulty=performance_by_difficulty
        )
    
    def _calculate_category_performance(
        self,
        results: List[PerformanceResult],
        test_cases: List[QueryTestCase]
    ) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics by category."""
        category_results = defaultdict(list)
        
        for result, test_case in zip(results, test_cases):
            if result.success:
                category_results[test_case.category].append(result)
        
        category_performance = {}
        for category, cat_results in category_results.items():
            if cat_results:
                category_performance[category] = {
                    'avg_time': statistics.mean(r.total_time for r in cat_results),
                    'avg_accuracy': statistics.mean(r.query_type_accuracy for r in cat_results),
                    'avg_coverage': statistics.mean(r.coverage_score for r in cat_results),
                    'avg_diversity': statistics.mean(r.diversity_score for r in cat_results),
                    'success_rate': len(cat_results) / len([tc for tc in test_cases if tc.category == category])
                }
        
        return category_performance
    
    def _calculate_difficulty_performance(
        self,
        results: List[PerformanceResult],
        test_cases: List[QueryTestCase]
    ) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics by difficulty."""
        difficulty_results = defaultdict(list)
        
        for result, test_case in zip(results, test_cases):
            if result.success:
                difficulty_results[test_case.difficulty].append(result)
        
        difficulty_performance = {}
        for difficulty, diff_results in difficulty_results.items():
            if diff_results:
                difficulty_performance[difficulty] = {
                    'avg_time': statistics.mean(r.total_time for r in diff_results),
                    'avg_accuracy': statistics.mean(r.query_type_accuracy for r in diff_results),
                    'avg_coverage': statistics.mean(r.coverage_score for r in diff_results),
                    'avg_diversity': statistics.mean(r.diversity_score for r in diff_results),
                    'success_rate': len(diff_results) / len([tc for tc in test_cases if tc.difficulty == difficulty])
                }
        
        return difficulty_performance
    
    def _print_benchmark_summary(self, results: BenchmarkResults):
        """Print comprehensive benchmark summary."""
        print("\n" + "="*60)
        print("🎯 RETRIEVAL CHAIN PERFORMANCE BENCHMARK RESULTS")
        print("="*60)
        
        print(f"\n📊 OVERALL PERFORMANCE:")
        print(f"  Test Cases Run: {results.test_cases_run}")
        print(f"  Success Rate: {results.success_rate:.1%}")
        print(f"  Average Total Time: {results.avg_total_time:.3f}s")
        
        print(f"\n⏱️ TIMING BREAKDOWN:")
        print(f"  Query Processing: {results.avg_processing_time:.3f}s")
        print(f"  Query Expansion: {results.avg_expansion_time:.3f}s")
        print(f"  Document Retrieval: {results.avg_retrieval_time:.3f}s")
        print(f"  Context Optimization: {results.avg_optimization_time:.3f}s")
        
        print(f"\n🎯 QUALITY METRICS:")
        print(f"  Average Accuracy: {results.avg_accuracy:.1%}")
        print(f"  Average Coverage: {results.avg_coverage:.3f}")
        print(f"  Average Diversity: {results.avg_diversity:.3f}")
        
        if results.performance_by_category:
            print(f"\n📋 PERFORMANCE BY CATEGORY:")
            for category, metrics in results.performance_by_category.items():
                print(f"  {category.title()}:")
                print(f"    Success Rate: {metrics['success_rate']:.1%}")
                print(f"    Avg Time: {metrics['avg_time']:.3f}s")
                print(f"    Accuracy: {metrics['avg_accuracy']:.1%}")
        
        if results.performance_by_difficulty:
            print(f"\n🎚️ PERFORMANCE BY DIFFICULTY:")
            for difficulty, metrics in results.performance_by_difficulty.items():
                print(f"  {difficulty.title()}:")
                print(f"    Success Rate: {metrics['success_rate']:.1%}")
                print(f"    Avg Time: {metrics['avg_time']:.3f}s")
                print(f"    Accuracy: {metrics['avg_accuracy']:.1%}")
        
        print("\n" + "="*60)
    
    def save_results_to_json(self, results: BenchmarkResults, filename: str):
        """Save benchmark results to JSON file."""
        # Convert dataclass to dict with proper serialization
        results_dict = asdict(results)
        
        # Convert sets to lists for JSON serialization
        for result in results_dict['individual_results']:
            if 'concept_coverage' in result and isinstance(result['concept_coverage'], set):
                result['concept_coverage'] = list(result['concept_coverage'])
        
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        
        logger.info(f"💾 Results saved to {filename}")

def test_retrieval_chain_performance():
    """Test the retrieval chain performance."""
    print("🚀 Testing Retrieval Chain Performance...")
    print("=" * 50)
    
    # Initialize tester
    tester = RetrievalChainTester()
    
    # Create a small subset of test cases for quick testing
    quick_test_cases = [
        QueryTestCase(
            query="due process constitutional rights",
            expected_concepts=["due_process", "constitutional_rights"],
            expected_citations=[],
            expected_query_type="constitutional",
            difficulty="easy",
            category="constitutional"
        ),
        QueryTestCase(
            query="summary judgment motion standard",
            expected_concepts=["summary_judgment"],
            expected_citations=[],
            expected_query_type="procedural",
            difficulty="easy",
            category="procedure"
        ),
        QueryTestCase(
            query="contract breach damages remedy specific performance",
            expected_concepts=["breach", "damages", "specific_performance"],
            expected_citations=[],
            expected_query_type="contractual",
            difficulty="medium",
            category="contract"
        )
    ]
    
    # Run benchmark
    async def run_test():
        results = await tester.run_comprehensive_benchmark(
            test_cases=quick_test_cases,
            include_retrieval=False  # Use mock retrieval for testing
        )
        return results
    
    # Run the async test
    try:
        results = asyncio.run(run_test())
        
        # Save results
        tester.save_results_to_json(results, "benchmark_results_test.json")
        
        print("\n✅ Performance testing completed successfully!")
        
    except Exception as e:
        print(f"❌ Performance testing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_retrieval_chain_performance()
