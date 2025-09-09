#!/usr/bin/env python3
"""
Legal Vector Database Validation Script

Tests semantic search quality, retrieval relevance, and performance benchmarks
on the production legal document vector database.
"""

import logging
import time
import json
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
from datetime import datetime

# Import our vector database
from demo_minimal_vector_db import MinimalTieredDB

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LegalVectorDBValidator:
    """Comprehensive validation suite for legal vector database."""
    
    def __init__(self, db_path: str):
        """Initialize validator with database path."""
        self.db_path = Path(db_path)
        self.db = None
        self.validation_results = {}
        
    def load_database(self) -> bool:
        """Load the vector database."""
        try:
            logger.info(f"Loading vector database from {self.db_path}")
            self.db = MinimalTieredDB(base_path=str(self.db_path), max_features=10000)
            self.db.load_all_tiers()
            
            # Get database stats
            stats = self.db.get_stats()
            logger.info(f"✅ Database loaded successfully")
            logger.info(f"📊 Database stats: {stats}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load database: {e}")
            return False
    
    def run_validation_queries(self) -> Dict[str, Any]:
        """Run the specified validation queries."""
        validation_queries = [
            "employment discrimination cases",
            "contract breach remedies", 
            "First Amendment free speech",
            "patent infringement damages"
        ]
        
        logger.info("🔍 Running validation queries...")
        query_results = {}
        
        for query in validation_queries:
            logger.info(f"\n📋 Testing query: '{query}'")
            
            # Test different top-k values
            for top_k in [3, 5, 10]:
                start_time = time.time()
                results = self.db.search(query, k=top_k)
                search_time = time.time() - start_time
                
                query_key = f"{query}_top{top_k}"
                query_results[query_key] = {
                    'query': query,
                    'top_k': top_k,
                    'search_time_ms': search_time * 1000,
                    'results': results,
                    'num_results': len(results)
                }
                
                logger.info(f"  Top-{top_k}: {len(results)} results in {search_time*1000:.1f}ms")
                
                # Show top 3 results for readability
                for i, result in enumerate(results[:3], 1):
                    score = result.get('score', 0)
                    tier = result.get('tier', 'unknown')
                    court = result.get('court', 'Unknown')
                    title = result.get('title', 'No title')[:100]
                    
                    logger.info(f"    {i}. Score: {score:.3f} | Tier: {tier} | Court: {court}")
                    logger.info(f"       Title: {title}...")
        
        return query_results
    
    def benchmark_performance(self) -> Dict[str, Any]:
        """Benchmark search performance across different scenarios."""
        logger.info("\n🚀 Running performance benchmarks...")
        
        # Test queries of varying complexity
        benchmark_queries = [
            "law",  # Single word
            "constitutional law",  # Two words
            "employment discrimination workplace harassment",  # Multiple concepts
            "First Amendment free speech constitutional rights Supreme Court precedent",  # Complex query
            "contract breach remedies damages specific performance liquidated damages",  # Legal terminology
        ]
        
        benchmark_results = {}
        
        for query in benchmark_queries:
            logger.info(f"\n⏱️  Benchmarking: '{query}'")
            
            # Run multiple iterations for timing accuracy
            times = []
            for _ in range(5):
                start_time = time.time()
                results = self.db.search(query, k=10)
                search_time = time.time() - start_time
                times.append(search_time)
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            benchmark_results[query] = {
                'avg_time_ms': avg_time * 1000,
                'std_time_ms': std_time * 1000,
                'min_time_ms': min(times) * 1000,
                'max_time_ms': max(times) * 1000,
                'num_results': len(results),
                'query_length': len(query.split())
            }
            
            logger.info(f"  Avg: {avg_time*1000:.1f}ms ± {std_time*1000:.1f}ms")
            logger.info(f"  Range: {min(times)*1000:.1f}ms - {max(times)*1000:.1f}ms")
        
        return benchmark_results
    
    def analyze_similarity_scores(self, query_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze similarity score distributions and suggest thresholds."""
        logger.info("\n📈 Analyzing similarity scores...")
        
        all_scores = []
        score_by_query = {}
        
        for query_key, data in query_results.items():
            if 'top5' in query_key:  # Analyze top-5 results
                query = data['query']
                scores = [r.get('score', 0) for r in data['results']]
                all_scores.extend(scores)
                score_by_query[query] = scores
        
        # Calculate statistics
        score_stats = {
            'mean': np.mean(all_scores),
            'median': np.median(all_scores),
            'std': np.std(all_scores),
            'min': np.min(all_scores),
            'max': np.max(all_scores),
            'percentiles': {
                '25th': np.percentile(all_scores, 25),
                '75th': np.percentile(all_scores, 75),
                '90th': np.percentile(all_scores, 90),
                '95th': np.percentile(all_scores, 95)
            }
        }
        
        # Suggest similarity thresholds
        suggested_thresholds = {
            'high_confidence': score_stats['percentiles']['90th'],
            'medium_confidence': score_stats['percentiles']['75th'],
            'low_confidence': score_stats['percentiles']['25th']
        }
        
        logger.info(f"📊 Score Statistics:")
        logger.info(f"  Mean: {score_stats['mean']:.3f}")
        logger.info(f"  Median: {score_stats['median']:.3f}")
        logger.info(f"  Range: {score_stats['min']:.3f} - {score_stats['max']:.3f}")
        logger.info(f"  90th percentile: {score_stats['percentiles']['90th']:.3f}")
        
        logger.info(f"\n🎯 Suggested Similarity Thresholds:")
        logger.info(f"  High confidence: ≥ {suggested_thresholds['high_confidence']:.3f}")
        logger.info(f"  Medium confidence: ≥ {suggested_thresholds['medium_confidence']:.3f}")
        logger.info(f"  Low confidence: ≥ {suggested_thresholds['low_confidence']:.3f}")
        
        return {
            'score_stats': score_stats,
            'suggested_thresholds': suggested_thresholds,
            'score_by_query': score_by_query
        }
    
    def validate_retrieval_quality(self, query_results: Dict[str, Any]) -> Dict[str, Any]:
        """Validate retrieval quality through various metrics."""
        logger.info("\n🔎 Validating retrieval quality...")
        
        quality_metrics = {}
        
        for query_key, data in query_results.items():
            if 'top10' in query_key:  # Analyze top-10 results for quality
                query = data['query']
                results = data['results']
                
                # Calculate quality metrics
                scores = [r.get('score', 0) for r in results]
                
                quality_metrics[query] = {
                    'result_count': len(results),
                    'score_range': max(scores) - min(scores) if scores else 0,
                    'score_consistency': np.std(scores) if scores else 0,
                    'top_score': max(scores) if scores else 0,
                    'avg_score': np.mean(scores) if scores else 0,
                    'has_high_confidence': any(s >= 0.4 for s in scores),  # Arbitrary threshold
                    'tier_distribution': self._analyze_tier_distribution(results)
                }
        
        # Overall quality assessment
        overall_quality = {
            'total_queries': len(quality_metrics),
            'avg_top_score': np.mean([m['top_score'] for m in quality_metrics.values()]),
            'queries_with_high_confidence': sum(1 for m in quality_metrics.values() if m['has_high_confidence']),
        }
        
        logger.info(f"📋 Quality Assessment:")
        logger.info(f"  Queries tested: {overall_quality['total_queries']}")
        logger.info(f"  Average top score: {overall_quality['avg_top_score']:.3f}")
        logger.info(f"  Queries with high confidence results: {overall_quality['queries_with_high_confidence']}/{overall_quality['total_queries']}")
        
        return {
            'per_query_metrics': quality_metrics,
            'overall_quality': overall_quality
        }
    
    def _analyze_tier_distribution(self, results: List[Dict]) -> Dict[str, int]:
        """Analyze tier distribution in search results."""
        tier_counts = {}
        for result in results:
            tier = result.get('tier', 'unknown')
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        return tier_counts
    
    def run_comprehensive_validation(self) -> Dict[str, Any]:
        """Run the complete validation suite."""
        logger.info("🎯 Starting comprehensive legal vector database validation")
        logger.info("=" * 80)
        
        start_time = time.time()
        
        # Load database
        if not self.load_database():
            return {'error': 'Failed to load database'}
        
        # Run all validation tests
        try:
            # 1. Validation queries
            query_results = self.run_validation_queries()
            
            # 2. Performance benchmarks
            benchmark_results = self.benchmark_performance()
            
            # 3. Similarity analysis
            similarity_analysis = self.analyze_similarity_scores(query_results)
            
            # 4. Quality validation
            quality_validation = self.validate_retrieval_quality(query_results)
            
            total_time = time.time() - start_time
            
            # Compile final results
            final_results = {
                'timestamp': datetime.now().isoformat(),
                'database_path': str(self.db_path),
                'database_stats': self.db.get_stats(),
                'validation_time_seconds': total_time,
                'query_results': query_results,
                'benchmark_results': benchmark_results,
                'similarity_analysis': similarity_analysis,
                'quality_validation': quality_validation
            }
            
            logger.info(f"\n🎉 Validation completed in {total_time:.1f} seconds")
            logger.info("=" * 80)
            
            return final_results
            
        except Exception as e:
            logger.error(f"❌ Validation failed: {e}")
            return {'error': str(e)}
    
    def save_results(self, results: Dict[str, Any], output_file: str = None):
        """Save validation results to JSON file."""
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"validation_results_{timestamp}.json"
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        def clean_for_json(data):
            if isinstance(data, dict):
                return {k: clean_for_json(v) for k, v in data.items()}
            elif isinstance(data, list):
                return [clean_for_json(item) for item in data]
            else:
                return convert_numpy(data)
        
        clean_results = clean_for_json(results)
        
        with open(output_file, 'w') as f:
            json.dump(clean_results, f, indent=2)
        
        logger.info(f"💾 Results saved to {output_file}")
        return output_file

def main():
    """Main execution function."""
    # Database path
    db_path = "data/vector_db_legal"
    
    # Create validator
    validator = LegalVectorDBValidator(db_path)
    
    # Run comprehensive validation
    results = validator.run_comprehensive_validation()
    
    if 'error' not in results:
        # Save results
        output_file = validator.save_results(results)
        
        # Print summary
        print("\n" + "="*80)
        print("🎯 LEGAL VECTOR DATABASE VALIDATION SUMMARY")
        print("="*80)
        
        db_stats = results.get('database_stats', {})
        print(f"📊 Database: {db_stats.get('total_vectors', 'Unknown')} vectors")
        print(f"⏱️  Validation time: {results.get('validation_time_seconds', 0):.1f} seconds")
        
        # Query performance summary
        benchmark_results = results.get('benchmark_results', {})
        if benchmark_results:
            avg_times = [b.get('avg_time_ms', 0) for b in benchmark_results.values()]
            print(f"🚀 Average search time: {np.mean(avg_times):.1f}ms")
        
        # Similarity thresholds
        similarity_analysis = results.get('similarity_analysis', {})
        thresholds = similarity_analysis.get('suggested_thresholds', {})
        if thresholds:
            print(f"🎯 Recommended similarity thresholds:")
            print(f"   High confidence: ≥ {thresholds.get('high_confidence', 0):.3f}")
            print(f"   Medium confidence: ≥ {thresholds.get('medium_confidence', 0):.3f}")
        
        # Quality metrics
        quality_validation = results.get('quality_validation', {})
        overall_quality = quality_validation.get('overall_quality', {})
        if overall_quality:
            print(f"✅ Quality: {overall_quality.get('queries_with_high_confidence', 0)}/{overall_quality.get('total_queries', 0)} queries with high confidence")
        
        print(f"💾 Detailed results: {output_file}")
        print("="*80)
    
    else:
        print(f"❌ Validation failed: {results['error']}")

if __name__ == "__main__":
    main()
