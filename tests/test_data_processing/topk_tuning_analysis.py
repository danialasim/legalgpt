#!/usr/bin/env python3
"""
Top-K Parameter Tuning Analysis

Tests different top-k values to optimize retrieval performance.
"""

import time
from demo_minimal_vector_db import MinimalTieredDB

def analyze_topk_performance():
    """Analyze performance across different top-k values."""
    
    # Load database
    db = MinimalTieredDB(base_path="data/vector_db_legal", max_features=10000)
    db.load_all_tiers()
    
    test_query = "constitutional privacy rights Fourth Amendment"
    top_k_values = [1, 3, 5, 10, 20, 50]
    
    print("🎯 TOP-K PARAMETER TUNING ANALYSIS")
    print("=" * 60)
    print(f"Test Query: '{test_query}'")
    print("-" * 60)
    
    results_summary = []
    
    for k in top_k_values:
        # Run multiple iterations for accurate timing
        times = []
        for _ in range(3):
            start_time = time.time()
            results = db.search(test_query, k=k)
            search_time = time.time() - start_time
            times.append(search_time * 1000)  # Convert to ms
        
        avg_time = sum(times) / len(times)
        min_score = min([r['score'] for r in results]) if results else 0
        max_score = max([r['score'] for r in results]) if results else 0
        
        results_summary.append({
            'k': k,
            'avg_time_ms': avg_time,
            'num_results': len(results),
            'score_range': f"{max_score:.3f} - {min_score:.3f}",
            'score_drop': max_score - min_score if results else 0
        })
        
        print(f"k={k:2d}: {avg_time:5.1f}ms | {len(results):2d} results | "
              f"scores: {max_score:.3f}-{min_score:.3f} | "
              f"drop: {max_score - min_score:.3f}")
    
    print("-" * 60)
    print("📊 RECOMMENDATIONS:")
    
    # Find optimal k values
    best_k_speed = min(results_summary, key=lambda x: x['avg_time_ms'])
    best_k_quality = min([r for r in results_summary if r['k'] <= 10], 
                         key=lambda x: x['score_drop'])
    
    print(f"🚀 Fastest: k={best_k_speed['k']} ({best_k_speed['avg_time_ms']:.1f}ms)")
    print(f"🎯 Best Quality: k={best_k_quality['k']} (score drop: {best_k_quality['score_drop']:.3f})")
    print(f"⚖️  Balanced: k=5-10 recommended for most use cases")
    print(f"🔍 Discovery: k=20+ for comprehensive research")

if __name__ == "__main__":
    analyze_topk_performance()
