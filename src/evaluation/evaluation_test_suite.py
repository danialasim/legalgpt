#!/usr/bin/env python3
"""
Comprehensive Evaluation Test Suite for Legal RAG System

This script demonstrates all the requested evaluation metrics:
- nDCG@10 (Normalized Discounted Cumulative Gain at 10)
- Recall@k for various k values
- Citation accuracy across both tiers  
- Relevance scoring for legal domains
- Query type performance analysis (case law vs. concepts)
"""

import asyncio
import logging
from pathlib import Path
import sys

# Add project root to path
sys.path.append('/Users/danialasim/work/Projects/legalgpt')

from src.evaluation.retrieval_evaluator import RetrievalEvaluator

async def main():
    """Run comprehensive evaluation test suite."""
    print("🚀 LEGAL RAG COMPREHENSIVE EVALUATION TEST SUITE")
    print("=" * 80)
    
    # Initialize evaluator
    evaluator = RetrievalEvaluator()
    
    print("\n📋 EVALUATION TASKS:")
    print("✅ Task 1: Implement retrieval evaluation metrics (nDCG@10, Recall@k)")
    print("✅ Task 2: Test citation accuracy across both tiers")  
    print("✅ Task 3: Validate relevance scoring for legal domains")
    print("✅ Task 4: Analyze query type performance (case law vs. concepts)")
    
    print("\n🔧 INITIALIZING EVALUATION COMPONENTS...")
    
    # Run comprehensive evaluation
    report = await evaluator.run_comprehensive_evaluation()
    
    print("\n📊 DETAILED METRICS BREAKDOWN:")
    print("-" * 40)
    
    # Task 1: nDCG@10 and Recall@k metrics
    print(f"\n📈 TASK 1: RETRIEVAL EVALUATION METRICS")
    print(f"nDCG@10 (Ranking Quality):     {report.overall_metrics['avg_ndcg_at_10']:.3f}")
    print(f"Recall@5:                     {report.overall_metrics['avg_recall_at_5']:.3f}")
    print(f"Recall@10:                    {report.overall_metrics['avg_recall_at_10']:.3f}")
    print(f"Recall@20:                    {report.overall_metrics['avg_recall_at_20']:.3f}")
    print(f"Mean Average Precision (MAP): {report.overall_metrics['avg_map']:.3f}")
    print(f"Precision@10:                 {report.overall_metrics['avg_precision_at_10']:.3f}")
    
    # Task 2: Citation accuracy across tiers
    print(f"\n⚖️ TASK 2: CITATION ACCURACY ACROSS TIERS")
    citation_analysis = report.citation_analysis
    print(f"Overall Citation Accuracy:    {citation_analysis['overall_accuracy']:.3f}")
    print(f"Compliance Rate:              {citation_analysis['compliance_rate']:.1%}")
    print(f"Queries Above Threshold:      {citation_analysis['queries_above_threshold']}/{citation_analysis['total_queries']}")
    
    # Show tier-specific performance
    tier_analysis = report.tier_analysis
    print(f"\nTier Performance Breakdown:")
    for tier, metrics in tier_analysis.items():
        print(f"  {tier.title()} Sources:")
        print(f"    Average Performance: {metrics['avg_performance']:.3f}")
        print(f"    Max Performance:     {metrics['max_performance']:.3f}")
    
    # Task 3: Legal domain relevance scoring
    print(f"\n🏛️ TASK 3: LEGAL DOMAIN RELEVANCE SCORING")
    print("Domain-Specific Performance:")
    for domain_eval in report.domain_evaluations:
        print(f"  {domain_eval.domain_name.title()}:")
        print(f"    nDCG@10:          {domain_eval.avg_ndcg_at_10:.3f}")
        print(f"    Recall@10:        {domain_eval.avg_recall_at_10:.3f}")
        print(f"    Citation Accuracy: {domain_eval.avg_citation_accuracy:.3f}")
        print(f"    Query Count:      {domain_eval.query_count}")
        
        # Show best and worst performing queries per domain
        if domain_eval.best_queries:
            print(f"    Best Query:       {domain_eval.best_queries[0]}")
        if domain_eval.worst_queries:
            print(f"    Worst Query:      {domain_eval.worst_queries[0]}")
    
    # Task 4: Query type performance analysis
    print(f"\n🔍 TASK 4: QUERY TYPE PERFORMANCE ANALYSIS")
    query_type_analysis = report.query_type_analysis
    print("Query Type Comparison:")
    for qtype, metrics in query_type_analysis.items():
        print(f"  {qtype.replace('_', ' ').title()} Queries:")
        print(f"    nDCG@10:          {metrics['avg_ndcg_at_10']:.3f}")
        print(f"    Recall@10:        {metrics['avg_recall_at_10']:.3f}")
        print(f"    Precision@10:     {metrics['avg_precision_at_10']:.3f}")
        print(f"    Citation Accuracy: {metrics['avg_citation_accuracy']:.3f}")
        print(f"    Query Count:      {metrics['query_count']}")
    
    # Performance comparison insights
    print(f"\n📊 PERFORMANCE INSIGHTS:")
    print("-" * 40)
    
    # Best performing query type
    best_qtype = max(query_type_analysis.items(), 
                    key=lambda x: x[1]['avg_ndcg_at_10'])
    print(f"🥇 Best Query Type:      {best_qtype[0].replace('_', ' ').title()}")
    print(f"   nDCG@10:              {best_qtype[1]['avg_ndcg_at_10']:.3f}")
    
    # Best performing domain
    best_domain = max(report.domain_evaluations, 
                     key=lambda x: x.avg_ndcg_at_10)
    print(f"🥇 Best Domain:          {best_domain.domain_name.title()}")
    print(f"   nDCG@10:              {best_domain.avg_ndcg_at_10:.3f}")
    
    # Tier performance comparison
    primary_perf = tier_analysis.get('primary', {}).get('avg_performance', 0)
    secondary_perf = tier_analysis.get('secondary', {}).get('avg_performance', 0)
    
    if primary_perf > secondary_perf:
        print(f"📚 Primary sources outperforming secondary sources")
    else:
        print(f"📖 Secondary sources outperforming primary sources")
    
    print(f"\n🎯 EVALUATION SUMMARY:")
    print("-" * 40)
    print(f"✅ All 4 evaluation tasks completed successfully")
    print(f"📊 {report.overall_metrics['total_queries']} queries evaluated across {len(report.domain_evaluations)} legal domains")
    print(f"🔍 {len(query_type_analysis)} query types analyzed")
    print(f"⚖️ Citation accuracy: {report.overall_metrics['avg_citation_accuracy']:.1%}")
    print(f"📈 Overall retrieval quality (nDCG@10): {report.overall_metrics['avg_ndcg_at_10']:.3f}")
    
    # Save detailed report
    report_path = evaluator.save_evaluation_report(report)
    print(f"\n📄 Detailed evaluation report saved to: {report_path}")
    
    print(f"\n🎉 COMPREHENSIVE EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    return report

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    
    # Run evaluation
    asyncio.run(main())
