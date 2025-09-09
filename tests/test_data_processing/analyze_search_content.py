#!/usr/bin/env python3
"""
Detailed Legal Vector Database Content Analysis

Examines the actual content being retrieved for validation queries
to assess semantic relevance and quality.
"""

import logging
import json
from pathlib import Path
from demo_minimal_vector_db import MinimalTieredDB

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def analyze_search_results():
    """Analyze search results with actual content inspection."""
    
    # Load database
    db = MinimalTieredDB(base_path="data/vector_db_legal", max_features=10000)
    db.load_all_tiers()
    
    # Test queries with detailed analysis
    test_queries = [
        "employment discrimination cases",
        "contract breach remedies", 
        "First Amendment free speech",
        "patent infringement damages"
    ]
    
    print("🔍 DETAILED LEGAL VECTOR DATABASE CONTENT ANALYSIS")
    print("=" * 80)
    
    for query in test_queries:
        print(f"\n📋 Query: '{query}'")
        print("-" * 60)
        
        results = db.search(query, k=5)
        
        for i, result in enumerate(results, 1):
            score = result.get('score', 0)
            content = result.get('text', 'No text')[:500]  # First 500 chars
            title = result.get('title', 'No title')
            court = result.get('court', 'Unknown')
            document_id = result.get('document_id', 'Unknown')
            chunk_id = result.get('chunk_id', 'Unknown')
            section_type = result.get('section_type', 'Unknown')
            legal_concepts = result.get('legal_concepts', [])
            
            print(f"\n{i}. Score: {score:.3f} | Court: {court} | Doc ID: {document_id}")
            print(f"   Chunk: {chunk_id} | Section: {section_type}")
            if legal_concepts:
                print(f"   Legal concepts: {', '.join(legal_concepts[:3])}")
            print(f"   Content: {content[:300]}...")
            
            # Simple relevance check based on keywords
            query_words = set(query.lower().split())
            content_words = set(content.lower().split())
            overlap = query_words.intersection(content_words)
            overlap_ratio = len(overlap) / len(query_words) if query_words else 0
            
            print(f"   Keyword overlap: {len(overlap)}/{len(query_words)} words ({overlap_ratio:.1%})")
            if overlap:
                print(f"   Matching terms: {', '.join(sorted(overlap))}")
        
        print("-" * 60)
    
    # Overall database statistics
    stats = db.get_stats()
    print(f"\n📊 DATABASE STATISTICS:")
    print(f"Total vectors: {stats['tier_statistics']['tier_2']['total_vectors']:,}")
    print(f"Vector dimension: {stats['tier_statistics']['tier_2']['dimension']:,}")
    print(f"Metadata entries: {stats['tier_statistics']['tier_2']['metadata_entries']:,}")

if __name__ == "__main__":
    analyze_search_results()
