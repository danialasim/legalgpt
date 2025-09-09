#!/usr/bin/env python3
"""
Test the improved CourtListener loader with comprehensive fixes
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig


def test_improved_loader():
    """Test the improved loader with real CourtListener data"""
    
    print("🧪 TESTING IMPROVED COURTLISTENER LOADER")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    # Test with small sample
    config = LoaderConfig(max_documents=5, min_text_length=10)
    loader = CourtListenerJSONLLoader(file_path, config)
    
    try:
        documents = loader.load()
        print(f"✅ Loaded {len(documents)} documents successfully")
        
        for i, doc in enumerate(documents):
            print(f"\n📄 Document {i + 1}:")
            
            # Test metadata extraction improvements
            metadata = doc.metadata
            print(f"  📋 Core Metadata:")
            print(f"    Case Name: {repr(metadata.get('case_name', 'MISSING')[:80])}")
            print(f"    Court: {repr(metadata.get('court', 'MISSING'))}")
            print(f"    Date Filed: {repr(metadata.get('date_filed', 'MISSING'))}")
            print(f"    Citation: {repr(metadata.get('citation', 'MISSING')[:100])}")
            print(f"    Judges: {repr(metadata.get('judges', 'MISSING'))}")
            print(f"    Docket: {repr(metadata.get('docket_number', 'MISSING'))}")
            
            # Test boolean flags
            print(f"  🏷️  Boolean Flags:")
            print(f"    Has Case Name: {metadata.get('has_case_name', False)}")
            print(f"    Has Court: {metadata.get('has_court', False)}")
            print(f"    Has Date: {metadata.get('has_date_filed', False)}")
            print(f"    Has Citation: {metadata.get('has_citation', False)}")
            
            # Test completeness and tier classification
            print(f"  📊 Quality Metrics:")
            completeness = metadata.get('metadata_completeness', 0)
            tier = metadata.get('tier', 'MISSING')
            is_citation_ready = metadata.get('is_citation_ready', False)
            
            print(f"    Metadata Completeness: {completeness:.2f}")
            print(f"    Document Tier: {tier}")
            print(f"    Citation Ready: {is_citation_ready}")
            
            # Test text content
            text_length = len(doc.page_content)
            text_preview = doc.page_content[:200].replace('\n', ' ')
            print(f"  📝 Content:")
            print(f"    Text Length: {text_length:,} characters")
            print(f"    Preview: {repr(text_preview)}")
            
            # Validation checks
            print(f"  ✅ Validation Results:")
            
            # Check if core issues are fixed
            has_proper_case_name = metadata.get('has_case_name', False)
            has_proper_date = metadata.get('has_date_filed', False)
            has_tier_classification = 'tier' in metadata
            has_meaningful_completeness = completeness > 0
            
            if has_proper_case_name:
                print(f"    ✅ Case name extraction: FIXED")
            else:
                print(f"    ❌ Case name extraction: STILL MISSING")
            
            if has_proper_date:
                print(f"    ✅ Date extraction: FIXED")
            else:
                print(f"    ❌ Date extraction: STILL MISSING")
            
            if has_tier_classification:
                print(f"    ✅ Tier classification: ADDED")
            else:
                print(f"    ❌ Tier classification: MISSING")
            
            if has_meaningful_completeness:
                print(f"    ✅ Completeness calculation: IMPROVED")
            else:
                print(f"    ⚠️  Completeness calculation: LOW SCORE")
        
        # Overall statistics
        print(f"\n📈 LOADER STATISTICS:")
        stats = loader.get_load_stats()
        print(f"  Documents loaded: {stats['documents_loaded']}")
        print(f"  Documents skipped: {stats['documents_skipped']}")
        print(f"  Load errors: {stats['load_errors']}")
        
        # Tier distribution
        tier1_count = sum(1 for doc in documents if doc.metadata.get('tier') == 1)
        tier2_count = sum(1 for doc in documents if doc.metadata.get('tier') == 2)
        print(f"  Tier 1 (Citation-ready): {tier1_count}")
        print(f"  Tier 2 (Content-rich): {tier2_count}")
        
        # Completeness distribution
        avg_completeness = sum(doc.metadata.get('metadata_completeness', 0) for doc in documents) / len(documents)
        print(f"  Average completeness: {avg_completeness:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_field_extraction():
    """Test specific field extraction improvements"""
    
    print("\n🔍 TESTING FIELD EXTRACTION IMPROVEMENTS")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    config = LoaderConfig(max_documents=3, min_text_length=10)
    loader = CourtListenerJSONLLoader(file_path, config)
    
    # Test the helper methods directly
    import json
    
    with open(file_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 1:  # Test first document
                break
                
            data = json.loads(line.strip())
            
            print(f"Testing helper methods on document {i + 1}:")
            
            # Test meaningful value checking
            cluster_details = data.get('cluster_details', {})
            case_name = cluster_details.get('case_name')
            print(f"  Case name raw: {repr(case_name)}")
            print(f"  Has meaningful value: {loader._has_meaningful_value(case_name)}")
            
            # Test citation extraction
            citation = loader._extract_courtlistener_citations(cluster_details)
            print(f"  Extracted citation: {repr(citation)}")
            
            # Test court inference
            court_inferred = loader._infer_court_info(data, cluster_details)
            print(f"  Inferred court: {repr(court_inferred)}")
            
            # Test field normalization
            raw_metadata = {
                'case_name_short': cluster_details.get('case_name_short'),
                'docket_id': cluster_details.get('docket_id'),
                'date_filed': cluster_details.get('date_filed')
            }
            normalized = loader._normalize_key_fields(raw_metadata.copy())
            print(f"  Raw metadata: {raw_metadata}")
            print(f"  Normalized: {normalized}")


if __name__ == "__main__":
    print("🚀 COMPREHENSIVE COURTLISTENER LOADER TEST")
    print("=" * 60)
    
    # Test 1: Overall loader improvements
    success1 = test_improved_loader()
    
    # Test 2: Specific field extraction
    test_field_extraction()
    
    print("\n" + "=" * 60)
    if success1:
        print("✅ TESTS COMPLETED - Check results above for specific improvements")
    else:
        print("❌ TESTS FAILED - Review errors above")
