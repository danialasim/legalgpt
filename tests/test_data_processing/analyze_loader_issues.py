#!/usr/bin/env python3
"""
Comprehensive analysis and fixes for CourtListener loader issues
"""

import sys
import os
import json
from tempfile import NamedTemporaryFile

# Add src to path  
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig


def analyze_courtlistener_data():
    """Analyze the actual CourtListener data structure"""
    
    print("🔍 ANALYZING COURTLISTENER DATA STRUCTURE")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    # Read first few documents to understand structure
    with open(file_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 3:  # Analyze first 3 documents
                break
                
            data = json.loads(line.strip())
            
            print(f"\nDocument {i + 1}:")
            print("Top-level fields:")
            for key in sorted(data.keys()):
                value = data[key]
                value_preview = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                print(f"  {key}: {type(value).__name__} = {repr(value_preview)}")
            
            # Analyze cluster_details if present
            if 'cluster_details' in data and isinstance(data['cluster_details'], dict):
                print("\nCluster details fields:")
                for key in sorted(data['cluster_details'].keys()):
                    value = data['cluster_details'][key]
                    value_preview = str(value)[:50] + "..." if len(str(value)) > 50 else str(value)
                    print(f"  cluster_details.{key}: {type(value).__name__} = {repr(value_preview)}")
            
            if i == 0:  # Print detailed analysis for first document
                print("\n📋 FIELD MAPPING ANALYSIS:")
                
                # Check what we're looking for vs what's available
                expected_fields = {
                    'case_name': ['case_name', 'case_name_full', 'case_name_short'],
                    'court': ['court', 'court_name', 'court_id'],
                    'date_filed': ['date_filed', 'date_created', 'filed_date'],
                    'citation': ['citation', 'citations', 'case_citation'],
                    'plain_text': ['plain_text', 'html_content', 'text', 'content']
                }
                
                for field_type, possible_names in expected_fields.items():
                    print(f"\n{field_type}:")
                    found = False
                    
                    # Check top level
                    for name in possible_names:
                        if name in data:
                            print(f"  ✅ Found in top-level: {name} = {repr(str(data[name])[:100])}")
                            found = True
                            break
                    
                    # Check cluster_details
                    if not found and 'cluster_details' in data:
                        for name in possible_names:
                            if name in data['cluster_details']:
                                print(f"  ✅ Found in cluster_details: {name} = {repr(str(data['cluster_details'][name])[:100])}")
                                found = True
                                break
                    
                    if not found:
                        print(f"  ❌ Not found in any expected location")


def test_current_loader_issues():
    """Test current loader to confirm issues"""
    
    print("\n🧪 TESTING CURRENT LOADER ISSUES")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    # Test with small sample
    config = LoaderConfig(max_documents=3, min_text_length=10)
    loader = CourtListenerJSONLLoader(file_path, config)
    
    try:
        documents = loader.load()
        print(f"Loaded {len(documents)} documents")
        
        for i, doc in enumerate(documents):
            print(f"\nDocument {i + 1} Issues:")
            
            # Issue 1: Field name mismatches
            expected_fields = ['case_name', 'court', 'date_filed', 'citation']
            for field in expected_fields:
                value = doc.metadata.get(field)
                if not value or value in ['None', 'null', '']:
                    print(f"  ❌ Missing {field}: {repr(value)}")
                else:
                    print(f"  ✅ Has {field}: {repr(value[:50] if len(str(value)) > 50 else value)}")
            
            # Issue 2: Completeness calculation
            completeness = doc.metadata.get('metadata_completeness', 0)
            print(f"  📊 Metadata completeness: {completeness}")
            
            # Issue 3: Tier classification missing
            has_tier = 'tier' in doc.metadata
            print(f"  🏷️  Has tier classification: {has_tier}")
            
    except Exception as e:
        print(f"❌ Loader failed: {e}")


def create_improved_loader_config():
    """Create configuration for improved loader"""
    
    print("\n⚙️ RECOMMENDED FIELD MAPPINGS")
    print("=" * 60)
    
    # Based on analysis, suggest proper field mappings
    field_mappings = {
        # Core document info
        'case_name': {
            'top_level': [],
            'cluster_details': ['case_name', 'case_name_short', 'case_name_full']
        },
        'court': {
            'top_level': [],
            'cluster_details': ['court', 'court_name']
        },
        'date_filed': {
            'top_level': [],
            'cluster_details': ['date_filed', 'date_created']
        },
        'citation': {
            'top_level': [],
            'cluster_details': ['citations']
        },
        'judges': {
            'top_level': [],
            'cluster_details': ['judges']
        },
        'docket_number': {
            'top_level': [],
            'cluster_details': ['docket_id', 'docket']
        },
        # Text content
        'text_content': {
            'top_level': ['plain_text', 'html_with_citations'],
            'cluster_details': []
        }
    }
    
    print("Recommended field mapping structure:")
    for field, mappings in field_mappings.items():
        print(f"\n{field}:")
        if mappings['top_level']:
            print(f"  Top-level: {mappings['top_level']}")
        if mappings['cluster_details']:
            print(f"  Cluster details: {mappings['cluster_details']}")


if __name__ == "__main__":
    print("🚨 COURTLISTENER LOADER COMPREHENSIVE ANALYSIS")
    print("=" * 60)
    
    # Step 1: Analyze actual data structure
    analyze_courtlistener_data()
    
    # Step 2: Test current loader issues
    test_current_loader_issues()
    
    # Step 3: Recommend improvements
    create_improved_loader_config()
    
    print("\n" + "=" * 60)
    print("📋 SUMMARY OF ISSUES IDENTIFIED:")
    print("1. ❌ Field name mismatches - looking for wrong field names")
    print("2. ❌ Data structure mismatch - metadata in cluster_details")
    print("3. ❌ Missing tier classification in loader")
    print("4. ❌ Overly strict validation might reject valid content")
    print("5. ❌ Citation extraction not matching actual data format")
    print("6. ❌ Completeness calculation based on wrong assumptions")
