#!/usr/bin/env python3
"""
Test the improved metadata extractor with schema integration
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig
from data_processing.metadata_extractor import MetadataExtractor, ExtractionConfig


def test_metadata_extractor_integration():
    """Test that the metadata extractor now properly calculates tiers and completeness"""
    
    print("🧪 TESTING METADATA EXTRACTOR INTEGRATION")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    # Load some documents using the CourtListener loader
    config = LoaderConfig(max_documents=2, min_text_length=10)
    loader = CourtListenerJSONLLoader(file_path, config)
    
    try:
        documents = loader.load()
        print(f"✅ Loaded {len(documents)} documents from CourtListener loader")
        
        # Set up metadata extractor
        extraction_config = ExtractionConfig(
            extract_citations=True,
            extract_judges=True,
            extract_court_info=True,
            clean_text=True,
            infer_missing=True
        )
        extractor = MetadataExtractor(extraction_config)
        
        for i, doc in enumerate(documents):
            print(f"\n📄 Document {i + 1}:")
            
            # Get original loader metadata
            loader_metadata = doc.metadata
            print(f"  📋 Original Loader Metadata:")
            print(f"    Completeness: {loader_metadata.get('metadata_completeness', 'N/A')}")
            print(f"    Tier: {loader_metadata.get('tier', 'N/A')}")
            print(f"    Has court_info: {'court_info' in loader_metadata}")
            print(f"    Has citations: {'citations' in loader_metadata}")
            
            # Extract metadata using the improved extractor
            extracted_metadata = extractor.extract_metadata(doc.page_content, loader_metadata)
            
            print(f"  🔧 Extracted Metadata (via Schema Validation):")
            print(f"    Completeness: {extracted_metadata.metadata_completeness}")
            print(f"    Tier: {extracted_metadata.tier}")
            print(f"    Document ID: {extracted_metadata.document_id}")
            print(f"    Case name: {extracted_metadata.case_name}")
            
            # Check structured objects
            print(f"  🏗️  Structured Objects:")
            if extracted_metadata.court_info:
                court_info = extracted_metadata.court_info
                print(f"    ✅ CourtInfo: {court_info.court_name} ({court_info.jurisdiction})")
            else:
                print(f"    ❌ CourtInfo: Missing")
            
            if extracted_metadata.citations:
                print(f"    ✅ Citations: {len(extracted_metadata.citations)} citation(s)")
                for j, citation in enumerate(extracted_metadata.citations[:2]):
                    print(f"      {j+1}. {citation.citation_text}")
            else:
                print(f"    ❌ Citations: Missing")
            
            if extracted_metadata.date_filed:
                print(f"    ✅ Date filed: {extracted_metadata.date_filed}")
            else:
                print(f"    ❌ Date filed: Missing")
            
            if extracted_metadata.judges:
                print(f"    ✅ Judges: {len(extracted_metadata.judges)} judge(s)")
            else:
                print(f"    ❌ Judges: Missing")
            
            # Check content metrics
            print(f"  📊 Content Metrics:")
            print(f"    Text length: {extracted_metadata.text_length}")
            print(f"    Word count: {extracted_metadata.word_count}")
            print(f"    Has citations: {extracted_metadata.has_citations}")
            
            # Compare with original
            original_completeness = loader_metadata.get('metadata_completeness', 0)
            original_tier = loader_metadata.get('tier', 2)
            
            print(f"  🔍 Comparison:")
            if abs(extracted_metadata.metadata_completeness - original_completeness) < 0.1:
                print(f"    ✅ Completeness matches: {extracted_metadata.metadata_completeness:.2f} ≈ {original_completeness:.2f}")
            else:
                print(f"    📊 Completeness differs: {extracted_metadata.metadata_completeness:.2f} vs {original_completeness:.2f}")
                
            if int(extracted_metadata.tier) == original_tier:
                print(f"    ✅ Tier matches: {extracted_metadata.tier}")
            else:
                print(f"    📊 Tier differs: {extracted_metadata.tier} vs {original_tier}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_pipeline_simulation():
    """Simulate the integration pipeline using the improved extractor"""
    
    print("\n🔄 TESTING INTEGRATION PIPELINE SIMULATION")
    print("=" * 60)
    
    file_path = "/Users/danialasim/work/Projects/legalgpt/data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    # Simulate what the integration pipeline should do
    config = LoaderConfig(max_documents=3, min_text_length=10)
    loader = CourtListenerJSONLLoader(file_path, config)
    
    extraction_config = ExtractionConfig()
    extractor = MetadataExtractor(extraction_config)
    
    try:
        processed_docs = []
        
        for doc in loader.lazy_load():
            # This simulates the integration pipeline workflow
            try:
                # Extract enhanced metadata
                enhanced_metadata = extractor.extract_metadata(doc.page_content, doc.metadata)
                
                # Create processed document info
                processed_doc = {
                    'text': doc.page_content,
                    'metadata': enhanced_metadata,
                    'tier': enhanced_metadata.tier,
                    'completeness': enhanced_metadata.metadata_completeness
                }
                
                processed_docs.append(processed_doc)
                print(f"  ✅ Processed document: Tier {enhanced_metadata.tier}, Completeness {enhanced_metadata.metadata_completeness:.2f}")
                
            except Exception as e:
                print(f"  ❌ Failed to process document: {e}")
            
            if len(processed_docs) >= 3:
                break
        
        print(f"\n📊 Integration Pipeline Results:")
        print(f"  Documents processed: {len(processed_docs)}")
        
        if processed_docs:
            # Calculate statistics
            tier_1_count = sum(1 for doc in processed_docs if int(doc['tier']) == 1)
            tier_2_count = len(processed_docs) - tier_1_count
            avg_completeness = sum(doc['completeness'] for doc in processed_docs) / len(processed_docs)
            
            print(f"  Tier 1 documents: {tier_1_count}")
            print(f"  Tier 2 documents: {tier_2_count}")
            print(f"  Average completeness: {avg_completeness:.2f}")
            
            # This should no longer be 0.0!
            if avg_completeness > 0.1:
                print(f"  ✅ SUCCESS: Completeness calculation working!")
            else:
                print(f"  ❌ PROBLEM: Still getting 0.0 completeness")
                
            return avg_completeness > 0.1
        else:
            print(f"  ❌ No documents processed")
            return False
            
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("🚀 METADATA EXTRACTOR INTEGRATION TEST")
    print("=" * 60)
    
    # Test 1: Basic extractor functionality
    success1 = test_metadata_extractor_integration()
    
    # Test 2: Integration pipeline simulation  
    success2 = test_integration_pipeline_simulation()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✅ ALL TESTS PASSED - Metadata extractor integration working!")
    elif success1:
        print("✅ EXTRACTOR TESTS PASSED - Integration pipeline may need additional fixes")
    else:
        print("❌ TESTS FAILED - Review errors above")
