#!/usr/bin/env python3
"""
Quick validation test for the large-scale processing pipeline
Tests with a small subset before running full 20K documents
"""

import sys
import os
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig
    from data_processing.tiered_orchestrator import TieredDocumentProcessor
    from data_processing.metadata_extractor import ExtractionConfig
    from data_processing.tiered_processor import ChunkingConfig, ChunkingStrategy
    from data_processing.enrichment_pipeline import EnrichmentConfig
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure all data processing modules are available")
    sys.exit(1)

def validate_processing_pipeline():
    """Quick validation of the processing setup"""
    print("🧪 VALIDATING LARGE-SCALE PROCESSING SETUP")
    print("=" * 60)
    
    # Test data file
    data_file = "./data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    if not Path(data_file).exists():
        print(f"❌ Data file not found: {data_file}")
        return False
    
    print(f"✅ Data file found: {data_file}")
    
    try:
        # Test loader
        print("🔄 Testing document loader...")
        loader_config = LoaderConfig(max_documents=5, min_text_length=1000)
        loader = CourtListenerJSONLLoader(data_file, loader_config)
        
        documents = loader.load()
        print(f"✅ Loaded {len(documents)} test documents")
        
        # Test processor setup
        print("🔄 Testing processor setup...")
        extraction_config = ExtractionConfig(
            extract_citations=True,
            extract_judges=True,
            extract_court_info=True
        )
        
        chunking_config = ChunkingConfig(
            min_chunk_tokens=256,
            max_chunk_tokens=1024,
            target_chunk_tokens=512,
            preserve_citations=True
        )
        
        enrichment_config = EnrichmentConfig(
            extract_parties=True,
            extract_legal_entities=True,
            analyze_precedent_relationships=True
        )
        
        processor = TieredDocumentProcessor(
            extraction_config=extraction_config,
            chunking_config=chunking_config,
            enrichment_config=enrichment_config
        )
        
        print("✅ Processor configured successfully")
        
        # Test processing single document
        print("🔄 Testing document processing...")
        start_time = time.time()
        
        if documents:
            test_doc = documents[0]
            result = processor.process_document(
                test_doc.page_content, 
                test_doc.metadata
            )
            
            processing_time = time.time() - start_time
            
            print(f"✅ Document processed successfully!")
            print(f"  📄 Document ID: {result.document_id}")
            print(f"  🏷️  Processing Tier: {result.processing_tier}")
            print(f"  ✂️  Chunks Generated: {len(result.chunks)}")
            print(f"  ⏱️  Processing Time: {processing_time:.2f}s")
            
            # Test serialization
            print("🔄 Testing serialization...")
            result_dict = result.to_dict()
            print("✅ Serialization successful")
            
            # Estimate full processing time
            total_docs = 20000
            estimated_time_hours = (processing_time * total_docs) / 3600
            print(f"📊 Estimated time for 20K docs: {estimated_time_hours:.1f} hours")
            
            return True
        else:
            print("❌ No documents loaded for testing")
            return False
            
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main validation function"""
    success = validate_processing_pipeline()
    
    if success:
        print("\n🎉 VALIDATION SUCCESSFUL!")
        print("✅ Ready to run large-scale processing")
        print("\nTo run full 20K processing:")
        print("python scripts/run_large_scale_processing.py")
    else:
        print("\n❌ VALIDATION FAILED!")
        print("Please fix the issues before running large-scale processing")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
