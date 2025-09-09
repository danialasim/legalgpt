#!/usr/bin/env python3
"""
Legal RAG Data Processing Runner
Execute LangChain-based data processing pipeline
"""

import sys
import os
import json
import argparse
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from legal_data_processor import LegalDocumentProcessor
from config import LegalRAGConfig

def main():
    parser = argparse.ArgumentParser(description='Process CourtListener legal documents for RAG system')
    parser.add_argument('--test', action='store_true', 
                      help='Run in test mode with limited documents')
    parser.add_argument('--limit', type=int, default=100,
                      help='Number of documents to process in test mode')
    parser.add_argument('--full', action='store_true',
                      help='Process all documents (overrides test mode)')
    parser.add_argument('--config', type=str,
                      help='Path to custom configuration file')
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = LegalRAGConfig()
    
    # Configure processing mode
    if args.full:
        config.disable_test_mode()
        print("🚀 Running in FULL MODE - processing all documents")
    elif args.test:
        config.enable_test_mode(args.limit)
        print(f"🧪 Running in TEST MODE - processing {args.limit} documents")
    else:
        # Default to test mode for safety
        config.enable_test_mode(100)
        print("🧪 Running in TEST MODE (default) - processing 100 documents")
        print("   Use --full to process all documents")
    
    # Validate input file exists
    input_path = config.get_input_path()
    if not os.path.exists(input_path):
        print(f"❌ Error: Input file not found: {input_path}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(config.processing.processed_data_path, exist_ok=True)
    
    # Initialize processor
    print("\n📊 Initializing LegalDocumentProcessor...")
    processor = LegalDocumentProcessor()
    
    # Display configuration
    print("\n⚙️  Configuration:")
    print("-" * 40)
    config_dict = config.to_dict()
    for key, value in config_dict.items():
        if key == 'paths':
            print(f"  {key}:")
            for path_key, path_value in value.items():
                print(f"    {path_key}: {path_value}")
        elif isinstance(value, dict):
            print(f"  {key}: {len(value)} items")
        else:
            print(f"  {key}: {value}")
    
    # Process documents
    print(f"\n🔄 Starting document processing...")
    print(f"   Input: {input_path}")
    print(f"   Output: {config.get_output_path()}")
    
    try:
        # Run the processing pipeline
        results = processor.process_courtlistener_data(
            input_path=input_path,
            output_path=config.get_output_path(),
            max_documents=config.processing.max_documents
        )
        
        # Save processing metadata
        metadata_path = config.get_metadata_path()
        processing_metadata = {
            'config': config_dict,
            'results': results,
            'command_line_args': vars(args)
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(processing_metadata, f, indent=2, ensure_ascii=False)
        
        # Display results
        print("\n✅ Processing Complete!")
        print("=" * 50)
        print("📈 Results Summary:")
        for key, value in results.items():
            if key != 'processing_timestamp':
                print(f"   {key}: {value}")
        
        print(f"\n📁 Output Files:")
        print(f"   Processed chunks: {config.get_output_path()}")
        print(f"   Processing metadata: {metadata_path}")
        
        # Recommendations based on results
        if 'total_chunks' in results and results['total_chunks'] > 0:
            print(f"\n💡 Next Steps:")
            print(f"   1. Review the processed chunks in {config.get_output_path()}")
            print(f"   2. Create vector embeddings for the {results['total_chunks']} chunks")
            print(f"   3. Set up FAISS vector store for retrieval")
            if config.processing.test_mode:
                print(f"   4. Run with --full flag to process all {results.get('total_documents', 0)} documents")
        
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
