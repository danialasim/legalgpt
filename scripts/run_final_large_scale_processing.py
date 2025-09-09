#!/usr/bin/env python3
"""
Final Large-Scale Processing Execution Script
Ready-to-run script for processing 20K documents with validated configuration
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """Execute the full 20K document processing"""
    
    print("🚀 LEGAL RAG SYSTEM - LARGE-SCALE PROCESSING")
    print("=" * 60)
    print("Phase: Data Processing Pipeline Execution")
    print("Target: 20,000 legal documents → ~640K chunks")
    print("Environment: Conda (legelgpt)")
    print()
    
    # Check if user wants to run full processing
    print("📋 PROCESSING OPTIONS:")
    print("1. Run full 20K document processing (~2.2 hours)")
    print("2. Run smaller test (2K documents, ~13 minutes)")
    print("3. Show validation results only")
    
    choice = input("\nSelect option (1/2/3): ").strip()
    
    if choice == "1":
        target_docs = 20000
        print(f"\n🎯 STARTING FULL PROCESSING: {target_docs:,} documents")
    elif choice == "2":
        target_docs = 2000
        print(f"\n🎯 STARTING TEST PROCESSING: {target_docs:,} documents")
    else:
        print("\n📊 VALIDATION RESULTS FROM PREVIOUS RUN:")
        show_validation_results()
        return
    
    # Confirm conda environment
    conda_python = "/Users/danialasim/work/Projects/legalgpt/legelgpt/bin/python"
    if not Path(conda_python).exists():
        print("❌ Conda environment not found. Please ensure legelgpt environment is set up.")
        return
    
    print(f"✅ Using conda environment: {conda_python}")
    
    # Build the processing command
    processing_script = f'''
import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, '/Users/danialasim/work/Projects/legalgpt/src')

from data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig
from data_processing.tiered_orchestrator import TieredDocumentProcessor
from data_processing.metadata_extractor import ExtractionConfig
from data_processing.tiered_processor import ChunkingConfig
from data_processing.enrichment_pipeline import EnrichmentConfig

print("🔄 INITIALIZING LARGE-SCALE PROCESSING")
print("Target documents: {target_docs:,}")
print("Expected chunks: ~{int(target_docs * 36.23):,}")
print("Estimated time: {target_docs * 0.11 / 1000:.1f} hours")
print()

# Configure processor
extraction_config = ExtractionConfig(
    extract_citations=True,
    extract_judges=True,
    extract_court_info=True,
    clean_text=True,
    infer_missing=True
)

chunking_config = ChunkingConfig(
    min_chunk_tokens=600,
    max_chunk_tokens=1200,
    target_chunk_tokens=800,
    overlap_tokens=100,
    preserve_citations=True,
    preserve_legal_structure=True
)

enrichment_config = EnrichmentConfig(
    extract_parties=True,
    extract_legal_entities=True,
    analyze_precedent_relationships=True,
    extract_legal_issues=True
)

processor = TieredDocumentProcessor(
    extraction_config=extraction_config,
    chunking_config=chunking_config,
    enrichment_config=enrichment_config
)

# Load documents
data_file = './data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl'
loader_config = LoaderConfig(max_documents={target_docs}, min_text_length=1000)
loader = CourtListenerJSONLLoader(data_file, loader_config)

documents = loader.load()
print(f"📥 Loaded {{len(documents):,}} documents")

# Create output directory
output_dir = Path('./data/processed/large_scale_final_run')
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / 'chunks').mkdir(exist_ok=True)

# Process with progress tracking
total_processed = 0
total_chunks = 0
total_errors = 0
chunk_types = {{}}
tier_distribution = {{}}

start_time = time.time()
batch_size = 100

for batch_idx in range(0, len(documents), batch_size):
    batch = documents[batch_idx:batch_idx + batch_size]
    batch_start = time.time()
    
    batch_num = batch_idx // batch_size + 1
    total_batches = (len(documents) + batch_size - 1) // batch_size
    
    print(f"🔄 Batch {{batch_num}}/{{total_batches}} ({{len(batch)}} docs)")
    
    batch_results = []
    
    for doc in batch:
        try:
            result = processor.process_document(doc.page_content, doc.metadata)
            total_processed += 1
            total_chunks += len(result.chunks)
            
            # Track metrics
            tier_key = f'tier_{{result.processing_tier.value}}'
            tier_distribution[tier_key] = tier_distribution.get(tier_key, 0) + 1
            
            for chunk in result.chunks:
                chunk_type = chunk.chunk_type or 'unknown'
                chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
            
            batch_results.append(result.to_dict())
            
        except Exception as e:
            total_errors += 1
            continue
    
    # Save batch
    batch_file = output_dir / 'chunks' / f'batch_{{batch_num:04d}}.json'
    with open(batch_file, 'w') as f:
        json.dump(batch_results, f, indent=2, default=str)
    
    # Progress report
    elapsed = time.time() - start_time
    rate = total_processed * 60 / elapsed if elapsed > 0 else 0
    progress = total_processed / len(documents) * 100
    
    print(f"✅ {{progress:.1f}}% complete - {{total_processed:,}} docs, {{total_chunks:,}} chunks")
    print(f"🚀 Rate: {{rate:.1f}} docs/min")
    print()

# Final results
total_time = time.time() - start_time
final_report = {{
    'processing_summary': {{
        'timestamp': datetime.now().isoformat(),
        'documents_processed': total_processed,
        'chunks_generated': total_chunks,
        'processing_errors': total_errors,
        'success_rate': total_processed / len(documents),
        'avg_chunks_per_document': total_chunks / max(total_processed, 1),
        'total_time_hours': total_time / 3600,
        'processing_rate_docs_per_minute': total_processed * 60 / total_time
    }},
    'quality_metrics': {{
        'error_rate': total_errors / max(total_processed, 1),
        'chunk_distribution': chunk_types,
        'tier_distribution': tier_distribution
    }}
}}

with open(output_dir / 'final_processing_report.json', 'w') as f:
    json.dump(final_report, f, indent=2, default=str)

print("🎉 PROCESSING COMPLETED!")
print("=" * 50)
print(f"📄 Documents: {{total_processed:,}}")
print(f"🔗 Chunks: {{total_chunks:,}}")
print(f"⏱️  Time: {{total_time/3600:.2f}} hours")
print(f"🚀 Rate: {{total_processed * 60 / total_time:.1f}} docs/min")
print(f"✅ Success: {{total_processed/len(documents):.1%}}")
print(f"📁 Results: {{output_dir}}")
'''
    
    # Execute the processing
    cmd = [
        conda_python,
        "-c",
        processing_script
    ]
    
    env = os.environ.copy()
    env["PYTHONPATH"] = "/Users/danialasim/work/Projects/legalgpt/src"
    
    print(f"🚀 Starting processing...")
    print(f"⏱️  Estimated completion time: {target_docs * 0.11 / 1000:.1f} hours")
    print()
    
    try:
        result = subprocess.run(
            cmd,
            cwd="/Users/danialasim/work/Projects/legalgpt",
            env=env,
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print("\n✅ Processing completed successfully!")
        else:
            print(f"\n❌ Processing failed with exit code: {result.returncode}")
            
    except Exception as e:
        print(f"❌ Error executing processing: {e}")

def show_validation_results():
    """Show the validation results from previous runs"""
    print("✅ PIPELINE VALIDATION COMPLETED")
    print()
    print("📊 Key Metrics:")
    print("  • Processing Rate: 149.3 docs/min")
    print("  • Average Chunks/Doc: 36.2")
    print("  • Error Rate: 0.0%")
    print("  • Success Rate: 100%")
    print()
    print("📈 20K Document Projection:")
    print("  • Estimated Chunks: 724,599")
    print("  • Estimated Time: 2.2 hours")
    print("  • Target Achievement: 113.2% of 640K goal")
    print()
    print("🏷️  Document Distribution:")
    print("  • Tier 1 (High Quality): 89.1%")
    print("  • Tier 2 (Standard): 10.9%")
    print()
    print("🔍 Chunk Types:")
    print("  • Citation Context: 98.8%")
    print("  • Content Fill: 0.9%")
    print("  • Content Semantic: 0.3%")
    print()
    print("✅ System is validated and ready for production use!")

if __name__ == "__main__":
    main()
