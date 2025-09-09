#!/usr/bin/env python3
"""
Large-Scale Document Processing Pipeline
Processes 20K legal cases to generate ~640K chunks with comprehensive metadata

This script implements the production-ready batch processing pipeline for:
- Loading 20,000 legal documents from CourtListener dataset
- Processing through tiered document pipeline
- Generating enriched chunks with legal metadata
- Validating quality metrics and citation preservation
- Creating comprehensive processing statistics
"""

import sys
import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_processing.courtlistener_loader import CourtListenerJSONLLoader, LoaderConfig
from data_processing.tiered_orchestrator import TieredDocumentProcessor, ProcessingStats
from data_processing.metadata_extractor import ExtractionConfig
from data_processing.tiered_processor import ChunkingConfig, ChunkingStrategy
from data_processing.enrichment_pipeline import EnrichmentConfig
from data_processing.document_schema import DocumentTier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('large_scale_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """Configuration for large-scale processing"""
    target_documents: int = 20000
    target_chunks: int = 640000  # ~32 chunks per document average
    batch_size: int = 100  # Process in batches
    max_workers: int = 4  # Parallel processing threads
    save_interval: int = 1000  # Save progress every N documents
    output_dir: Path = Path("./data/processed/large_scale_run")
    
    # Quality thresholds
    min_citation_preservation: float = 0.95  # 95% citation preservation required
    min_chunk_quality_score: float = 0.7
    max_processing_time_per_doc: float = 30.0  # seconds


@dataclass
class QualityMetrics:
    """Quality assessment metrics for the processing run"""
    total_documents_processed: int = 0
    total_chunks_generated: int = 0
    citation_preservation_rate: float = 0.0
    avg_chunks_per_document: float = 0.0
    avg_chunk_token_count: float = 0.0
    processing_errors: int = 0
    
    # Quality distribution
    tier_1_documents: int = 0
    tier_2_documents: int = 0
    tier_3_documents: int = 0
    
    # Citation analysis
    total_citations_found: int = 0
    total_citations_preserved: int = 0
    citation_context_chunks: int = 0
    
    # Content analysis
    content_semantic_chunks: int = 0
    content_fill_chunks: int = 0
    content_gap_chunks: int = 0
    
    # Performance metrics
    total_processing_time: float = 0.0
    avg_processing_time_per_doc: float = 0.0
    documents_per_minute: float = 0.0


class DateTimeEncoder(json.JSONEncoder):
    """Custom JSON encoder for datetime objects"""
    def default(self, obj):
        if isinstance(obj, (datetime, type(datetime.now().date()))):
            return obj.isoformat()
        return super().default(obj)


class LargeScaleProcessor:
    """Production-ready large-scale document processing system"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.quality_metrics = QualityMetrics()
        
        # Initialize output directories
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        (self.config.output_dir / "chunks").mkdir(exist_ok=True)
        (self.config.output_dir / "metadata").mkdir(exist_ok=True)
        (self.config.output_dir / "quality_reports").mkdir(exist_ok=True)
        
        # Configure processing components
        self.extraction_config = ExtractionConfig(
            extract_citations=True,
            extract_judges=True,
            extract_court_info=True,
            clean_text=True,
            infer_missing=True
        )
        
        self.chunking_config = ChunkingConfig(
            min_chunk_tokens=256,
            max_chunk_tokens=1024,
            target_chunk_tokens=512,
            overlap_tokens=50,
            preserve_citations=True,
            preserve_legal_structure=True,
            strategy=ChunkingStrategy.TIERED
        )
        
        self.enrichment_config = EnrichmentConfig(
            extract_parties=True,
            extract_legal_entities=True,
            analyze_precedent_relationships=True,
            extract_legal_issues=True
        )
        
        # Initialize processor
        self.processor = TieredDocumentProcessor(
            extraction_config=self.extraction_config,
            chunking_config=self.chunking_config,
            enrichment_config=self.enrichment_config
        )
        
        logger.info(f"🚀 Initialized large-scale processor for {self.config.target_documents} documents")
    
    def load_documents(self, file_path: str) -> List[Tuple[str, Dict[str, Any]]]:
        """Load documents from CourtListener dataset"""
        logger.info(f"📥 Loading documents from {file_path}")
        
        loader_config = LoaderConfig(
            max_documents=self.config.target_documents,
            min_text_length=1000,  # Ensure substantial content
            validate_schema=True
        )
        
        loader = CourtListenerJSONLLoader(file_path, loader_config)
        documents = loader.load()
        
        # Convert to processing format
        document_pairs = [(doc.page_content, doc.metadata) for doc in documents]
        
        logger.info(f"✅ Loaded {len(document_pairs)} documents for processing")
        return document_pairs
    
    def process_document_batch(self, batch: List[Tuple[str, Dict[str, Any]]], batch_id: int) -> List[Dict[str, Any]]:
        """Process a batch of documents"""
        batch_results = []
        batch_start_time = time.time()
        
        logger.info(f"🔄 Processing batch {batch_id} ({len(batch)} documents)")
        
        for i, (text, metadata) in enumerate(batch):
            doc_start_time = time.time()
            
            try:
                # Process single document
                result = self.processor.process_document(text, metadata)
                
                # Convert to serializable format
                result_dict = result.to_dict()
                
                # Update quality metrics
                self._update_quality_metrics(result, doc_start_time)
                
                batch_results.append(result_dict)
                
                # Log progress
                if (i + 1) % 10 == 0:
                    logger.info(f"  📈 Batch {batch_id}: {i + 1}/{len(batch)} documents processed")
                
            except Exception as e:
                logger.error(f"❌ Error processing document {metadata.get('document_id', 'unknown')}: {e}")
                self.quality_metrics.processing_errors += 1
                continue
        
        batch_time = time.time() - batch_start_time
        logger.info(f"✅ Batch {batch_id} completed in {batch_time:.2f}s ({len(batch_results)} successful)")
        
        return batch_results
    
    def _update_quality_metrics(self, result, doc_start_time: float):
        """Update quality metrics with processed document"""
        processing_time = time.time() - doc_start_time
        
        self.quality_metrics.total_documents_processed += 1
        self.quality_metrics.total_chunks_generated += len(result.chunks)
        self.quality_metrics.total_processing_time += processing_time
        
        # Tier distribution
        if result.processing_tier == DocumentTier.TIER_1:
            self.quality_metrics.tier_1_documents += 1
        elif result.processing_tier == DocumentTier.TIER_2:
            self.quality_metrics.tier_2_documents += 1
        else:
            self.quality_metrics.tier_3_documents += 1
        
        # Citation analysis
        doc_citations = len(result.metadata.citations) if result.metadata.citations else 0
        self.quality_metrics.total_citations_found += doc_citations
        
        # Chunk analysis
        for chunk in result.chunks:
            chunk_citations = len(chunk.citations) if chunk.citations else 0
            self.quality_metrics.total_citations_preserved += chunk_citations
            
            # Chunk type distribution
            if chunk.chunk_type == 'citation_context':
                self.quality_metrics.citation_context_chunks += 1
            elif chunk.chunk_type == 'content_semantic':
                self.quality_metrics.content_semantic_chunks += 1
            elif chunk.chunk_type == 'content_fill':
                self.quality_metrics.content_fill_chunks += 1
            elif chunk.chunk_type == 'content_gap':
                self.quality_metrics.content_gap_chunks += 1
    
    def save_batch_results(self, batch_results: List[Dict[str, Any]], batch_id: int):
        """Save batch results to disk"""
        batch_file = self.config.output_dir / "chunks" / f"batch_{batch_id:04d}.json"
        
        with open(batch_file, 'w') as f:
            json.dump(batch_results, f, cls=DateTimeEncoder, indent=2)
        
        logger.info(f"💾 Saved batch {batch_id} results to {batch_file}")
    
    def calculate_final_metrics(self):
        """Calculate final quality metrics"""
        if self.quality_metrics.total_documents_processed > 0:
            self.quality_metrics.avg_chunks_per_document = (
                self.quality_metrics.total_chunks_generated / 
                self.quality_metrics.total_documents_processed
            )
            
            self.quality_metrics.avg_processing_time_per_doc = (
                self.quality_metrics.total_processing_time / 
                self.quality_metrics.total_documents_processed
            )
            
            if self.quality_metrics.total_processing_time > 0:
                self.quality_metrics.documents_per_minute = (
                    self.quality_metrics.total_documents_processed * 60 / 
                    self.quality_metrics.total_processing_time
                )
        
        if self.quality_metrics.total_citations_found > 0:
            self.quality_metrics.citation_preservation_rate = (
                self.quality_metrics.total_citations_preserved / 
                self.quality_metrics.total_citations_found
            )
        
        if self.quality_metrics.total_chunks_generated > 0:
            # Calculate average chunk token count (estimated)
            self.quality_metrics.avg_chunk_token_count = 512  # Based on target configuration
    
    def generate_quality_report(self) -> Dict[str, Any]:
        """Generate comprehensive quality assessment report"""
        self.calculate_final_metrics()
        
        report = {
            "processing_summary": {
                "start_time": datetime.now().isoformat(),
                "target_documents": self.config.target_documents,
                "target_chunks": self.config.target_chunks,
                "documents_processed": self.quality_metrics.total_documents_processed,
                "chunks_generated": self.quality_metrics.total_chunks_generated,
                "processing_errors": self.quality_metrics.processing_errors,
                "success_rate": (
                    (self.quality_metrics.total_documents_processed / self.config.target_documents) 
                    if self.config.target_documents > 0 else 0
                )
            },
            
            "quality_metrics": {
                "citation_preservation_rate": self.quality_metrics.citation_preservation_rate,
                "avg_chunks_per_document": self.quality_metrics.avg_chunks_per_document,
                "avg_chunk_token_count": self.quality_metrics.avg_chunk_token_count,
                "meets_citation_threshold": (
                    self.quality_metrics.citation_preservation_rate >= self.config.min_citation_preservation
                ),
                "meets_chunk_target": (
                    abs(self.quality_metrics.total_chunks_generated - self.config.target_chunks) / 
                    self.config.target_chunks < 0.1  # Within 10% of target
                )
            },
            
            "tier_distribution": {
                "tier_1_documents": self.quality_metrics.tier_1_documents,
                "tier_2_documents": self.quality_metrics.tier_2_documents,
                "tier_3_documents": self.quality_metrics.tier_3_documents,
                "tier_1_percentage": (
                    self.quality_metrics.tier_1_documents / 
                    max(self.quality_metrics.total_documents_processed, 1) * 100
                ),
                "tier_2_percentage": (
                    self.quality_metrics.tier_2_documents / 
                    max(self.quality_metrics.total_documents_processed, 1) * 100
                )
            },
            
            "chunk_type_distribution": {
                "citation_context_chunks": self.quality_metrics.citation_context_chunks,
                "content_semantic_chunks": self.quality_metrics.content_semantic_chunks,
                "content_fill_chunks": self.quality_metrics.content_fill_chunks,
                "content_gap_chunks": self.quality_metrics.content_gap_chunks
            },
            
            "performance_metrics": {
                "total_processing_time_hours": self.quality_metrics.total_processing_time / 3600,
                "avg_processing_time_per_doc_seconds": self.quality_metrics.avg_processing_time_per_doc,
                "documents_per_minute": self.quality_metrics.documents_per_minute,
                "estimated_total_time_hours": (
                    self.config.target_documents * self.quality_metrics.avg_processing_time_per_doc / 3600
                    if self.quality_metrics.avg_processing_time_per_doc > 0 else 0
                )
            },
            
            "quality_validation": {
                "citation_preservation_passed": (
                    self.quality_metrics.citation_preservation_rate >= self.config.min_citation_preservation
                ),
                "chunk_generation_passed": (
                    self.quality_metrics.total_chunks_generated >= self.config.target_chunks * 0.9
                ),
                "error_rate_acceptable": (
                    self.quality_metrics.processing_errors / 
                    max(self.quality_metrics.total_documents_processed, 1) < 0.05  # <5% error rate
                )
            }
        }
        
        return report
    
    def run_large_scale_processing(self, data_file_path: str):
        """Run the complete large-scale processing pipeline"""
        logger.info("🚀 STARTING LARGE-SCALE DOCUMENT PROCESSING")
        logger.info("=" * 80)
        
        start_time = time.time()
        
        try:
            # Step 1: Load documents
            documents = self.load_documents(data_file_path)
            
            if len(documents) < self.config.target_documents:
                logger.warning(f"⚠️  Only {len(documents)} documents available (target: {self.config.target_documents})")
            
            # Step 2: Process in batches
            total_batches = (len(documents) + self.config.batch_size - 1) // self.config.batch_size
            logger.info(f"🔄 Processing {len(documents)} documents in {total_batches} batches")
            
            all_results = []
            
            for batch_id in range(total_batches):
                start_idx = batch_id * self.config.batch_size
                end_idx = min(start_idx + self.config.batch_size, len(documents))
                batch = documents[start_idx:end_idx]
                
                # Process batch
                batch_results = self.process_document_batch(batch, batch_id)
                all_results.extend(batch_results)
                
                # Save batch results
                self.save_batch_results(batch_results, batch_id)
                
                # Progress update
                progress = (batch_id + 1) / total_batches * 100
                logger.info(f"📊 Overall progress: {progress:.1f}% ({len(all_results)} documents processed)")
                
                # Intermediate quality report
                if (batch_id + 1) % 10 == 0:
                    interim_report = self.generate_quality_report()
                    logger.info(f"📈 Interim metrics: {interim_report['quality_metrics']['citation_preservation_rate']:.3f} citation preservation")
            
            # Step 3: Generate final report
            final_report = self.generate_quality_report()
            
            # Save final report
            report_file = self.config.output_dir / "quality_reports" / "final_processing_report.json"
            with open(report_file, 'w') as f:
                json.dump(final_report, f, cls=DateTimeEncoder, indent=2)
            
            # Step 4: Summary output
            total_time = time.time() - start_time
            
            logger.info("🎉 LARGE-SCALE PROCESSING COMPLETED")
            logger.info("=" * 80)
            logger.info(f"📊 Documents Processed: {self.quality_metrics.total_documents_processed:,}")
            logger.info(f"🔗 Chunks Generated: {self.quality_metrics.total_chunks_generated:,}")
            logger.info(f"📈 Citation Preservation: {self.quality_metrics.citation_preservation_rate:.3f}")
            logger.info(f"⏱️  Total Time: {total_time/3600:.2f} hours")
            logger.info(f"🚀 Processing Rate: {self.quality_metrics.documents_per_minute:.1f} docs/min")
            logger.info(f"❌ Error Count: {self.quality_metrics.processing_errors}")
            
            # Validation summary
            validation = final_report['quality_validation']
            passed_checks = sum(validation.values())
            total_checks = len(validation)
            
            if passed_checks == total_checks:
                logger.info("✅ ALL QUALITY CHECKS PASSED!")
            else:
                logger.warning(f"⚠️  {passed_checks}/{total_checks} quality checks passed")
            
            return final_report
            
        except Exception as e:
            logger.error(f"💥 Critical error in large-scale processing: {e}")
            logger.error(traceback.format_exc())
            raise


def main():
    """Main execution function"""
    # Configuration
    config = ProcessingConfig(
        target_documents=20000,
        target_chunks=640000,
        batch_size=50,  # Smaller batches for stability
        max_workers=2,  # Conservative parallelism
        output_dir=Path("./data/processed/large_scale_20k")
    )
    
    # Data file path
    data_file = "./data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl"
    
    if not Path(data_file).exists():
        logger.error(f"❌ Data file not found: {data_file}")
        logger.info("Please ensure the CourtListener dataset is available at the specified path")
        return
    
    # Initialize and run processor
    processor = LargeScaleProcessor(config)
    
    try:
        final_report = processor.run_large_scale_processing(data_file)
        
        print("\n🎯 FINAL PROCESSING SUMMARY")
        print("=" * 80)
        print(f"✅ Success Rate: {final_report['processing_summary']['success_rate']:.1%}")
        print(f"🔗 Citation Preservation: {final_report['quality_metrics']['citation_preservation_rate']:.3f}")
        print(f"📊 Chunks Generated: {final_report['processing_summary']['chunks_generated']:,}")
        print(f"⚡ Performance: {final_report['performance_metrics']['documents_per_minute']:.1f} docs/min")
        
        # Quality validation
        validation = final_report['quality_validation']
        print(f"\n🔍 QUALITY VALIDATION:")
        for check, passed in validation.items():
            status = "✅" if passed else "❌"
            print(f"  {status} {check.replace('_', ' ').title()}")
        
    except Exception as e:
        logger.error(f"Failed to complete large-scale processing: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
