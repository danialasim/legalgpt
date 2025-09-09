"""
Tiered Document Processing System
Main orchestrator for processing legal documents through tier-aware pipelines
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import json
from datetime import datetime

from .document_schema import DocumentMetadata, DocumentTier, validate_courtlistener_document
from .metadata_extractor import MetadataExtractor, ExtractionConfig
from .tiered_processor import LegalTextChunker, ChunkingConfig, ChunkingStrategy, ProcessedChunk
from .enrichment_pipeline import MetadataEnrichmentPipeline, EnrichmentConfig

logger = logging.getLogger(__name__)


@dataclass
class ProcessingStats:
    """Statistics for a processing run"""
    total_documents: int = 0
    tier_1_documents: int = 0
    tier_2_documents: int = 0
    total_chunks: int = 0
    avg_chunks_per_document: float = 0.0
    avg_completeness_score: float = 0.0
    processing_time_seconds: float = 0.0
    error_count: int = 0


@dataclass
class ProcessedDocument:
    """Complete processed document with all enhancements"""
    document_id: str
    original_text: str
    metadata: DocumentMetadata
    chunks: List[ProcessedChunk]
    enriched_metadata: Dict[str, Any]
    processing_tier: DocumentTier
    processing_timestamp: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        def serialize_value(value):
            """Helper to serialize complex objects"""
            from datetime import datetime, date
            
            if value is None:
                return None
            elif isinstance(value, (datetime, date)):
                return value.isoformat()
            elif hasattr(value, 'dict'):
                return value.dict()
            elif hasattr(value, 'isoformat'):  # Additional datetime/date objects
                return value.isoformat()
            elif isinstance(value, list):
                return [serialize_value(item) for item in value]
            elif isinstance(value, dict):
                return {k: serialize_value(v) for k, v in value.items()}
            elif hasattr(value, '__dict__'):
                # Handle dataclass or other objects with __dict__
                return {k: serialize_value(v) for k, v in value.__dict__.items()}
            else:
                try:
                    # Try to convert to a basic type
                    return str(value)
                except:
                    return str(type(value))
        
        return {
            'document_id': self.document_id,
            'original_text': self.original_text,
            'metadata': serialize_value(self.metadata),
            'chunks': [
                {
                    'chunk_id': chunk.chunk_id,
                    'text': chunk.text,
                    'token_count': chunk.token_count,
                    'chunk_index': chunk.chunk_index,
                    'citations': [serialize_value(c) for c in chunk.citations],
                    'legal_concepts': chunk.legal_concepts,
                    'section_type': chunk.section_type,
                    'chunk_type': chunk.chunk_type,
                    'content_density': chunk.content_density,
                    'citation_density': chunk.citation_density,
                    'legal_term_density': chunk.legal_term_density,
                    'parent_document_id': chunk.parent_document_id,
                    'prev_chunk_id': chunk.prev_chunk_id,
                    'next_chunk_id': chunk.next_chunk_id
                }
                for chunk in self.chunks
            ],
            'enriched_metadata': serialize_value(self.enriched_metadata),
            'processing_tier': str(self.processing_tier),
            'processing_timestamp': self.processing_timestamp.isoformat()
        }


class TieredDocumentProcessor:
    """
    Main processor for handling tiered document processing
    Orchestrates metadata extraction, chunking, and enrichment based on document tier
    """
    
    def __init__(
        self,
        extraction_config: Optional[ExtractionConfig] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        enrichment_config: Optional[EnrichmentConfig] = None
    ):
        # Initialize configurations with defaults
        self.extraction_config = extraction_config or ExtractionConfig()
        self.chunking_config = chunking_config or ChunkingConfig()
        self.enrichment_config = enrichment_config or EnrichmentConfig()
        
        # Initialize processors
        self.metadata_extractor = MetadataExtractor(self.extraction_config)
        self.text_chunker = LegalTextChunker(self.chunking_config)
        self.enrichment_pipeline = MetadataEnrichmentPipeline(self.enrichment_config)
        
        # Processing statistics
        self.stats = ProcessingStats()
    
    def process_document(
        self, 
        text: str, 
        raw_metadata: Dict[str, Any],
        override_tier: Optional[DocumentTier] = None
    ) -> ProcessedDocument:
        """
        Process a single document through the complete tiered pipeline
        
        Args:
            text: Document text content
            raw_metadata: Raw metadata dictionary
            override_tier: Optional tier override for testing
            
        Returns:
            Complete processed document
        """
        start_time = datetime.now()
        
        try:
            # Step 1: Extract and validate metadata
            logger.info(f"Processing document: {raw_metadata.get('document_id', 'unknown')}")
            
            enhanced_metadata = self.metadata_extractor.extract_metadata(text, raw_metadata)
            
            # Override tier if specified (for testing)
            if override_tier:
                enhanced_metadata.tier = override_tier
            
            logger.info(f"Document classified as {enhanced_metadata.tier} (completeness: {enhanced_metadata.metadata_completeness:.2f})")
            
            # Step 2: Apply tier-specific chunking strategy
            chunking_strategy = self._determine_chunking_strategy(enhanced_metadata.tier)
            chunks = self.text_chunker.chunk_document(text, enhanced_metadata, chunking_strategy)
            
            logger.info(f"Created {len(chunks)} chunks using {chunking_strategy.value} strategy")
            
            # Step 3: Enrich metadata with legal-specific insights
            enriched_metadata = self.enrichment_pipeline.enrich_document_metadata(
                text, enhanced_metadata, chunks
            )
            
            # Step 4: Create processed document
            processed_doc = ProcessedDocument(
                document_id=enhanced_metadata.document_id,
                original_text=text,
                metadata=enhanced_metadata,
                chunks=chunks,
                enriched_metadata=enriched_metadata,
                processing_tier=enhanced_metadata.tier,
                processing_timestamp=start_time
            )
            
            # Update statistics
            self._update_stats(processed_doc, start_time)
            
            logger.info(f"Successfully processed document {enhanced_metadata.document_id}")
            return processed_doc
            
        except Exception as e:
            self.stats.error_count += 1
            logger.error(f"Error processing document: {e}")
            raise
    
    def process_documents_batch(
        self, 
        documents: List[Tuple[str, Dict[str, Any]]],
        save_results: bool = False,
        output_dir: Optional[Path] = None
    ) -> List[ProcessedDocument]:
        """
        Process a batch of documents
        
        Args:
            documents: List of (text, metadata) tuples
            save_results: Whether to save results to disk
            output_dir: Directory to save results
            
        Returns:
            List of processed documents
        """
        logger.info(f"Processing batch of {len(documents)} documents")
        
        processed_docs = []
        
        for i, (text, raw_metadata) in enumerate(documents):
            try:
                processed_doc = self.process_document(text, raw_metadata)
                processed_docs.append(processed_doc)
                
                if save_results and output_dir:
                    self._save_processed_document(processed_doc, output_dir)
                
                # Log progress
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(documents)} documents")
                    
            except Exception as e:
                logger.error(f"Failed to process document {i}: {e}")
                continue
        
        # Generate final statistics
        self._finalize_stats(processed_docs)
        
        logger.info(f"Batch processing complete. Processed {len(processed_docs)}/{len(documents)} documents")
        return processed_docs
    
    def analyze_processing_quality(self, processed_docs: List[ProcessedDocument]) -> Dict[str, Any]:
        """
        Analyze the quality of processed documents
        
        Args:
            processed_docs: List of processed documents
            
        Returns:
            Quality analysis report
        """
        if not processed_docs:
            return {'error': 'No documents to analyze'}
        
        # Tier distribution
        tier_counts = {}
        for doc in processed_docs:
            tier = str(doc.processing_tier)
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
        
        # Chunking statistics
        chunk_stats = {
            'total_chunks': sum(len(doc.chunks) for doc in processed_docs),
            'avg_chunks_per_doc': sum(len(doc.chunks) for doc in processed_docs) / len(processed_docs),
            'avg_tokens_per_chunk': 0,
            'citation_density_by_tier': {},
            'legal_term_density_by_tier': {}
        }
        
        # Calculate averages by tier
        tier_chunk_data = {}
        for doc in processed_docs:
            tier = str(doc.processing_tier)
            if tier not in tier_chunk_data:
                tier_chunk_data[tier] = {'chunks': [], 'citation_densities': [], 'legal_term_densities': []}
            
            tier_chunk_data[tier]['chunks'].extend(doc.chunks)
            tier_chunk_data[tier]['citation_densities'].extend([c.citation_density for c in doc.chunks])
            tier_chunk_data[tier]['legal_term_densities'].extend([c.legal_term_density for c in doc.chunks])
        
        for tier, data in tier_chunk_data.items():
            if data['chunks']:
                chunk_stats['citation_density_by_tier'][tier] = sum(data['citation_densities']) / len(data['citation_densities'])
                chunk_stats['legal_term_density_by_tier'][tier] = sum(data['legal_term_densities']) / len(data['legal_term_densities'])
        
        # Overall token statistics
        all_chunks = [chunk for doc in processed_docs for chunk in doc.chunks]
        if all_chunks:
            chunk_stats['avg_tokens_per_chunk'] = sum(c.token_count for c in all_chunks) / len(all_chunks)
        
        # Metadata quality
        metadata_quality = {
            'avg_completeness': sum(doc.metadata.metadata_completeness for doc in processed_docs) / len(processed_docs),
            'completeness_by_tier': {}
        }
        
        tier_completeness = {}
        for doc in processed_docs:
            tier = str(doc.processing_tier)
            if tier not in tier_completeness:
                tier_completeness[tier] = []
            tier_completeness[tier].append(doc.metadata.metadata_completeness)
        
        for tier, completeness_scores in tier_completeness.items():
            metadata_quality['completeness_by_tier'][tier] = sum(completeness_scores) / len(completeness_scores)
        
        # Enrichment statistics
        enrichment_stats = {
            'documents_with_entities': 0,
            'documents_with_issues': 0,
            'documents_with_precedents': 0,
            'avg_entities_per_doc': 0,
            'avg_issues_per_doc': 0,
            'avg_precedents_per_doc': 0
        }
        
        entity_counts = []
        issue_counts = []
        precedent_counts = []
        
        for doc in processed_docs:
            enriched = doc.enriched_metadata
            
            if 'legal_entities' in enriched and enriched['legal_entities']:
                enrichment_stats['documents_with_entities'] += 1
                entity_counts.append(len(enriched['legal_entities']))
            
            if 'legal_issues' in enriched and enriched['legal_issues']:
                enrichment_stats['documents_with_issues'] += 1
                issue_counts.append(len(enriched['legal_issues']))
            
            if 'precedent_relationships' in enriched and enriched['precedent_relationships']:
                enrichment_stats['documents_with_precedents'] += 1
                precedent_counts.append(len(enriched['precedent_relationships']))
        
        if entity_counts:
            enrichment_stats['avg_entities_per_doc'] = sum(entity_counts) / len(entity_counts)
        if issue_counts:
            enrichment_stats['avg_issues_per_doc'] = sum(issue_counts) / len(issue_counts)
        if precedent_counts:
            enrichment_stats['avg_precedents_per_doc'] = sum(precedent_counts) / len(precedent_counts)
        
        return {
            'document_count': len(processed_docs),
            'tier_distribution': tier_counts,
            'chunking_statistics': chunk_stats,
            'metadata_quality': metadata_quality,
            'enrichment_statistics': enrichment_stats,
            'processing_stats': self.stats.__dict__,
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def _determine_chunking_strategy(self, tier: DocumentTier) -> ChunkingStrategy:
        """Determine chunking strategy based on document tier"""
        if tier == DocumentTier.TIER_1:
            return ChunkingStrategy.CITATION_AWARE
        else:
            return ChunkingStrategy.CONTENT_RICH
    
    def _update_stats(self, processed_doc: ProcessedDocument, start_time: datetime):
        """Update processing statistics"""
        self.stats.total_documents += 1
        
        if processed_doc.processing_tier == DocumentTier.TIER_1:
            self.stats.tier_1_documents += 1
        else:
            self.stats.tier_2_documents += 1
        
        self.stats.total_chunks += len(processed_doc.chunks)
        
        # Update averages (running averages)
        n = self.stats.total_documents
        
        # Update average completeness
        new_completeness = processed_doc.metadata.metadata_completeness
        self.stats.avg_completeness_score = (
            (self.stats.avg_completeness_score * (n - 1) + new_completeness) / n
        )
        
        # Update average chunks per document
        self.stats.avg_chunks_per_document = self.stats.total_chunks / n
        
        # Update processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        self.stats.processing_time_seconds += processing_time
    
    def _finalize_stats(self, processed_docs: List[ProcessedDocument]):
        """Finalize statistics after batch processing"""
        if processed_docs:
            self.stats.total_documents = len(processed_docs)
            self.stats.avg_completeness_score = sum(
                doc.metadata.metadata_completeness for doc in processed_docs
            ) / len(processed_docs)
    
    def _save_processed_document(self, processed_doc: ProcessedDocument, output_dir: Path):
        """Save processed document to disk"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save main document
        doc_file = output_dir / f"{processed_doc.document_id}.json"
        with open(doc_file, 'w', encoding='utf-8') as f:
            json.dump(processed_doc.to_dict(), f, indent=2, ensure_ascii=False)
        
        # Save chunks separately for easier access
        chunks_dir = output_dir / "chunks"
        chunks_dir.mkdir(exist_ok=True)
        
        for chunk in processed_doc.chunks:
            chunk_file = chunks_dir / f"{chunk.chunk_id}.json"
            chunk_data = {
                'chunk_id': chunk.chunk_id,
                'parent_document_id': chunk.parent_document_id,
                'text': chunk.text,
                'token_count': chunk.token_count,
                'chunk_index': chunk.chunk_index,
                'citations': [c.dict() if hasattr(c, 'dict') else str(c) for c in chunk.citations],
                'legal_concepts': chunk.legal_concepts,
                'section_type': chunk.section_type,
                'content_density': chunk.content_density,
                'citation_density': chunk.citation_density,
                'legal_term_density': chunk.legal_term_density
            }
            
            with open(chunk_file, 'w', encoding='utf-8') as f:
                json.dump(chunk_data, f, indent=2, ensure_ascii=False)
    
    def get_processing_stats(self) -> ProcessingStats:
        """Get current processing statistics"""
        return self.stats
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.stats = ProcessingStats()
