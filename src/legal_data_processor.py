"""
Legal Document Processor
Main class for processing CourtListener legal documents into RAG-ready chunks
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import logging
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LegalDocument:
    """Represents a legal document with metadata"""
    id: str
    text: str
    metadata: Dict[str, Any]
    tier: int  # 1 for citation-ready, 2 for content-rich
    
    
@dataclass
class DocumentChunk:
    """Represents a chunk of a legal document"""
    chunk_id: str
    document_id: str
    text: str
    metadata: Dict[str, Any]
    chunk_index: int
    tier: int


class LegalDocumentProcessor:
    """
    Processes CourtListener legal documents for RAG system
    Implements tiered processing with citation preservation
    """
    
    def __init__(self):
        self.processed_count = 0
        self.tier1_count = 0
        self.tier2_count = 0
        self.total_chunks = 0
        self.citation_pattern = re.compile(
            r'\b\d+\s+[A-Z][a-z]+\.?\s+\d+|\b\d+\s+F\.\d+d\s+\d+|\b\d+\s+U\.S\.?\s+\d+'
        )
        
    def process_courtlistener_data(
        self, 
        input_path: str, 
        output_path: str, 
        max_documents: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Process CourtListener JSONL data into RAG-ready chunks
        
        Args:
            input_path: Path to input JSONL file
            output_path: Path to output processed chunks
            max_documents: Maximum number of documents to process (None for all)
            
        Returns:
            Dictionary with processing statistics
        """
        logger.info(f"Starting CourtListener data processing")
        logger.info(f"Input: {input_path}")
        logger.info(f"Output: {output_path}")
        
        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Process documents
        documents = self._load_and_classify_documents(input_path, max_documents)
        chunks = self._chunk_documents(documents)
        self._save_chunks(chunks, output_path)
        
        # Generate statistics
        stats = self._generate_statistics()
        logger.info(f"Processing complete: {stats}")
        
        return stats
        
    def _load_and_classify_documents(
        self, 
        input_path: str, 
        max_documents: Optional[int] = None
    ) -> List[LegalDocument]:
        """Load documents from JSONL and classify into tiers"""
        documents = []
        
        logger.info(f"Loading documents from {input_path}")
        
        with open(input_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if max_documents and len(documents) >= max_documents:
                    break
                    
                try:
                    data = json.loads(line.strip())
                    document = self._parse_document(data, str(line_num))
                    
                    if document and self._is_valid_document(document):
                        documents.append(document)
                        
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line {line_num}: {e}")
                    continue
                except Exception as e:
                    logger.error(f"Error processing line {line_num}: {e}")
                    continue
                    
        logger.info(f"Loaded {len(documents)} valid documents")
        return documents
        
    def _parse_document(self, data: Dict[str, Any], doc_id: str) -> Optional[LegalDocument]:
        """Parse raw CourtListener document data"""
        try:
            # Extract text content
            text_content = self._extract_text_content(data)
            if not text_content or len(text_content.strip()) < 100:
                return None
                
            # Extract metadata
            metadata = self._extract_metadata(data)
            
            # Classify document tier
            tier = self._classify_document_tier(metadata, text_content)
            
            # Update counters
            self.processed_count += 1
            if tier == 1:
                self.tier1_count += 1
            else:
                self.tier2_count += 1
                
            return LegalDocument(
                id=doc_id,
                text=text_content,
                metadata=metadata,
                tier=tier
            )
            
        except Exception as e:
            logger.error(f"Error parsing document {doc_id}: {e}")
            return None
            
    def _extract_text_content(self, data: Dict[str, Any]) -> str:
        """Extract text content from various fields"""
        text_fields = ['plain_text', 'html_content', 'text', 'content', 'opinion']
        
        for field in text_fields:
            if field in data and data[field]:
                content = str(data[field]).strip()
                if content and len(content) > 50:
                    # Clean the text
                    content = self._clean_text(content)
                    return content
                    
        return ""
        
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove HTML tags if present
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        # Remove excessive newlines but preserve paragraph structure
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
        
    def _extract_metadata(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from document"""
        metadata = {}
        
        # Basic fields
        metadata_fields = {
            'case_name': ['case_name', 'name', 'title'],
            'court': ['court', 'court_name'],
            'date_filed': ['date_filed', 'filed_date', 'date'],
            'jurisdiction': ['jurisdiction'],
            'opinion_type': ['opinion_type', 'type'],
            'docket_number': ['docket_number', 'docket'],
            'judges': ['judges', 'author'],
            'citation': ['citation', 'citations']
        }
        
        for meta_key, possible_fields in metadata_fields.items():
            for field in possible_fields:
                if field in data and data[field]:
                    metadata[meta_key] = str(data[field]).strip()
                    break
                    
        # Add processing metadata
        metadata['processed_at'] = datetime.now().isoformat()
        metadata['source'] = 'courtlistener'
        
        return metadata
        
    def _classify_document_tier(self, metadata: Dict[str, Any], text: str) -> int:
        """
        Classify document into tier based on metadata completeness
        Tier 1: Citation-ready (complete metadata)
        Tier 2: Content-rich (substantial text, limited metadata)
        """
        required_fields = ['case_name', 'court', 'date_filed']
        metadata_score = sum(1 for field in required_fields if metadata.get(field))
        
        # Additional quality indicators
        has_citation = bool(metadata.get('citation'))
        has_docket = bool(metadata.get('docket_number'))
        text_quality = len(text) > 1000 and self.citation_pattern.search(text)
        
        # Tier 1: High metadata completeness
        if metadata_score >= 2 and (has_citation or has_docket or text_quality):
            return 1
            
        # Tier 2: Good content, less complete metadata
        return 2
        
    def _is_valid_document(self, document: LegalDocument) -> bool:
        """Validate document quality"""
        # Minimum text length
        if len(document.text) < 100:
            return False
            
        # Maximum text length (avoid extremely long documents)
        if len(document.text) > 100000:
            return False
            
        # Check for basic legal content indicators
        legal_indicators = [
            'court', 'case', 'plaintiff', 'defendant', 'appeal',
            'judgment', 'ruling', 'opinion', 'decision', 'law'
        ]
        
        text_lower = document.text.lower()
        indicator_count = sum(1 for indicator in legal_indicators if indicator in text_lower)
        
        return indicator_count >= 2
        
    def _chunk_documents(self, documents: List[LegalDocument]) -> List[DocumentChunk]:
        """Split documents into chunks while preserving context"""
        chunks = []
        
        logger.info(f"Chunking {len(documents)} documents")
        
        for document in documents:
            doc_chunks = self._chunk_single_document(document)
            chunks.extend(doc_chunks)
            
        logger.info(f"Generated {len(chunks)} chunks")
        self.total_chunks = len(chunks)
        return chunks
        
    def _chunk_single_document(self, document: LegalDocument) -> List[DocumentChunk]:
        """Chunk a single document into overlapping segments"""
        text = document.text
        chunks = []
        
        # Simple sentence-based chunking (can be enhanced with legal-aware splitting)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunk_size = 800  # target words per chunk
        chunk_overlap = 150  # overlap words
        
        current_chunk = []
        current_length = 0
        chunk_index = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            # If adding this sentence would exceed chunk size, create a chunk
            if current_length + sentence_length > chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunk = self._create_chunk(document, chunk_text, chunk_index)
                chunks.append(chunk)
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-chunk_overlap//20:] if current_chunk else []
                current_chunk = overlap_sentences
                current_length = sum(len(s.split()) for s in current_chunk)
                chunk_index += 1
                
            current_chunk.append(sentence)
            current_length += sentence_length
            
        # Add the final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunk = self._create_chunk(document, chunk_text, chunk_index)
            chunks.append(chunk)
            
        return chunks
        
    def _create_chunk(
        self, 
        document: LegalDocument, 
        chunk_text: str, 
        chunk_index: int
    ) -> DocumentChunk:
        """Create a DocumentChunk with metadata"""
        chunk_id = f"{document.id}_chunk_{chunk_index}"
        
        # Enhance chunk metadata
        chunk_metadata = document.metadata.copy()
        chunk_metadata.update({
            'chunk_index': chunk_index,
            'chunk_length': len(chunk_text),
            'word_count': len(chunk_text.split()),
            'has_citations': bool(self.citation_pattern.search(chunk_text)),
            'tier': document.tier
        })
        
        return DocumentChunk(
            chunk_id=chunk_id,
            document_id=document.id,
            text=chunk_text,
            metadata=chunk_metadata,
            chunk_index=chunk_index,
            tier=document.tier
        )
        
    def _save_chunks(self, chunks: List[DocumentChunk], output_path: str):
        """Save processed chunks to JSONL file"""
        logger.info(f"Saving {len(chunks)} chunks to {output_path}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                chunk_data = {
                    'chunk_id': chunk.chunk_id,
                    'document_id': chunk.document_id,
                    'text': chunk.text,
                    'metadata': chunk.metadata,
                    'chunk_index': chunk.chunk_index,
                    'tier': chunk.tier
                }
                f.write(json.dumps(chunk_data, ensure_ascii=False) + '\n')
                
        logger.info(f"Chunks saved successfully")
        
    def _generate_statistics(self) -> Dict[str, Any]:
        """Generate processing statistics"""
        return {
            'total_documents': self.processed_count,
            'tier1_documents': self.tier1_count,
            'tier2_documents': self.tier2_count,
            'total_chunks': self.total_chunks,
            'avg_chunks_per_document': round(self.total_chunks / max(self.processed_count, 1), 2),
            'tier1_percentage': round((self.tier1_count / max(self.processed_count, 1)) * 100, 2),
            'tier2_percentage': round((self.tier2_count / max(self.processed_count, 1)) * 100, 2),
            'processing_timestamp': datetime.now().isoformat()
        }
