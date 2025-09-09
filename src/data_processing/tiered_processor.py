"""
Tiered Document Processing Pipeline for Legal Documents
Handles different processing strategies based on document tier classification
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import tiktoken
from datetime import datetime

from .document_schema import DocumentMetadata, DocumentTier, LegalCitation
from .metadata_extractor import MetadataExtractor, ExtractionConfig

logger = logging.getLogger(__name__)


class ChunkingStrategy(Enum):
    """Document chunking strategies"""
    CITATION_AWARE = "citation_aware"  # For Tier 1 documents
    CONTENT_RICH = "content_rich"      # For Tier 2 documents
    HYBRID = "hybrid"                  # Adaptive strategy


@dataclass
class ChunkingConfig:
    """Configuration for document chunking"""
    # Token limits
    min_chunk_tokens: int = 256
    max_chunk_tokens: int = 1024
    target_chunk_tokens: int = 512
    overlap_tokens: int = 50
    
    # Legal-specific settings
    preserve_citations: bool = True
    preserve_legal_structure: bool = True
    respect_paragraph_boundaries: bool = True
    keep_section_headers: bool = True
    
    # Citation handling
    extract_inline_citations: bool = True
    maintain_citation_context: bool = True
    citation_window_tokens: int = 100  # Context around citations
    
    # Quality controls
    min_meaningful_content: int = 50   # Minimum meaningful characters
    max_redundancy_ratio: float = 0.8  # Maximum repeated content ratio


@dataclass
class ProcessedChunk:
    """A processed document chunk with metadata"""
    chunk_id: str
    text: str
    token_count: int
    chunk_index: int
    parent_document_id: str
    content_density: float
    citation_density: float
    legal_term_density: float
    
    # Legal-specific metadata
    citations: List[LegalCitation]
    legal_concepts: List[str]
    
    # Optional fields (with defaults)
    section_type: Optional[str] = None  # "opinion", "dissent", "facts", etc.
    chunk_type: Optional[str] = None  # "citation_context", "content_rich", "content_fill", etc.
    
    # Relationships (optional)
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None


class LegalTextChunker:
    """Legal-aware text chunking with citation preservation"""
    
    def __init__(self, config: ChunkingConfig):
        self.config = config
        self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
        
        # Legal document structure patterns
        self.SECTION_PATTERNS = {
            'opinion': r'(?:OPINION|MAJORITY\s+OPINION|PER\s+CURIAM)',
            'dissent': r'(?:DISSENT|DISSENTING\s+OPINION)',
            'concur': r'(?:CONCUR|CONCURRING\s+OPINION)',
            'facts': r'(?:FACTS?|BACKGROUND|PROCEDURAL\s+HISTORY)',
            'holding': r'(?:HELD|HOLDING|CONCLUSION)',
            'analysis': r'(?:ANALYSIS|DISCUSSION|REASONING)',
            'disposition': r'(?:DISPOSITION|JUDGMENT|ORDER)'
        }
        
        # Citation patterns for preservation
        self.CITATION_PATTERNS = [
            r'\b\d+\s+U\.S\.\s+\d+',           # U.S. Reports
            r'\b\d+\s+S\.\s*Ct\.\s+\d+',       # Supreme Court Reporter
            r'\b\d+\s+F\.\s*\d*d?\s+\d+',      # Federal Reporter
            r'\b\d+\s+[A-Z][a-z]+\.?\s*\d*d?\s+\d+',  # State reporters
            r'\(\d{4}\)',                       # Year citations
            r'(?:Id\.|Ibid\.)',                 # Short citations
        ]
        
        # Legal terms for density calculation
        self.LEGAL_TERMS = {
            'procedural': ['motion', 'discovery', 'deposition', 'subpoena', 'jurisdiction'],
            'substantive': ['contract', 'tort', 'negligence', 'liability', 'damages'],
            'constitutional': ['amendment', 'due process', 'equal protection', 'commerce clause'],
            'evidentiary': ['evidence', 'hearsay', 'relevance', 'probative', 'prejudicial'],
            'appellate': ['appeal', 'reverse', 'affirm', 'remand', 'certiorari']
        }
    
    def chunk_document(
        self, 
        text: str, 
        metadata: DocumentMetadata,
        strategy: ChunkingStrategy = None
    ) -> List[ProcessedChunk]:
        """
        Chunk document using appropriate strategy based on tier
        
        Args:
            text: Document text content
            metadata: Document metadata
            strategy: Override chunking strategy
            
        Returns:
            List of processed chunks
        """
        # Determine strategy based on tier if not specified
        if strategy is None:
            if metadata.tier == DocumentTier.TIER_1:
                strategy = ChunkingStrategy.CITATION_AWARE
            else:
                strategy = ChunkingStrategy.CONTENT_RICH
        
        logger.info(f"Chunking document {metadata.document_id} using {strategy.value} strategy")
        
        # Preprocess text
        processed_text = self._preprocess_text(text)
        
        # Extract document structure
        structure = self._analyze_document_structure(processed_text)
        
        # Apply chunking strategy
        if strategy == ChunkingStrategy.CITATION_AWARE:
            chunks = self._citation_aware_chunking(processed_text, structure, metadata)
        elif strategy == ChunkingStrategy.CONTENT_RICH:
            chunks = self._content_rich_chunking(processed_text, structure, metadata)
        else:  # HYBRID
            chunks = self._hybrid_chunking(processed_text, structure, metadata)
        
        # Post-process and enrich chunks
        enriched_chunks = self._enrich_chunks(chunks, metadata)
        
        logger.info(f"Created {len(enriched_chunks)} chunks for document {metadata.document_id}")
        return enriched_chunks
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and prepare text for chunking"""
        # Always perform basic text cleaning for legal documents
        
        # Normalize whitespace but preserve legal formatting
        text = re.sub(r'\r\n', '\n', text)  # Normalize line endings
        text = re.sub(r'\n{3,}', '\n\n', text)  # Limit excessive newlines
        text = re.sub(r'[ \t]+', ' ', text)  # Normalize spaces and tabs
        
        # Preserve important legal formatting
        text = re.sub(r'\n\s*(\d+\.?\s)', r'\n\1', text)  # Preserve numbered lists
        text = re.sub(r'\n\s*([A-Z]+\.?\s)', r'\n\1', text)  # Preserve section headers
        
        return text.strip()
    
    def _analyze_document_structure(self, text: str) -> Dict[str, Any]:
        """Analyze document structure for intelligent chunking"""
        structure = {
            'sections': [],
            'citations': [],
            'paragraphs': [],
            'total_tokens': len(self.tokenizer.encode(text))
        }
        
        # Find sections
        for section_type, pattern in self.SECTION_PATTERNS.items():
            matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
            for match in matches:
                structure['sections'].append({
                    'type': section_type,
                    'start': match.start(),
                    'end': match.end(),
                    'text': match.group()
                })
        
        # Find citations
        for pattern in self.CITATION_PATTERNS:
            matches = list(re.finditer(pattern, text))
            for match in matches:
                structure['citations'].append({
                    'start': match.start(),
                    'end': match.end(),
                    'text': match.group(),
                    'type': self._classify_citation_type(match.group())
                })
        
        # Find paragraph boundaries
        paragraphs = text.split('\n\n')
        current_pos = 0
        for para in paragraphs:
            if para.strip():
                structure['paragraphs'].append({
                    'start': current_pos,
                    'end': current_pos + len(para),
                    'text': para.strip(),
                    'tokens': len(self.tokenizer.encode(para))
                })
            current_pos += len(para) + 2  # +2 for \n\n
        
        return structure
    
    def _citation_aware_chunking(
        self, 
        text: str, 
        structure: Dict[str, Any], 
        metadata: DocumentMetadata
    ) -> List[Dict[str, Any]]:
        """
        Citation-aware chunking for Tier 1 documents
        Prioritizes keeping citations with their context
        """
        chunks = []
        current_pos = 0
        chunk_id = 0
        
        # Sort citations by position
        citations = sorted(structure['citations'], key=lambda x: x['start'])
        
        for citation in citations:
            # Calculate context window around citation
            context_start = max(0, citation['start'] - self.config.citation_window_tokens * 4)  # Rough char estimate
            context_end = min(len(text), citation['end'] + self.config.citation_window_tokens * 4)
            
            # Find paragraph boundaries within context
            context_text = text[context_start:context_end]
            
            # Ensure we don't break mid-sentence
            chunk_start = self._find_sentence_boundary(text, context_start, backward=True)
            chunk_end = self._find_sentence_boundary(text, context_end, backward=False)
            
            chunk_text = text[chunk_start:chunk_end]
            chunk_tokens = len(self.tokenizer.encode(chunk_text))
            
            # Adjust chunk size if needed
            if chunk_tokens > self.config.max_chunk_tokens:
                chunk_text, chunk_end = self._trim_chunk_to_size(
                    text, chunk_start, chunk_end, self.config.max_chunk_tokens
                )
            elif chunk_tokens < self.config.min_chunk_tokens:
                chunk_text, chunk_end = self._expand_chunk_to_size(
                    text, chunk_start, chunk_end, self.config.target_chunk_tokens
                )
            
            chunks.append({
                'chunk_id': f"{metadata.document_id}_chunk_{chunk_id}",
                'text': chunk_text,
                'start_pos': chunk_start,
                'end_pos': chunk_end,
                'token_count': len(self.tokenizer.encode(chunk_text)),
                'chunk_index': chunk_id,
                'primary_citation': citation,
                'chunk_type': 'citation_context'
            })
            
            current_pos = chunk_end
            chunk_id += 1
        
        # Fill gaps between citation chunks with content chunks
        chunks = self._fill_content_gaps(text, chunks, metadata, chunk_id)
        
        return sorted(chunks, key=lambda x: x['start_pos'])
    
    def _content_rich_chunking(
        self, 
        text: str, 
        structure: Dict[str, Any], 
        metadata: DocumentMetadata
    ) -> List[Dict[str, Any]]:
        """
        Content-rich chunking for Tier 2 documents
        Prioritizes semantic coherence and content completeness
        """
        chunks = []
        chunk_id = 0
        
        # Group paragraphs into semantically coherent chunks
        current_chunk_paras = []
        current_chunk_tokens = 0
        
        for para in structure['paragraphs']:
            para_tokens = para['tokens']
            
            # Check if adding this paragraph would exceed limits
            if (current_chunk_tokens + para_tokens > self.config.max_chunk_tokens and 
                current_chunk_paras):
                
                # Create chunk from current paragraphs
                chunk_text = '\n\n'.join([p['text'] for p in current_chunk_paras])
                chunks.append({
                    'chunk_id': f"{metadata.document_id}_chunk_{chunk_id}",
                    'text': chunk_text,
                    'start_pos': current_chunk_paras[0]['start'],
                    'end_pos': current_chunk_paras[-1]['end'],
                    'token_count': current_chunk_tokens,
                    'chunk_index': chunk_id,
                    'paragraphs': len(current_chunk_paras),
                    'chunk_type': 'content_semantic'
                })
                
                # Start new chunk
                current_chunk_paras = [para]
                current_chunk_tokens = para_tokens
                chunk_id += 1
            else:
                current_chunk_paras.append(para)
                current_chunk_tokens += para_tokens
        
        # Handle remaining paragraphs
        if current_chunk_paras:
            chunk_text = '\n\n'.join([p['text'] for p in current_chunk_paras])
            chunks.append({
                'chunk_id': f"{metadata.document_id}_chunk_{chunk_id}",
                'text': chunk_text,
                'start_pos': current_chunk_paras[0]['start'],
                'end_pos': current_chunk_paras[-1]['end'],
                'token_count': current_chunk_tokens,
                'chunk_index': chunk_id,
                'paragraphs': len(current_chunk_paras),
                'chunk_type': 'content_semantic'
            })
        
        return chunks
    
    def _hybrid_chunking(
        self, 
        text: str, 
        structure: Dict[str, Any], 
        metadata: DocumentMetadata
    ) -> List[Dict[str, Any]]:
        """
        Hybrid chunking strategy combining citation-aware and content-rich approaches
        """
        # Start with citation-aware chunking
        citation_chunks = self._citation_aware_chunking(text, structure, metadata)
        
        # Analyze gaps and apply content-rich chunking where appropriate
        final_chunks = []
        
        for i, chunk in enumerate(citation_chunks):
            final_chunks.append(chunk)
            
            # Check gap to next chunk
            if i < len(citation_chunks) - 1:
                next_chunk = citation_chunks[i + 1]
                gap_start = chunk['end_pos']
                gap_end = next_chunk['start_pos']
                gap_text = text[gap_start:gap_end]
                gap_tokens = len(self.tokenizer.encode(gap_text))
                
                # If gap is substantial, create content chunk
                if gap_tokens > self.config.min_chunk_tokens:
                    gap_chunks = self._content_rich_chunking(
                        gap_text, 
                        self._analyze_document_structure(gap_text),
                        metadata
                    )
                    
                    # Adjust positions and IDs
                    for j, gap_chunk in enumerate(gap_chunks):
                        gap_chunk['start_pos'] += gap_start
                        gap_chunk['end_pos'] += gap_start
                        gap_chunk['chunk_id'] = f"{metadata.document_id}_gap_{i}_{j}"
                        gap_chunk['chunk_type'] = 'content_gap'
                    
                    final_chunks.extend(gap_chunks)
        
        return sorted(final_chunks, key=lambda x: x['start_pos'])
    
    def _enrich_chunks(
        self, 
        chunks: List[Dict[str, Any]], 
        metadata: DocumentMetadata
    ) -> List[ProcessedChunk]:
        """Enrich chunks with legal-specific metadata and analysis"""
        enriched_chunks = []
        
        for i, chunk in enumerate(chunks):
            # Extract citations from chunk text
            chunk_citations = self._extract_chunk_citations(chunk['text'])
            
            # Extract legal concepts
            legal_concepts = self._extract_legal_concepts(chunk['text'])
            
            # Classify section type
            section_type = self._classify_section_type(chunk['text'])
            
            # Extract chunk type from the chunk dictionary
            chunk_type = chunk.get('chunk_type', 'unknown')
            
            # Calculate quality metrics
            content_density = self._calculate_content_density(chunk['text'])
            citation_density = len(chunk_citations) / max(chunk['token_count'], 1)
            legal_term_density = self._calculate_legal_term_density(chunk['text'])
            
            # Create relationships
            prev_chunk_id = chunks[i-1]['chunk_id'] if i > 0 else None
            next_chunk_id = chunks[i+1]['chunk_id'] if i < len(chunks) - 1 else None
            
            enriched_chunk = ProcessedChunk(
                chunk_id=chunk['chunk_id'],
                text=chunk['text'],
                token_count=chunk['token_count'],
                chunk_index=chunk['chunk_index'],
                citations=chunk_citations,
                legal_concepts=legal_concepts,
                section_type=section_type,
                chunk_type=chunk_type,
                parent_document_id=metadata.document_id,
                prev_chunk_id=prev_chunk_id,
                next_chunk_id=next_chunk_id,
                content_density=content_density,
                citation_density=citation_density,
                legal_term_density=legal_term_density
            )
            
            enriched_chunks.append(enriched_chunk)
        
        return enriched_chunks
    
    # Helper methods
    def _find_sentence_boundary(self, text: str, pos: int, backward: bool = True) -> int:
        """Find the nearest sentence boundary"""
        if backward:
            # Look backward for sentence end
            for i in range(pos, max(0, pos - 200), -1):
                if text[i] in '.!?':
                    # Make sure it's not an abbreviation
                    if i + 1 < len(text) and text[i + 1].isspace():
                        return i + 1
            return max(0, pos - 100)  # Fallback
        else:
            # Look forward for sentence end
            for i in range(pos, min(len(text), pos + 200)):
                if text[i] in '.!?':
                    if i + 1 < len(text) and text[i + 1].isspace():
                        return i + 1
            return min(len(text), pos + 100)  # Fallback
    
    def _trim_chunk_to_size(self, text: str, start: int, end: int, max_tokens: int) -> Tuple[str, int]:
        """Trim chunk to maximum token size"""
        chunk_text = text[start:end]
        
        while len(self.tokenizer.encode(chunk_text)) > max_tokens and len(chunk_text) > 100:
            # Remove from the end, respecting sentence boundaries
            new_end = self._find_sentence_boundary(chunk_text, len(chunk_text) - 50, backward=True)
            chunk_text = chunk_text[:new_end]
        
        return chunk_text, start + len(chunk_text)
    
    def _expand_chunk_to_size(self, text: str, start: int, end: int, target_tokens: int) -> Tuple[str, int]:
        """Expand chunk to target token size"""
        chunk_text = text[start:end]
        current_tokens = len(self.tokenizer.encode(chunk_text))
        
        if current_tokens >= target_tokens:
            return chunk_text, end
        
        # Try to expand forward
        expand_end = min(len(text), end + (target_tokens - current_tokens) * 4)  # Rough estimate
        expand_end = self._find_sentence_boundary(text, expand_end, backward=False)
        
        return text[start:expand_end], expand_end
    
    def _fill_content_gaps(
        self, 
        text: str, 
        chunks: List[Dict[str, Any]], 
        metadata: DocumentMetadata, 
        start_chunk_id: int
    ) -> List[Dict[str, Any]]:
        """Fill gaps between citation chunks with content chunks"""
        if not chunks:
            return chunks
        
        filled_chunks = []
        current_pos = 0
        chunk_id = start_chunk_id
        
        for chunk in sorted(chunks, key=lambda x: x['start_pos']):
            # Fill gap before this chunk
            if current_pos < chunk['start_pos']:
                gap_text = text[current_pos:chunk['start_pos']]
                gap_tokens = len(self.tokenizer.encode(gap_text))
                
                if gap_tokens >= self.config.min_chunk_tokens:
                    filled_chunks.append({
                        'chunk_id': f"{metadata.document_id}_content_{chunk_id}",
                        'text': gap_text.strip(),
                        'start_pos': current_pos,
                        'end_pos': chunk['start_pos'],
                        'token_count': gap_tokens,
                        'chunk_index': chunk_id,
                        'chunk_type': 'content_fill'
                    })
                    chunk_id += 1
            
            filled_chunks.append(chunk)
            current_pos = chunk['end_pos']
        
        # Fill final gap
        if current_pos < len(text):
            gap_text = text[current_pos:]
            gap_tokens = len(self.tokenizer.encode(gap_text))
            
            if gap_tokens >= self.config.min_chunk_tokens:
                filled_chunks.append({
                    'chunk_id': f"{metadata.document_id}_content_{chunk_id}",
                    'text': gap_text.strip(),
                    'start_pos': current_pos,
                    'end_pos': len(text),
                    'token_count': gap_tokens,
                    'chunk_index': chunk_id,
                    'chunk_type': 'content_fill'
                })
        
        return filled_chunks
    
    def _classify_citation_type(self, citation_text: str) -> str:
        """Classify type of legal citation"""
        if 'U.S.' in citation_text:
            return 'supreme_court'
        elif 'F.' in citation_text:
            return 'federal'
        elif re.match(r'\(\d{4}\)', citation_text):
            return 'year'
        elif citation_text in ['Id.', 'Ibid.']:
            return 'short'
        else:
            return 'other'
    
    def _extract_chunk_citations(self, text: str) -> List[LegalCitation]:
        """Extract citations from chunk text"""
        citations = []
        
        for pattern in self.CITATION_PATTERNS:
            matches = re.finditer(pattern, text)
            for match in matches:
                citation_text = match.group()
                
                # Parse citation components
                citation = LegalCitation(citation_text=citation_text)
                
                # Try to extract volume, reporter, page
                if 'U.S.' in citation_text or 'F.' in citation_text:
                    parts = re.search(r'(\d+)\s+([A-Z][a-z\.]+)\s+(\d+)', citation_text)
                    if parts:
                        citation.volume = parts.group(1)
                        citation.reporter = parts.group(2)
                        citation.page = parts.group(3)
                
                citations.append(citation)
        
        return citations
    
    def _extract_legal_concepts(self, text: str) -> List[str]:
        """Extract legal concepts from text"""
        concepts = []
        text_lower = text.lower()
        
        for category, terms in self.LEGAL_TERMS.items():
            for term in terms:
                if term in text_lower:
                    concepts.append(f"{category}:{term}")
        
        return list(set(concepts))  # Remove duplicates
    
    def _classify_section_type(self, text: str) -> Optional[str]:
        """Classify the type of legal section"""
        text_upper = text.upper()
        
        for section_type, pattern in self.SECTION_PATTERNS.items():
            if re.search(pattern, text_upper):
                return section_type
        
        return None
    
    def _calculate_content_density(self, text: str) -> float:
        """Calculate content density (meaningful content ratio)"""
        total_chars = len(text)
        if total_chars == 0:
            return 0.0
        
        # Count meaningful characters (letters, numbers, legal punctuation)
        meaningful_chars = len(re.findall(r'[a-zA-Z0-9\.\,\;\:\!\?\-\(\)]', text))
        
        return meaningful_chars / total_chars
    
    def _calculate_legal_term_density(self, text: str) -> float:
        """Calculate legal term density"""
        words = text.lower().split()
        if not words:
            return 0.0
        
        legal_word_count = 0
        for category, terms in self.LEGAL_TERMS.items():
            for term in terms:
                legal_word_count += words.count(term)
        
        return legal_word_count / len(words)
