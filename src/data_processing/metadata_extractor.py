"""
Metadata Extraction Pipeline for Legal Documents
Advanced extraction and enrichment of legal document metadata
"""

import re
import json
from typing import Dict, Any, List, Optional, Tuple, Union
from datetime import datetime, date
from dataclasses import dataclass
from pathlib import Path
import logging

from .document_schema import (
    DocumentMetadata, CourtInfo, LegalCitation, 
    CourtLevel, OpinionType, DocumentTier, DocumentValidator
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractionConfig:
    """Configuration for metadata extraction"""
    extract_citations: bool = True
    extract_judges: bool = True
    extract_court_info: bool = True
    clean_text: bool = True
    infer_missing: bool = True
    strict_dates: bool = False


class CitationExtractor:
    """Extracts legal citations from text and metadata"""
    
    # Citation patterns for different types of legal documents
    CITATION_PATTERNS = {
        'federal_reporter': r'\b(\d+)\s+(F\.\s*\d*d?)\s+(\d+)',
        'us_reports': r'\b(\d+)\s+(U\.S\.?)\s+(\d+)',
        'supreme_court': r'\b(\d+)\s+(S\.\s*Ct\.?)\s+(\d+)',
        'state_reporter': r'\b(\d+)\s+([A-Z][a-z]+\.?\s*\d*d?)\s+(\d+)',
        'law_review': r'\b(\d+)\s+([A-Z][a-z\s&]+L\.?\s*Rev\.?)\s+(\d+)',
        'generic': r'\b(\d+)\s+([A-Z][a-z\.]+)\s+(\d+)'
    }
    
    def extract_citations_from_text(self, text: str) -> List[LegalCitation]:
        """Extract citations from document text"""
        citations = []
        
        for citation_type, pattern in self.CITATION_PATTERNS.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                volume, reporter, page = match.groups()
                
                citation = LegalCitation(
                    citation_text=match.group(0),
                    volume=volume,
                    reporter=reporter.strip(),
                    page=page
                )
                
                citations.append(citation)
        
        # Remove duplicates based on citation text
        unique_citations = []
        seen_citations = set()
        
        for citation in citations:
            if citation.citation_text not in seen_citations:
                unique_citations.append(citation)
                seen_citations.add(citation.citation_text)
        
        return unique_citations
    
    def extract_citations_from_metadata(self, metadata: Dict[str, Any]) -> List[LegalCitation]:
        """Extract citations from metadata fields"""
        citations = []
        
        # Check various citation fields
        citation_fields = ['citation', 'citations', 'cite', 'cites']
        
        for field in citation_fields:
            if field in metadata and metadata[field]:
                citation_data = metadata[field]
                
                if isinstance(citation_data, str):
                    # Single citation string
                    citation = LegalCitation(citation_text=citation_data.strip())
                    citations.append(citation)
                    
                elif isinstance(citation_data, list):
                    # List of citations
                    for cite in citation_data:
                        if isinstance(cite, str):
                            citation = LegalCitation(citation_text=cite.strip())
                            citations.append(citation)
                        elif isinstance(cite, dict):
                            # Structured citation data
                            citation = self._parse_structured_citation(cite)
                            if citation:
                                citations.append(citation)
        
        return citations
    
    def _parse_structured_citation(self, cite_dict: Dict[str, Any]) -> Optional[LegalCitation]:
        """Parse structured citation dictionary"""
        try:
            citation_text = cite_dict.get('citation', '')
            if not citation_text:
                # Build citation from components
                volume = cite_dict.get('volume', '')
                reporter = cite_dict.get('reporter', '')
                page = cite_dict.get('page', '')
                
                if volume and reporter and page:
                    citation_text = f"{volume} {reporter} {page}"
            
            if citation_text:
                return LegalCitation(
                    citation_text=citation_text,
                    volume=cite_dict.get('volume'),
                    reporter=cite_dict.get('reporter'),
                    page=cite_dict.get('page'),
                    year=cite_dict.get('year')
                )
        
        except Exception as e:
            logger.warning(f"Error parsing structured citation: {e}")
        
        return None


class CourtExtractor:
    """Extracts and standardizes court information"""
    
    # Court name normalization patterns
    COURT_PATTERNS = {
        CourtLevel.SUPREME: [
            r'supreme court',
            r'scotus',
            r'u\.?s\.? supreme'
        ],
        CourtLevel.APPELLATE: [
            r'court of appeals',
            r'circuit court',
            r'appellate court',
            r'\d+(st|nd|rd|th)\s+circuit'
        ],
        CourtLevel.DISTRICT: [
            r'district court',
            r'u\.?s\.? dist',
            r'd\.\s*[a-z]{2,}'
        ],
        CourtLevel.BANKRUPTCY: [
            r'bankruptcy court',
            r'bankr\.',
            r'b\.?r\.'
        ]
    }
    
    def extract_court_info(self, metadata: Dict[str, Any]) -> Optional[CourtInfo]:
        """Extract court information from metadata"""
        
        # First, check if CourtInfo object already exists (from loader)
        existing_court_info = metadata.get('court_info')
        if existing_court_info and isinstance(existing_court_info, CourtInfo):
            return existing_court_info
        
        # If no existing CourtInfo, try to create one from raw fields
        court_fields = ['court', 'court_name', 'court_id']
        court_name = None
        
        # Find court name
        for field in court_fields:
            if field in metadata and metadata[field]:
                court_name = str(metadata[field]).strip()
                break
        
        if not court_name:
            return None
        
        # Determine court level
        court_level = self._classify_court_level(court_name)
        
        return CourtInfo(
            court_id=metadata.get('court_id'),
            court_name=court_name,
            jurisdiction=metadata.get('jurisdiction'),
            court_level=court_level
        )
    
    def _classify_court_level(self, court_name: str) -> CourtLevel:
        """Classify court level based on name"""
        court_name_lower = court_name.lower()
        
        for level, patterns in self.COURT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, court_name_lower):
                    return level
        
        return CourtLevel.UNKNOWN


class DateExtractor:
    """Extracts and parses legal document dates"""
    
    DATE_FORMATS = [
        '%Y-%m-%d',
        '%Y-%m-%dT%H:%M:%S',
        '%Y-%m-%dT%H:%M:%S.%f',
        '%m/%d/%Y',
        '%d/%m/%Y',
        '%B %d, %Y',
        '%b %d, %Y',
        '%Y'
    ]
    
    def extract_date(self, date_value: Any, strict: bool = False) -> Optional[date]:
        """Extract date from various formats"""
        if not date_value:
            return None
        
        if isinstance(date_value, date):
            return date_value
        
        if isinstance(date_value, datetime):
            return date_value.date()
        
        if isinstance(date_value, str):
            return self._parse_date_string(date_value, strict)
        
        return None
    
    def _parse_date_string(self, date_str: str, strict: bool) -> Optional[date]:
        """Parse date string using various formats"""
        date_str = date_str.strip()
        
        for fmt in self.DATE_FORMATS:
            try:
                parsed_date = datetime.strptime(date_str, fmt).date()
                
                # Validate date range
                if strict:
                    current_year = datetime.now().year
                    if parsed_date.year < 1600 or parsed_date.year > current_year + 1:
                        continue
                
                return parsed_date
                
            except (ValueError, TypeError):
                continue
        
        # Try partial date extraction (year only)
        year_match = re.search(r'\b(19|20)\d{2}\b', date_str)
        if year_match:
            try:
                year = int(year_match.group())
                return date(year, 1, 1)  # Default to January 1st
            except ValueError:
                pass
        
        return None


class JudgeExtractor:
    """Extracts judge information from legal documents"""
    
    JUDGE_PATTERNS = [
        r'(?:justice|judge|j\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        r'([A-Z][a-z]+),?\s+(?:justice|judge|j\.)',
        r'before:?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        r'authored by:?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
    ]
    
    def extract_judges(self, text: str, metadata: Dict[str, Any]) -> List[str]:
        """Extract judge names from text and metadata"""
        judges = []
        
        # Extract from metadata first
        judge_fields = ['judges', 'author', 'authored_by', 'panel']
        
        for field in judge_fields:
            if field in metadata and metadata[field]:
                judge_data = metadata[field]
                
                if isinstance(judge_data, str):
                    # Parse comma-separated or semicolon-separated names
                    names = re.split(r'[,;]', judge_data)
                    judges.extend([name.strip() for name in names if name.strip()])
                    
                elif isinstance(judge_data, list):
                    # List of judge names
                    judges.extend([str(judge).strip() for judge in judge_data])
        
        # Extract from text using patterns
        for pattern in self.JUDGE_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                judge_name = match.group(1).strip()
                if judge_name and len(judge_name) > 2:
                    judges.append(judge_name)
        
        # Clean and deduplicate
        cleaned_judges = []
        seen_judges = set()
        
        for judge in judges:
            # Clean judge name
            judge = re.sub(r'\b(justice|judge|j\.)\b', '', judge, flags=re.IGNORECASE).strip()
            judge = re.sub(r'[,.]', '', judge).strip()
            
            if judge and judge.lower() not in seen_judges and len(judge) > 2:
                cleaned_judges.append(judge)
                seen_judges.add(judge.lower())
        
        return cleaned_judges


class MetadataExtractor:
    """Main metadata extraction pipeline"""
    
    def __init__(self, config: Optional[ExtractionConfig] = None):
        """Initialize metadata extractor with configuration"""
        self.config = config or ExtractionConfig()
        
        # Initialize component extractors
        self.citation_extractor = CitationExtractor()
        self.court_extractor = CourtExtractor()
        self.date_extractor = DateExtractor()
        self.judge_extractor = JudgeExtractor()
    
    def extract_metadata(
        self, 
        text: str, 
        raw_metadata: Dict[str, Any]
    ) -> DocumentMetadata:
        """
        Extract comprehensive metadata from text and raw metadata
        
        Args:
            text: Document text content
            raw_metadata: Raw metadata dictionary
            
        Returns:
            Structured DocumentMetadata object
        """
        # Start with basic fields
        document_id = self._get_document_id(raw_metadata)
        case_name = self._clean_case_name(raw_metadata.get('case_name'))
        docket_number = raw_metadata.get('docket_number')
        
        # Extract court information
        court_info = None
        if self.config.extract_court_info:
            court_info = self.court_extractor.extract_court_info(raw_metadata)
        
        # Extract dates
        date_filed = None
        date_decided = None
        
        # Check for date_filed (primary date for CourtListener data)
        if raw_metadata.get('date_filed'):
            date_field = raw_metadata['date_filed']
            # Handle both date objects and string dates
            if isinstance(date_field, date):
                date_filed = date_field
            else:
                date_filed = self.date_extractor.extract_date(
                    date_field, 
                    self.config.strict_dates
                )
        
        # Check for date_decided (secondary, may not exist in CourtListener data)
        if raw_metadata.get('date_decided'):
            date_decided = self.date_extractor.extract_date(
                raw_metadata['date_decided'], 
                self.config.strict_dates
            )
        elif raw_metadata.get('date_created'):
            # Fallback: use date_created as decided date if available
            date_decided = self.date_extractor.extract_date(
                raw_metadata['date_created'], 
                self.config.strict_dates
            )
        
        # Extract opinion type
        opinion_type = self._classify_opinion_type(raw_metadata)
        
        # Extract judges
        judges = None
        author = None
        
        if self.config.extract_judges:
            judges = self.judge_extractor.extract_judges(text, raw_metadata)
            author = raw_metadata.get('author')
        
        # Extract citations (avoid duplicates)
        citations = []
        if self.config.extract_citations:
            # First, check if citations already exist in raw_metadata
            existing_citations = raw_metadata.get('citations', [])
            if existing_citations:
                # Use existing citations if they're already LegalCitation objects
                if isinstance(existing_citations[0], LegalCitation):
                    citations.extend(existing_citations)
                else:
                    # Parse from metadata if they're raw data
                    citations.extend(
                        self.citation_extractor.extract_citations_from_metadata(raw_metadata)
                    )
            else:
                # Extract from metadata if no existing citations
                citations.extend(
                    self.citation_extractor.extract_citations_from_metadata(raw_metadata)
                )
            
            # Only extract from text if we don't have enough citations from metadata
            if len(citations) < 3:  # Only supplement if we have few citations
                text_citations = self.citation_extractor.extract_citations_from_text(text)
                # Avoid duplicates by checking citation text
                existing_texts = {c.citation_text for c in citations if hasattr(c, 'citation_text')}
                new_citations = [c for c in text_citations[:5] 
                               if c.citation_text not in existing_texts]
                citations.extend(new_citations)
        
        # Technical metadata
        source = raw_metadata.get('source', 'unknown')
        source_type = raw_metadata.get('source_type', 'courtlistener')
        line_number = raw_metadata.get('line_number')
        loaded_at = datetime.now()
        
        # Content metrics
        text_length = len(text)
        word_count = len(text.split())
        has_citations = len(citations) > 0 or bool(
            self.citation_extractor.extract_citations_from_text(text[:1000])  # Check first 1000 chars
        )
        
        # Create metadata object with proper validation
        # First, prepare the metadata dictionary for schema validation
        metadata_dict = {
            'document_id': document_id,
            'case_name': case_name,
            'docket_number': docket_number,
            'court_info': court_info,
            'date_filed': date_filed,
            'date_decided': date_decided,
            'opinion_type': opinion_type,
            'judges': judges,
            'author': author,
            'citations': citations if citations else None,
            'source': source,
            'source_type': source_type,
            'line_number': line_number,
            'loaded_at': loaded_at,
            'text_length': text_length,
            'word_count': word_count,
            'has_citations': has_citations
        }
        
        # Use DocumentValidator to ensure proper tier classification and completeness calculation
        validator = DocumentValidator(strict_mode=False)
        validation_result = validator.validate_document(text, metadata_dict)
        
        if validation_result.is_valid and validation_result.document:
            # Return the validated metadata with proper tier and completeness
            return validation_result.document.metadata
        else:
            # If validation fails, fall back to direct creation but log warnings
            logger.warning(f"Schema validation failed for document {document_id}")
            for error in validation_result.errors:
                logger.warning(f"Validation error: {error}")
            for warning in validation_result.warnings:
                logger.warning(f"Validation warning: {warning}")
            
            # Create metadata object directly as fallback
            metadata = DocumentMetadata(
                document_id=document_id,
                case_name=case_name,
                docket_number=docket_number,
                court_info=court_info,
                date_filed=date_filed,
                date_decided=date_decided,
                opinion_type=opinion_type,
                judges=judges,
                author=author,
                citations=citations if citations else None,
                source=source,
                source_type=source_type,
                line_number=line_number,
                loaded_at=loaded_at,
                text_length=text_length,
                word_count=word_count,
                has_citations=has_citations
            )
            
            return metadata
    
    def _get_document_id(self, raw_metadata: Dict[str, Any]) -> str:
        """Generate or extract document ID"""
        # Try various ID fields
        id_fields = ['id', 'document_id', 'cluster_id', 'opinion_id']
        
        for field in id_fields:
            if field in raw_metadata and raw_metadata[field]:
                return str(raw_metadata[field])
        
        # Fall back to line number or timestamp
        if 'line_number' in raw_metadata:
            return f"doc_{raw_metadata['line_number']}"
        
        return f"doc_{datetime.now().isoformat()}"
    
    def _clean_case_name(self, case_name: Optional[str]) -> Optional[str]:
        """Clean and standardize case name"""
        if not case_name:
            return None
        
        # Basic cleaning
        case_name = case_name.strip()
        case_name = re.sub(r'\s+', ' ', case_name)
        
        # Remove common prefixes/suffixes
        case_name = re.sub(r'^(case\s+)?name:?\s*', '', case_name, flags=re.IGNORECASE)
        case_name = re.sub(r'\s*\([^)]*\)$', '', case_name)  # Remove trailing parentheses
        
        return case_name if case_name else None
    
    def _classify_opinion_type(self, raw_metadata: Dict[str, Any]) -> OpinionType:
        """Classify opinion type from metadata"""
        opinion_fields = ['opinion_type', 'type', 'document_type']
        
        for field in opinion_fields:
            if field in raw_metadata and raw_metadata[field]:
                opinion_value = str(raw_metadata[field]).lower()
                
                if 'majority' in opinion_value:
                    return OpinionType.MAJORITY
                elif 'concur' in opinion_value:
                    return OpinionType.CONCURRING
                elif 'dissent' in opinion_value:
                    return OpinionType.DISSENTING
                elif 'per curiam' in opinion_value:
                    return OpinionType.PER_CURIAM
                elif 'combined' in opinion_value:
                    return OpinionType.COMBINED
                elif 'trial' in opinion_value:
                    return OpinionType.TRIAL_COURT
        
        return OpinionType.UNKNOWN


# Convenience functions
def extract_document_metadata(
    text: str,
    raw_metadata: Dict[str, Any],
    config: Optional[ExtractionConfig] = None
) -> DocumentMetadata:
    """
    Convenience function to extract metadata
    
    Args:
        text: Document text
        raw_metadata: Raw metadata dictionary
        config: Extraction configuration
        
    Returns:
        Extracted metadata
    """
    extractor = MetadataExtractor(config)
    return extractor.extract_metadata(text, raw_metadata)


def create_extraction_config(
    extract_all: bool = True,
    strict_dates: bool = False,
    **kwargs
) -> ExtractionConfig:
    """
    Create extraction configuration
    
    Args:
        extract_all: Whether to extract all metadata types
        strict_dates: Whether to use strict date validation
        **kwargs: Additional configuration options
        
    Returns:
        ExtractionConfig instance
    """
    if extract_all:
        return ExtractionConfig(
            extract_citations=True,
            extract_judges=True,
            extract_court_info=True,
            clean_text=True,
            infer_missing=True,
            strict_dates=strict_dates,
            **kwargs
        )
    else:
        return ExtractionConfig(**kwargs)
