"""
Document Schema and Validation for Legal RAG System
Pydantic models for validating and structuring legal document data
"""

from pydantic import BaseModel, Field, validator, root_validator
from typing import Optional, Dict, Any, List, Union
from datetime import datetime, date
from enum import Enum
import re
import json


class CourtLevel(str, Enum):
    """Court level classification"""
    SUPREME = "supreme"
    APPELLATE = "appellate"
    DISTRICT = "district"
    TRIAL = "trial"
    BANKRUPTCY = "bankruptcy"
    MAGISTRATE = "magistrate"
    UNKNOWN = "unknown"


class OpinionType(str, Enum):
    """Opinion type classification"""
    MAJORITY = "majority"
    CONCURRING = "concurring"
    DISSENTING = "dissenting"
    PER_CURIAM = "per_curiam"
    COMBINED = "combined"
    TRIAL_COURT = "trial_court"
    UNKNOWN = "unknown"


class DocumentTier(int, Enum):
    """Document tier for RAG system"""
    TIER_1 = 1  # Citation-ready, complete metadata
    TIER_2 = 2  # Content-rich, limited metadata


class LegalCitation(BaseModel):
    """Legal citation model"""
    citation_text: str = Field(..., description="Full citation text")
    reporter: Optional[str] = Field(None, description="Reporter abbreviation")
    volume: Optional[str] = Field(None, description="Volume number")
    page: Optional[str] = Field(None, description="Page number")
    year: Optional[int] = Field(None, description="Year of decision")
    
    @validator('year')
    def validate_year(cls, v):
        if v is not None and (v < 1600 or v > datetime.now().year + 1):
            raise ValueError('Year must be between 1600 and current year')
        return v


class CourtInfo(BaseModel):
    """Court information model"""
    court_id: Optional[str] = Field(None, description="Court identifier")
    court_name: Optional[str] = Field(None, description="Full court name")
    jurisdiction: Optional[str] = Field(None, description="Court jurisdiction")
    court_level: CourtLevel = Field(CourtLevel.UNKNOWN, description="Court level")
    
    @validator('court_name')
    def clean_court_name(cls, v):
        if v:
            return v.strip()
        return v


class DocumentMetadata(BaseModel):
    """Complete metadata model for legal documents"""
    
    # Core identification
    document_id: str = Field(..., description="Unique document identifier")
    case_name: Optional[str] = Field(None, description="Case name or title")
    docket_number: Optional[str] = Field(None, description="Docket number")
    
    # Court information
    court_info: Optional[CourtInfo] = Field(None, description="Court details")
    
    # Temporal information
    date_filed: Optional[date] = Field(None, description="Date case was filed")
    date_decided: Optional[date] = Field(None, description="Date case was decided")
    
    # Opinion details
    opinion_type: OpinionType = Field(OpinionType.UNKNOWN, description="Type of opinion")
    judges: Optional[List[str]] = Field(None, description="List of judges")
    author: Optional[str] = Field(None, description="Opinion author")
    
    # Citations
    citations: Optional[List[LegalCitation]] = Field(None, description="Legal citations")
    
    # Document classification
    tier: DocumentTier = Field(DocumentTier.TIER_2, description="Document tier for RAG")
    metadata_completeness: float = Field(0.0, ge=0.0, le=1.0, description="Metadata completeness score")
    
    # Technical metadata
    source: str = Field(..., description="Source file path")
    source_type: str = Field("courtlistener", description="Source system")
    line_number: Optional[int] = Field(None, description="Line number in source file")
    loaded_at: datetime = Field(default_factory=datetime.now, description="Load timestamp")
    
    # Content metrics
    text_length: int = Field(0, ge=0, description="Text length in characters")
    word_count: int = Field(0, ge=0, description="Word count")
    has_citations: bool = Field(False, description="Contains legal citations")
    
    @validator('case_name')
    def clean_case_name(cls, v):
        if v:
            # Clean up case name formatting
            v = v.strip()
            # Remove excessive whitespace
            v = re.sub(r'\s+', ' ', v)
            return v
        return v
    
    @validator('judges', pre=True)
    def parse_judges(cls, v):
        if isinstance(v, str):
            # Parse comma-separated string
            return [judge.strip() for judge in v.split(',') if judge.strip()]
        return v
    
    @root_validator(skip_on_failure=True)
    def calculate_completeness(cls, values):
        """Calculate metadata completeness score"""
        required_fields = ['case_name', 'court_info', 'date_filed', 'citations']
        optional_fields = ['docket_number', 'judges', 'author']
        
        # Count required fields
        required_score = sum(1 for field in required_fields if values.get(field))
        required_weight = 0.7
        
        # Count optional fields
        optional_score = sum(1 for field in optional_fields if values.get(field))
        optional_weight = 0.3
        
        # Calculate weighted completeness
        completeness = (
            (required_score / len(required_fields)) * required_weight +
            (optional_score / len(optional_fields)) * optional_weight
        )
        
        values['metadata_completeness'] = round(completeness, 2)
        
        # Determine tier based on completeness
        if completeness >= 0.6 and values.get('citations'):
            values['tier'] = DocumentTier.TIER_1
        else:
            values['tier'] = DocumentTier.TIER_2
        
        return values


class LegalDocument(BaseModel):
    """Complete legal document model"""
    
    text: str = Field(..., min_length=10, description="Document text content")
    metadata: DocumentMetadata = Field(..., description="Document metadata")
    
    # Computed fields
    chunks: Optional[List[str]] = Field(None, description="Text chunks for RAG")
    embeddings: Optional[List[float]] = Field(None, description="Document embeddings")
    
    @validator('text')
    def clean_text(cls, v):
        """Clean and validate text content"""
        if not v or not v.strip():
            raise ValueError('Text content cannot be empty')
        
        # Basic text cleaning
        v = v.strip()
        v = re.sub(r'\s+', ' ', v)  # Normalize whitespace
        
        return v
    
    @root_validator(skip_on_failure=True)
    def update_metadata_from_text(cls, values):
        """Update metadata based on text analysis"""
        text = values.get('text', '')
        metadata = values.get('metadata')
        
        if text and metadata:
            # Update text metrics
            metadata.text_length = len(text)
            metadata.word_count = len(text.split())
            
            # Check for citations in text
            citation_patterns = [
                r'\b\d+\s+[A-Z][a-z]+\.?\s+\d+',  # Basic citation pattern
                r'\b\d+\s+F\.\d+d\s+\d+',        # Federal reporter
                r'\b\d+\s+U\.S\.?\s+\d+'         # US reports
            ]
            
            has_citations = any(re.search(pattern, text) for pattern in citation_patterns)
            metadata.has_citations = has_citations
        
        return values
    
    def to_langchain_document(self):
        """Convert to LangChain Document format"""
        from langchain.schema import Document
        
        return Document(
            page_content=self.text,
            metadata=self.metadata.dict()
        )
    
    def get_tier(self) -> DocumentTier:
        """Get document tier"""
        return self.metadata.tier
    
    def is_citation_ready(self) -> bool:
        """Check if document is citation-ready (Tier 1)"""
        return self.metadata.tier == DocumentTier.TIER_1


class DocumentValidationResult(BaseModel):
    """Result of document validation"""
    
    is_valid: bool = Field(..., description="Whether document is valid")
    errors: List[str] = Field(default_factory=list, description="Validation errors")
    warnings: List[str] = Field(default_factory=list, description="Validation warnings")
    document: Optional[LegalDocument] = Field(None, description="Validated document")
    
    def add_error(self, error: str):
        """Add validation error"""
        self.errors.append(error)
        self.is_valid = False
    
    def add_warning(self, warning: str):
        """Add validation warning"""
        self.warnings.append(warning)


class DocumentValidator:
    """Validator for legal documents"""
    
    def __init__(self, strict_mode: bool = False):
        """
        Initialize validator
        
        Args:
            strict_mode: Whether to enforce strict validation rules
        """
        self.strict_mode = strict_mode
    
    def validate_document(
        self, 
        text: str, 
        metadata_dict: Dict[str, Any]
    ) -> DocumentValidationResult:
        """
        Validate a legal document
        
        Args:
            text: Document text content
            metadata_dict: Metadata dictionary
            
        Returns:
            Validation result
        """
        result = DocumentValidationResult(is_valid=True)
        
        try:
            # Create metadata object
            metadata = self._create_metadata(metadata_dict, result)
            
            if not result.is_valid:
                return result
            
            # Create document object
            document = LegalDocument(text=text, metadata=metadata)
            result.document = document
            
            # Additional validation rules
            self._validate_content_quality(document, result)
            self._validate_legal_indicators(document, result)
            
        except Exception as e:
            result.add_error(f"Validation failed: {str(e)}")
        
        return result
    
    def _create_metadata(
        self, 
        metadata_dict: Dict[str, Any], 
        result: DocumentValidationResult
    ) -> Optional[DocumentMetadata]:
        """Create and validate metadata object"""
        try:
            # Extract court information - use existing CourtInfo if available
            court_info = metadata_dict.get('court_info')
            if not court_info and any(key in metadata_dict for key in ['court', 'court_name', 'jurisdiction']):
                court_info = CourtInfo(
                    court_name=metadata_dict.get('court'),
                    jurisdiction=metadata_dict.get('jurisdiction'),
                    court_id=metadata_dict.get('court_id')
                )
            
            # Parse citations - use existing LegalCitation objects if available
            citations = metadata_dict.get('citations')
            if not citations and metadata_dict.get('citation'):
                citation_text = metadata_dict['citation']
                if isinstance(citation_text, str):
                    citations = [LegalCitation(citation_text=citation_text)]
            
            # Parse dates - use existing date objects if available
            date_filed = metadata_dict.get('date_filed')
            if date_filed and isinstance(date_filed, str):
                try:
                    date_filed = datetime.fromisoformat(date_filed).date()
                except (ValueError, TypeError):
                    result.add_warning("Invalid date_filed format")
                    date_filed = None
            elif not isinstance(date_filed, date):
                date_filed = None
            
            # Create metadata
            metadata = DocumentMetadata(
                document_id=metadata_dict.get('document_id', str(metadata_dict.get('line_number', 'unknown'))),
                case_name=metadata_dict.get('case_name'),
                docket_number=metadata_dict.get('docket_number'),
                court_info=court_info,
                date_filed=date_filed,
                citations=citations if citations else None,
                judges=metadata_dict.get('judges'),
                author=metadata_dict.get('author'),
                source=metadata_dict.get('source', 'unknown'),
                line_number=metadata_dict.get('line_number')
            )
            
            return metadata
            
        except Exception as e:
            result.add_error(f"Metadata validation failed: {str(e)}")
            return None
    
    def _validate_content_quality(
        self, 
        document: LegalDocument, 
        result: DocumentValidationResult
    ):
        """Validate content quality"""
        text = document.text
        
        # Check minimum length
        if len(text) < 100:
            if self.strict_mode:
                result.add_error("Text too short (< 100 characters)")
            else:
                result.add_warning("Text is quite short")
        
        # Check for reasonable word count
        words = text.split()
        if len(words) < 20:
            result.add_warning("Very few words in document")
        
        # Check for excessive repetition
        if len(set(words)) < len(words) * 0.3:
            result.add_warning("High word repetition detected")
    
    def _validate_legal_indicators(
        self, 
        document: LegalDocument, 
        result: DocumentValidationResult
    ):
        """Validate legal content indicators"""
        text = document.text.lower()
        
        # Legal terms that should be present
        legal_terms = [
            'court', 'case', 'plaintiff', 'defendant', 'appeal',
            'judgment', 'ruling', 'opinion', 'decision', 'law',
            'statute', 'regulation', 'contract', 'agreement'
        ]
        
        found_terms = sum(1 for term in legal_terms if term in text)
        
        if found_terms == 0:
            if self.strict_mode:
                result.add_error("No legal terminology found")
            else:
                result.add_warning("Limited legal terminology detected")
        elif found_terms < 3:
            result.add_warning("Few legal terms found - may not be legal document")


# Factory functions for common use cases
def create_document_from_raw(
    text: str, 
    raw_metadata: Dict[str, Any],
    validator: Optional[DocumentValidator] = None
) -> DocumentValidationResult:
    """
    Create validated document from raw data
    
    Args:
        text: Document text
        raw_metadata: Raw metadata dictionary
        validator: Custom validator (creates default if None)
        
    Returns:
        Validation result with document
    """
    if validator is None:
        validator = DocumentValidator(strict_mode=False)
    
    return validator.validate_document(text, raw_metadata)


def validate_courtlistener_document(
    langchain_doc,
    strict_mode: bool = False
) -> DocumentValidationResult:
    """
    Validate a LangChain document from CourtListener
    
    Args:
        langchain_doc: LangChain Document object
        strict_mode: Whether to use strict validation
        
    Returns:
        Validation result
    """
    validator = DocumentValidator(strict_mode=strict_mode)
    return validator.validate_document(
        langchain_doc.page_content,
        langchain_doc.metadata
    )
