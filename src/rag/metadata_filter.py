#!/usr/bin/env python3
"""
Advanced Metadata Filtering for Legal Document Retrieval

Provides sophisticated filtering capabilities for legal documents including:
- Date range filtering
- Court and jurisdiction filtering  
- Document type filtering
- Legal concept filtering
- Practice area filtering
"""

import logging
from typing import List, Dict, Any, Optional, Set, Union
from dataclasses import dataclass, field
from datetime import datetime, date
import re
from enum import Enum

logger = logging.getLogger(__name__)

class CourtLevel(Enum):
    """Court hierarchy levels."""
    SUPREME = "supreme"
    CIRCUIT = "circuit"
    APPELLATE = "appellate"
    DISTRICT = "district"
    STATE = "state"
    BANKRUPTCY = "bankruptcy"
    MAGISTRATE = "magistrate"
    MUNICIPAL = "municipal"
    SPECIALTY = "specialty"

class DocumentType(Enum):
    """Legal document types."""
    OPINION = "opinion"
    ORDER = "order"
    JUDGMENT = "judgment"
    MOTION = "motion"
    BRIEF = "brief"
    PLEADING = "pleading"
    STATUTE = "statute"
    REGULATION = "regulation"
    CONTRACT = "contract"

@dataclass
class DateRange:
    """Date range filter."""
    start_date: Optional[Union[str, date, datetime]] = None
    end_date: Optional[Union[str, date, datetime]] = None
    
    def __post_init__(self):
        """Convert string dates to datetime objects."""
        if isinstance(self.start_date, str):
            self.start_date = self._parse_date(self.start_date)
        if isinstance(self.end_date, str):
            self.end_date = self._parse_date(self.end_date)
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string in various formats."""
        formats = [
            '%Y-%m-%d',
            '%Y/%m/%d',
            '%m/%d/%Y',
            '%Y-%m-%d %H:%M:%S',
            '%Y'
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        logger.warning(f"Could not parse date: {date_str}")
        return None
    
    def contains(self, doc_date: Union[str, date, datetime]) -> bool:
        """Check if document date falls within range."""
        if isinstance(doc_date, str):
            doc_date = self._parse_date(doc_date)
        
        if doc_date is None:
            return True  # Include documents with unknown dates
        
        if isinstance(doc_date, date) and not isinstance(doc_date, datetime):
            doc_date = datetime.combine(doc_date, datetime.min.time())
        
        if self.start_date and doc_date < self.start_date:
            return False
        
        if self.end_date and doc_date > self.end_date:
            return False
        
        return True

@dataclass
class JurisdictionFilter:
    """Jurisdiction-based filtering."""
    federal: bool = True
    state: bool = True
    specific_states: Optional[Set[str]] = None
    circuits: Optional[Set[str]] = None
    districts: Optional[Set[str]] = None
    
    def __post_init__(self):
        """Normalize jurisdiction data."""
        if self.specific_states:
            self.specific_states = {state.lower().strip() for state in self.specific_states}
        if self.circuits:
            self.circuits = {circuit.lower().strip() for circuit in self.circuits}
        if self.districts:
            self.districts = {district.lower().strip() for district in self.districts}

@dataclass 
class AdvancedMetadataFilter:
    """Comprehensive metadata filter for legal documents."""
    
    # Date filtering
    date_range: Optional[DateRange] = None
    
    # Court filtering
    court_levels: Optional[Set[CourtLevel]] = None
    specific_courts: Optional[Set[str]] = None
    
    # Jurisdiction filtering
    jurisdiction: Optional[JurisdictionFilter] = None
    
    # Document type filtering
    document_types: Optional[Set[DocumentType]] = None
    
    # Legal concept filtering
    required_concepts: Optional[Set[str]] = None
    excluded_concepts: Optional[Set[str]] = None
    
    # Practice area filtering
    practice_areas: Optional[Set[str]] = None
    
    # Citation filtering
    min_citations: Optional[int] = None
    max_citations: Optional[int] = None
    
    # Content quality filtering
    min_content_density: Optional[float] = None
    min_legal_term_density: Optional[float] = None
    
    # Text-based filtering
    required_terms: Optional[Set[str]] = None
    excluded_terms: Optional[Set[str]] = None
    
    # Ranking filters
    min_score: Optional[float] = None
    max_results: Optional[int] = None
    
    def __post_init__(self):
        """Normalize filter data."""
        if self.specific_courts:
            self.specific_courts = {court.lower().strip() for court in self.specific_courts}
        if self.required_concepts:
            self.required_concepts = {concept.lower().strip() for concept in self.required_concepts}
        if self.excluded_concepts:
            self.excluded_concepts = {concept.lower().strip() for concept in self.excluded_concepts}
        if self.practice_areas:
            self.practice_areas = {area.lower().strip() for area in self.practice_areas}
        if self.required_terms:
            self.required_terms = {term.lower().strip() for term in self.required_terms}
        if self.excluded_terms:
            self.excluded_terms = {term.lower().strip() for term in self.excluded_terms}
    
    def apply(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Apply all filters to retrieval results."""
        filtered_results = []
        
        for result in results:
            if self._passes_all_filters(result):
                filtered_results.append(result)
        
        # Apply ranking filters
        if self.min_score is not None:
            filtered_results = [
                r for r in filtered_results 
                if r.get('score', r.get('combined_score', r.get('final_score', 0))) >= self.min_score
            ]
        
        # Limit results
        if self.max_results is not None:
            filtered_results = filtered_results[:self.max_results]
        
        logger.info(f"Filtered {len(results)} → {len(filtered_results)} results")
        return filtered_results
    
    def _passes_all_filters(self, result: Dict[str, Any]) -> bool:
        """Check if result passes all filters."""
        
        # Date filtering
        if not self._passes_date_filter(result):
            return False
        
        # Court filtering
        if not self._passes_court_filter(result):
            return False
        
        # Jurisdiction filtering
        if not self._passes_jurisdiction_filter(result):
            return False
        
        # Document type filtering
        if not self._passes_document_type_filter(result):
            return False
        
        # Legal concept filtering
        if not self._passes_concept_filter(result):
            return False
        
        # Practice area filtering
        if not self._passes_practice_area_filter(result):
            return False
        
        # Citation filtering
        if not self._passes_citation_filter(result):
            return False
        
        # Content quality filtering
        if not self._passes_quality_filter(result):
            return False
        
        # Text-based filtering
        if not self._passes_text_filter(result):
            return False
        
        return True
    
    def _passes_date_filter(self, result: Dict[str, Any]) -> bool:
        """Check date filter."""
        if self.date_range is None:
            return True
        
        doc_date = result.get('date_filed') or result.get('date') or result.get('metadata', {}).get('date')
        if doc_date is None:
            return True  # Include documents with unknown dates
        
        return self.date_range.contains(doc_date)
    
    def _passes_court_filter(self, result: Dict[str, Any]) -> bool:
        """Check court filter."""
        if self.court_levels is None and self.specific_courts is None:
            return True
        
        court = result.get('court') or result.get('metadata', {}).get('court', '')
        court_lower = court.lower() if court else ''
        
        # Check specific courts
        if self.specific_courts:
            if any(specific_court in court_lower for specific_court in self.specific_courts):
                return True
            if not self.court_levels:  # If only specific courts specified
                return False
        
        # Check court levels
        if self.court_levels:
            detected_level = self._detect_court_level(court_lower)
            if detected_level in self.court_levels:
                return True
            if not self.specific_courts:  # If only court levels specified
                return False
        
        return True
    
    def _detect_court_level(self, court_text: str) -> CourtLevel:
        """Detect court level from court text."""
        court_text = court_text.lower()
        
        if 'supreme' in court_text:
            return CourtLevel.SUPREME
        elif any(term in court_text for term in ['circuit', 'court of appeals']):
            return CourtLevel.CIRCUIT
        elif 'appellate' in court_text:
            return CourtLevel.APPELLATE
        elif 'district' in court_text:
            return CourtLevel.DISTRICT
        elif 'bankruptcy' in court_text:
            return CourtLevel.BANKRUPTCY
        elif 'magistrate' in court_text:
            return CourtLevel.MAGISTRATE
        elif any(term in court_text for term in ['state', 'superior', 'county']):
            return CourtLevel.STATE
        elif any(term in court_text for term in ['municipal', 'city', 'town']):
            return CourtLevel.MUNICIPAL
        else:
            return CourtLevel.SPECIALTY
    
    def _passes_jurisdiction_filter(self, result: Dict[str, Any]) -> bool:
        """Check jurisdiction filter."""
        if self.jurisdiction is None:
            return True
        
        jurisdiction = result.get('jurisdiction') or result.get('metadata', {}).get('jurisdiction', '')
        court = result.get('court') or result.get('metadata', {}).get('court', '')
        
        # Basic federal/state filtering
        is_federal = any(term in (jurisdiction + court).lower() 
                        for term in ['federal', 'circuit', 'district', 'supreme court'])
        
        if is_federal and not self.jurisdiction.federal:
            return False
        if not is_federal and not self.jurisdiction.state:
            return False
        
        # Specific jurisdiction filtering
        jurisdiction_text = (jurisdiction + ' ' + court).lower()
        
        if self.jurisdiction.specific_states:
            if not any(state in jurisdiction_text for state in self.jurisdiction.specific_states):
                return False
        
        if self.jurisdiction.circuits:
            if not any(circuit in jurisdiction_text for circuit in self.jurisdiction.circuits):
                return False
        
        if self.jurisdiction.districts:
            if not any(district in jurisdiction_text for district in self.jurisdiction.districts):
                return False
        
        return True
    
    def _passes_document_type_filter(self, result: Dict[str, Any]) -> bool:
        """Check document type filter."""
        if self.document_types is None:
            return True
        
        doc_type = result.get('document_type') or result.get('metadata', {}).get('document_type', '')
        doc_type_lower = doc_type.lower()
        
        return any(dtype.value in doc_type_lower for dtype in self.document_types)
    
    def _passes_concept_filter(self, result: Dict[str, Any]) -> bool:
        """Check legal concept filter."""
        if self.required_concepts is None and self.excluded_concepts is None:
            return True
        
        concepts = result.get('legal_concepts', [])
        concept_text = ' '.join(concepts).lower()
        
        # Check required concepts
        if self.required_concepts:
            if not any(concept in concept_text for concept in self.required_concepts):
                return False
        
        # Check excluded concepts
        if self.excluded_concepts:
            if any(concept in concept_text for concept in self.excluded_concepts):
                return False
        
        return True
    
    def _passes_practice_area_filter(self, result: Dict[str, Any]) -> bool:
        """Check practice area filter."""
        if self.practice_areas is None:
            return True
        
        practice_areas = result.get('practice_areas', [])
        if isinstance(practice_areas, str):
            practice_areas = [practice_areas]
        
        practice_text = ' '.join(practice_areas).lower()
        
        return any(area in practice_text for area in self.practice_areas)
    
    def _passes_citation_filter(self, result: Dict[str, Any]) -> bool:
        """Check citation count filter."""
        if self.min_citations is None and self.max_citations is None:
            return True
        
        citations = result.get('citations', [])
        citation_count = len(citations) if isinstance(citations, list) else 0
        
        if self.min_citations is not None and citation_count < self.min_citations:
            return False
        
        if self.max_citations is not None and citation_count > self.max_citations:
            return False
        
        return True
    
    def _passes_quality_filter(self, result: Dict[str, Any]) -> bool:
        """Check content quality filter."""
        if self.min_content_density is not None:
            content_density = result.get('content_density', 0)
            if content_density < self.min_content_density:
                return False
        
        if self.min_legal_term_density is not None:
            legal_term_density = result.get('legal_term_density', 0)
            if legal_term_density < self.min_legal_term_density:
                return False
        
        return True
    
    def _passes_text_filter(self, result: Dict[str, Any]) -> bool:
        """Check text-based filter."""
        if self.required_terms is None and self.excluded_terms is None:
            return True
        
        text = result.get('text', '').lower()
        
        # Check required terms
        if self.required_terms:
            if not any(term in text for term in self.required_terms):
                return False
        
        # Check excluded terms
        if self.excluded_terms:
            if any(term in text for term in self.excluded_terms):
                return False
        
        return True

def create_date_filter(
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> DateRange:
    """Create a date range filter with convenient parameters."""
    
    if start_year and not start_date:
        start_date = f"{start_year}-01-01"
    if end_year and not end_date:
        end_date = f"{end_year}-12-31"
    
    return DateRange(start_date=start_date, end_date=end_date)

def create_court_filter(
    supreme_court: bool = False,
    circuit_courts: bool = False,
    district_courts: bool = False,
    state_courts: bool = False,
    specific_courts: Optional[List[str]] = None
) -> AdvancedMetadataFilter:
    """Create a court-based filter with convenient parameters."""
    
    court_levels = set()
    if supreme_court:
        court_levels.add(CourtLevel.SUPREME)
    if circuit_courts:
        court_levels.add(CourtLevel.CIRCUIT)
    if district_courts:
        court_levels.add(CourtLevel.DISTRICT)
    if state_courts:
        court_levels.add(CourtLevel.STATE)
    
    return AdvancedMetadataFilter(
        court_levels=court_levels if court_levels else None,
        specific_courts=set(specific_courts) if specific_courts else None
    )

def test_metadata_filter():
    """Test metadata filtering functionality."""
    
    # Sample results
    sample_results = [
        {
            'document_id': 'doc1',
            'text': 'Supreme Court constitutional due process case',
            'court': 'U.S. Supreme Court',
            'date_filed': '2020-01-15',
            'legal_concepts': ['constitutional:due process'],
            'citations': ['561 U.S. 186'],
            'content_density': 0.8,
            'score': 0.9
        },
        {
            'document_id': 'doc2',
            'text': 'District court contract dispute settlement',
            'court': 'U.S. District Court for S.D.N.Y.',
            'date_filed': '2023-06-10',
            'legal_concepts': ['substantive:contract'],
            'citations': [],
            'content_density': 0.6,
            'score': 0.7
        },
        {
            'document_id': 'doc3',
            'text': 'Circuit court employment discrimination appeal',
            'court': 'U.S. Court of Appeals for 2nd Circuit',
            'date_filed': '2019-12-01',
            'legal_concepts': ['substantive:employment'],
            'citations': ['760 F.3d 223'],
            'content_density': 0.9,
            'score': 0.8
        }
    ]
    
    print("🔍 METADATA FILTER TEST RESULTS")
    print("=" * 50)
    
    # Test 1: Date filtering
    print("\n1. Date Filter (2020-2023):")
    date_filter = AdvancedMetadataFilter(
        date_range=create_date_filter(start_year=2020, end_year=2023)
    )
    filtered = date_filter.apply(sample_results)
    print(f"   Filtered: {len(sample_results)} → {len(filtered)} results")
    for result in filtered:
        print(f"   - {result['document_id']}: {result['date_filed']}")
    
    # Test 2: Court filtering
    print("\n2. Court Filter (Supreme + Circuit):")
    court_filter = create_court_filter(supreme_court=True, circuit_courts=True)
    filtered = court_filter.apply(sample_results)
    print(f"   Filtered: {len(sample_results)} → {len(filtered)} results")
    for result in filtered:
        print(f"   - {result['document_id']}: {result['court']}")
    
    # Test 3: Content quality filtering
    print("\n3. Quality Filter (content_density >= 0.8):")
    quality_filter = AdvancedMetadataFilter(min_content_density=0.8)
    filtered = quality_filter.apply(sample_results)
    print(f"   Filtered: {len(sample_results)} → {len(filtered)} results")
    for result in filtered:
        print(f"   - {result['document_id']}: density={result['content_density']}")
    
    # Test 4: Combined filtering
    print("\n4. Combined Filter (Constitutional + High Quality + Recent):")
    combined_filter = AdvancedMetadataFilter(
        date_range=create_date_filter(start_year=2019),
        required_concepts={'constitutional'},
        min_content_density=0.7,
        min_score=0.8
    )
    filtered = combined_filter.apply(sample_results)
    print(f"   Filtered: {len(sample_results)} → {len(filtered)} results")
    for result in filtered:
        print(f"   - {result['document_id']}: score={result['score']}")

if __name__ == "__main__":
    test_metadata_filter()
