#!/usr/bin/env python3
"""
Citation Validator for Legal RAG System

Validates the accuracy and completeness of legal citations in generated responses.
Supports multiple citation formats including Bluebook, ALWD, and custom formats.
"""

import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json

logger = logging.getLogger(__name__)

@dataclass
class Citation:
    """Represents a parsed legal citation."""
    raw_text: str
    citation_type: str  # case, statute, regulation, constitutional, secondary
    case_name: Optional[str] = None
    volume: Optional[str] = None
    reporter: Optional[str] = None
    page: Optional[str] = None
    year: Optional[str] = None
    court: Optional[str] = None
    statute_title: Optional[str] = None
    section: Optional[str] = None
    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)

@dataclass
class ValidationResult:
    """Results of citation validation analysis."""
    total_citations: int = 0
    valid_citations: int = 0
    invalid_citations: int = 0
    citation_types: Dict[str, int] = field(default_factory=dict)
    missing_components: List[str] = field(default_factory=list)
    accuracy_score: float = 0.0
    completeness_score: float = 0.0
    parsed_citations: List[Citation] = field(default_factory=list)

class CitationValidator:
    """Comprehensive citation validation system."""
    
    def __init__(self):
        """Initialize citation validator with patterns and databases."""
        self.citation_patterns = self._initialize_patterns()
        self.known_reporters = self._load_reporter_database()
        self.court_abbreviations = self._load_court_database()
        
        logger.info("📚 Citation Validator initialized")
    
    def _initialize_patterns(self) -> Dict[str, re.Pattern]:
        """Initialize regex patterns for different citation types."""
        return {
            # Case citations - Bluebook format
            "case_full": re.compile(
                r'(?P<case_name>[A-Z][a-zA-Z\s&\.]+v\.\s[A-Z][a-zA-Z\s&\.]+),?\s+'
                r'(?P<volume>\d+)\s+(?P<reporter>[A-Z][a-z]*\.?\s?\d*d?)\s+'
                r'(?P<page>\d+)(?:\s*,\s*(?P<pinpoint>\d+))?\s*'
                r'\((?P<court>[A-Z][a-z\.]*\.?\s*)?(?P<year>\d{4})\)',
                re.IGNORECASE
            ),
            
            "case_short": re.compile(
                r'(?P<case_name>[A-Z][a-zA-Z\s]+v\.\s[A-Z][a-zA-Z\s]+)',
                re.IGNORECASE
            ),
            
            # Federal statutes
            "federal_statute": re.compile(
                r'(?P<title>\d+)\s+U\.S\.C\.?\s+§\s*(?P<section>[\d\w\-\(\)]+)',
                re.IGNORECASE
            ),
            
            # State statutes
            "state_statute": re.compile(
                r'(?P<state>[A-Z][a-z]+)\s+(?P<code>Code|Stat\.?|Rev\.\s*Stat\.?)\s+'
                r'(?:§\s*)?(?P<section>[\d\w\-\.\(\)]+)',
                re.IGNORECASE
            ),
            
            # Constitutional provisions
            "constitution": re.compile(
                r'(?P<level>U\.S\.|[A-Z][a-z]+)?\s*Const\.?\s+'
                r'(?:art\.?\s*(?P<article>[IVX]+)(?:\s*,\s*)?)?'
                r'(?:§\s*(?P<section>\d+)(?:\s*,\s*)?)?'
                r'(?:amend\.?\s*(?P<amendment>[IVX]+|\d+))?',
                re.IGNORECASE
            ),
            
            # Regulations
            "regulation": re.compile(
                r'(?P<title>\d+)\s+C\.F\.R\.?\s+§?\s*(?P<section>[\d\.]+)',
                re.IGNORECASE
            ),
            
            # Restatements
            "restatement": re.compile(
                r'Restatement\s+(?:\((?P<series>Second|Third|Fourth)\)\s+)?'
                r'of\s+(?P<subject>[A-Z][a-zA-Z\s]+)\s*'
                r'§\s*(?P<section>\d+)',
                re.IGNORECASE
            ),
            
            # Law reviews
            "law_review": re.compile(
                r'(?P<author>[A-Z][a-zA-Z\s\.]+),\s*'
                r'(?P<title>[A-Z][a-zA-Z\s:]+),\s*'
                r'(?P<volume>\d+)\s+(?P<journal>[A-Z][a-zA-Z\s\.]+)\s+'
                r'(?P<page>\d+)(?:\s*,\s*(?P<pinpoint>\d+))?\s*'
                r'\((?P<year>\d{4})\)',
                re.IGNORECASE
            )
        }
    
    def _load_reporter_database(self) -> Dict[str, Dict[str, Any]]:
        """Load database of known legal reporters."""
        return {
            # Federal reporters
            "U.S.": {"type": "federal", "court": "Supreme Court", "full_name": "United States Reports"},
            "S. Ct.": {"type": "federal", "court": "Supreme Court", "full_name": "Supreme Court Reporter"},
            "L. Ed.": {"type": "federal", "court": "Supreme Court", "full_name": "Lawyers' Edition"},
            "F.": {"type": "federal", "court": "Courts of Appeals", "full_name": "Federal Reporter"},
            "F.2d": {"type": "federal", "court": "Courts of Appeals", "full_name": "Federal Reporter Second"},
            "F.3d": {"type": "federal", "court": "Courts of Appeals", "full_name": "Federal Reporter Third"},
            "F.4th": {"type": "federal", "court": "Courts of Appeals", "full_name": "Federal Reporter Fourth"},
            "F. Supp.": {"type": "federal", "court": "District Courts", "full_name": "Federal Supplement"},
            "F. Supp. 2d": {"type": "federal", "court": "District Courts", "full_name": "Federal Supplement Second"},
            "F. Supp. 3d": {"type": "federal", "court": "District Courts", "full_name": "Federal Supplement Third"},
            
            # State reporters (sample)
            "Cal.": {"type": "state", "jurisdiction": "California", "full_name": "California Reports"},
            "Cal. 2d": {"type": "state", "jurisdiction": "California", "full_name": "California Reports Second"},
            "Cal. 3d": {"type": "state", "jurisdiction": "California", "full_name": "California Reports Third"},
            "Cal. 4th": {"type": "state", "jurisdiction": "California", "full_name": "California Reports Fourth"},
            "N.Y.": {"type": "state", "jurisdiction": "New York", "full_name": "New York Reports"},
            "N.Y.2d": {"type": "state", "jurisdiction": "New York", "full_name": "New York Reports Second"},
            "Tex.": {"type": "state", "jurisdiction": "Texas", "full_name": "Texas Reports"},
            
            # Regional reporters
            "A.": {"type": "regional", "region": "Atlantic", "full_name": "Atlantic Reporter"},
            "A.2d": {"type": "regional", "region": "Atlantic", "full_name": "Atlantic Reporter Second"},
            "A.3d": {"type": "regional", "region": "Atlantic", "full_name": "Atlantic Reporter Third"},
            "P.": {"type": "regional", "region": "Pacific", "full_name": "Pacific Reporter"},
            "P.2d": {"type": "regional", "region": "Pacific", "full_name": "Pacific Reporter Second"},
            "P.3d": {"type": "regional", "region": "Pacific", "full_name": "Pacific Reporter Third"},
            "N.E.": {"type": "regional", "region": "Northeastern", "full_name": "Northeastern Reporter"},
            "N.E.2d": {"type": "regional", "region": "Northeastern", "full_name": "Northeastern Reporter Second"},
            "N.E.3d": {"type": "regional", "region": "Northeastern", "full_name": "Northeastern Reporter Third"},
            "S.E.": {"type": "regional", "region": "Southeastern", "full_name": "Southeastern Reporter"},
            "S.E.2d": {"type": "regional", "region": "Southeastern", "full_name": "Southeastern Reporter Second"},
            "So.": {"type": "regional", "region": "Southern", "full_name": "Southern Reporter"},
            "So. 2d": {"type": "regional", "region": "Southern", "full_name": "Southern Reporter Second"},
            "So. 3d": {"type": "regional", "region": "Southern", "full_name": "Southern Reporter Third"},
            "S.W.": {"type": "regional", "region": "Southwestern", "full_name": "Southwestern Reporter"},
            "S.W.2d": {"type": "regional", "region": "Southwestern", "full_name": "Southwestern Reporter Second"},
            "S.W.3d": {"type": "regional", "region": "Southwestern", "full_name": "Southwestern Reporter Third"},
            "N.W.": {"type": "regional", "region": "Northwestern", "full_name": "Northwestern Reporter"},
            "N.W.2d": {"type": "regional", "region": "Northwestern", "full_name": "Northwestern Reporter Second"}
        }
    
    def _load_court_database(self) -> Dict[str, str]:
        """Load database of court abbreviations."""
        return {
            # Federal courts
            "D.C. Cir.": "United States Court of Appeals for the D.C. Circuit",
            "1st Cir.": "United States Court of Appeals for the First Circuit",
            "2d Cir.": "United States Court of Appeals for the Second Circuit",
            "3d Cir.": "United States Court of Appeals for the Third Circuit",
            "4th Cir.": "United States Court of Appeals for the Fourth Circuit",
            "5th Cir.": "United States Court of Appeals for the Fifth Circuit",
            "6th Cir.": "United States Court of Appeals for the Sixth Circuit",
            "7th Cir.": "United States Court of Appeals for the Seventh Circuit",
            "8th Cir.": "United States Court of Appeals for the Eighth Circuit",
            "9th Cir.": "United States Court of Appeals for the Ninth Circuit",
            "10th Cir.": "United States Court of Appeals for the Tenth Circuit",
            "11th Cir.": "United States Court of Appeals for the Eleventh Circuit",
            "Fed. Cir.": "United States Court of Appeals for the Federal Circuit",
            
            # District courts (sample)
            "S.D.N.Y.": "United States District Court for the Southern District of New York",
            "E.D.N.Y.": "United States District Court for the Eastern District of New York",
            "C.D. Cal.": "United States District Court for the Central District of California",
            "N.D. Cal.": "United States District Court for the Northern District of California",
            
            # State supreme courts (sample)
            "Cal.": "California Supreme Court",
            "N.Y.": "New York Court of Appeals",
            "Tex.": "Texas Supreme Court",
            "Fla.": "Florida Supreme Court"
        }
    
    async def validate_citations(self, text: str, expected_citations: Optional[List[str]] = None) -> ValidationResult:
        """Validate all citations found in text."""
        logger.info(f"🔍 Validating citations in text ({len(text)} characters)")
        
        # Find all citations
        citations = await self.extract_citations(text)
        
        # Validate each citation
        validated_citations = []
        for citation in citations:
            validated_citation = await self.validate_single_citation(citation)
            validated_citations.append(validated_citation)
        
        # Calculate statistics
        total_citations = len(validated_citations)
        valid_citations = sum(1 for c in validated_citations if c.is_valid)
        invalid_citations = total_citations - valid_citations
        
        # Count citation types
        citation_types = {}
        for citation in validated_citations:
            citation_types[citation.citation_type] = citation_types.get(citation.citation_type, 0) + 1
        
        # Calculate accuracy score
        accuracy_score = valid_citations / total_citations if total_citations > 0 else 0.0
        
        # Check completeness against expected citations
        completeness_score = 0.0
        if expected_citations:
            found_expected = 0
            for expected in expected_citations:
                if any(expected.lower() in c.raw_text.lower() for c in validated_citations):
                    found_expected += 1
            completeness_score = found_expected / len(expected_citations)
        
        # Identify missing components
        missing_components = []
        for citation in validated_citations:
            if not citation.is_valid:
                missing_components.extend(citation.validation_errors)
        
        result = ValidationResult(
            total_citations=total_citations,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            citation_types=citation_types,
            missing_components=list(set(missing_components)),
            accuracy_score=accuracy_score,
            completeness_score=completeness_score,
            parsed_citations=validated_citations
        )
        
        logger.info(f"✅ Citation validation complete: {valid_citations}/{total_citations} valid ({accuracy_score:.2%})")
        return result
    
    async def extract_citations(self, text: str) -> List[Citation]:
        """Extract all citations from text using pattern matching."""
        citations = []
        
        # Search for each citation type
        for citation_type, pattern in self.citation_patterns.items():
            matches = pattern.finditer(text)
            
            for match in matches:
                citation = Citation(
                    raw_text=match.group(0),
                    citation_type=self._determine_citation_type(citation_type, match)
                )
                
                # Extract components based on citation type
                self._extract_citation_components(citation, citation_type, match)
                citations.append(citation)
        
        # Remove duplicates based on raw text
        seen = set()
        unique_citations = []
        for citation in citations:
            if citation.raw_text not in seen:
                seen.add(citation.raw_text)
                unique_citations.append(citation)
        
        return unique_citations
    
    def _determine_citation_type(self, pattern_type: str, match: re.Match) -> str:
        """Determine the specific citation type from pattern match."""
        if pattern_type.startswith("case"):
            return "case"
        elif "statute" in pattern_type:
            return "statute"
        elif pattern_type == "constitution":
            return "constitutional"
        elif pattern_type == "regulation":
            return "regulation"
        elif pattern_type == "restatement":
            return "secondary"
        elif pattern_type == "law_review":
            return "secondary"
        else:
            return "unknown"
    
    def _extract_citation_components(self, citation: Citation, pattern_type: str, match: re.Match):
        """Extract specific components from citation match."""
        groups = match.groupdict()
        
        if pattern_type.startswith("case"):
            citation.case_name = groups.get("case_name")
            citation.volume = groups.get("volume")
            citation.reporter = groups.get("reporter")
            citation.page = groups.get("page")
            citation.year = groups.get("year")
            citation.court = groups.get("court")
        
        elif "statute" in pattern_type:
            citation.statute_title = groups.get("title")
            citation.section = groups.get("section")
        
        elif pattern_type == "constitution":
            citation.section = groups.get("section") or groups.get("amendment")
    
    async def validate_single_citation(self, citation: Citation) -> Citation:
        """Validate a single citation for completeness and accuracy."""
        errors = []
        
        if citation.citation_type == "case":
            # Validate case citation components
            if not citation.case_name:
                errors.append("Missing case name")
            elif not re.match(r'^[A-Z].*v\..*[A-Z]', citation.case_name):
                errors.append("Invalid case name format")
            
            if not citation.volume:
                errors.append("Missing volume number")
            elif not citation.volume.isdigit():
                errors.append("Invalid volume format")
            
            if not citation.reporter:
                errors.append("Missing reporter")
            elif citation.reporter not in self.known_reporters:
                # Check for common variations
                reporter_clean = citation.reporter.replace(" ", "").replace(".", "")
                known_clean = [r.replace(" ", "").replace(".", "") for r in self.known_reporters.keys()]
                if reporter_clean not in known_clean:
                    errors.append("Unknown reporter")
            
            if not citation.page:
                errors.append("Missing page number")
            elif not citation.page.isdigit():
                errors.append("Invalid page format")
            
            if not citation.year:
                errors.append("Missing year")
            elif not re.match(r'^\d{4}$', citation.year):
                errors.append("Invalid year format")
            elif int(citation.year) < 1600 or int(citation.year) > datetime.now().year:
                errors.append("Unrealistic year")
        
        elif citation.citation_type == "statute":
            if not citation.statute_title:
                errors.append("Missing statute title")
            
            if not citation.section:
                errors.append("Missing section number")
        
        elif citation.citation_type == "constitutional":
            # Constitutional citations are generally valid if they match the pattern
            pass
        
        # Set validation status
        citation.is_valid = len(errors) == 0
        citation.validation_errors = errors
        
        return citation
    
    def get_citation_suggestions(self, invalid_citation: Citation) -> List[str]:
        """Provide suggestions for fixing invalid citations."""
        suggestions = []
        
        for error in invalid_citation.validation_errors:
            if "case name" in error:
                suggestions.append("Ensure case name follows 'Plaintiff v. Defendant' format")
            elif "reporter" in error:
                suggestions.append("Use standard reporter abbreviations (e.g., F.3d, U.S., Cal.)")
            elif "volume" in error:
                suggestions.append("Volume should be a number")
            elif "page" in error:
                suggestions.append("Page should be a number")
            elif "year" in error:
                suggestions.append("Year should be four digits (e.g., 2023)")
        
        return suggestions
    
    def format_citation_bluebook(self, citation: Citation) -> str:
        """Format citation according to Bluebook style."""
        if citation.citation_type == "case":
            formatted = f"{citation.case_name}, {citation.volume} {citation.reporter} {citation.page}"
            if citation.court and citation.year:
                formatted += f" ({citation.court} {citation.year})"
            elif citation.year:
                formatted += f" ({citation.year})"
            return formatted
        
        elif citation.citation_type == "statute":
            return f"{citation.statute_title} U.S.C. § {citation.section}"
        
        return citation.raw_text

# Example usage and testing
if __name__ == "__main__":
    async def test_citation_validator():
        """Test the citation validator with sample text."""
        validator = CitationValidator()
        
        sample_text = """
        In Brown v. Board of Education, 347 U.S. 483 (1954), the Supreme Court held that 
        separate educational facilities are inherently unequal. This decision overruled 
        Plessy v. Ferguson, 163 U.S. 537 (1896). The Court relied on the Equal Protection 
        Clause of the Fourteenth Amendment, U.S. Const. amend. XIV, § 1.
        
        Similar principles apply under 42 U.S.C. § 1983, which provides a cause of action
        for civil rights violations. See also Monell v. Dept. of Social Services, 436 U.S. 658 (1978).
        """
        
        result = await validator.validate_citations(sample_text)
        
        print(f"Citation Validation Results:")
        print(f"Total Citations: {result.total_citations}")
        print(f"Valid Citations: {result.valid_citations}")
        print(f"Accuracy Score: {result.accuracy_score:.2%}")
        print(f"Citation Types: {result.citation_types}")
        
        for citation in result.parsed_citations:
            print(f"\nCitation: {citation.raw_text}")
            print(f"Type: {citation.citation_type}")
            print(f"Valid: {citation.is_valid}")
            if citation.validation_errors:
                print(f"Errors: {citation.validation_errors}")
    
    import asyncio
    asyncio.run(test_citation_validator())
