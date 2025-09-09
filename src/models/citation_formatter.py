#!/usr/bin/env python3
"""
Citation Formatting Logic for Legal Documents

Comprehensive citation formatting system supporting multiple legal citation styles
including Bluebook, ALWD, and custom legal formats with automatic citation
detection, parsing, and standardization.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, date
import json

logger = logging.getLogger(__name__)

class CitationStyle(Enum):
    """Supported citation styles."""
    BLUEBOOK = "bluebook"
    ALWD = "alwd"
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"
    CUSTOM = "custom"

class CitationType(Enum):
    """Types of legal citations."""
    CASE = "case"
    STATUTE = "statute"
    REGULATION = "regulation"
    CONSTITUTIONAL = "constitutional"
    LAW_REVIEW = "law_review"
    BOOK = "book"
    NEWSPAPER = "newspaper"
    WEB = "web"
    TREATY = "treaty"
    LEGISLATIVE = "legislative"

@dataclass
class ParsedCitation:
    """Parsed citation with standardized components."""
    citation_type: CitationType
    case_name: Optional[str] = None
    volume: Optional[str] = None
    reporter: Optional[str] = None
    page: Optional[str] = None
    year: Optional[str] = None
    court: Optional[str] = None
    jurisdiction: Optional[str] = None
    
    # Statute/Regulation fields
    title: Optional[str] = None
    section: Optional[str] = None
    code: Optional[str] = None
    
    # Constitutional fields
    constitution: Optional[str] = None
    article: Optional[str] = None
    amendment: Optional[str] = None
    
    # Secondary source fields
    author: Optional[str] = None
    title_text: Optional[str] = None
    publication: Optional[str] = None
    date: Optional[str] = None
    url: Optional[str] = None
    
    # Metadata
    original_text: str = ""
    confidence: float = 0.0
    pinpoint: Optional[str] = None

@dataclass
class CitationFormat:
    """Citation format specification."""
    style: CitationStyle
    template: str
    example: str
    components_required: List[str]
    components_optional: List[str] = field(default_factory=list)

class CitationParser:
    """
    Parser for legal citations with pattern recognition and extraction.
    
    Identifies and parses various types of legal citations from text,
    extracting structured components for formatting and validation.
    """
    
    def __init__(self):
        """Initialize the citation parser."""
        self.case_patterns = self._build_case_patterns()
        self.statute_patterns = self._build_statute_patterns()
        self.constitutional_patterns = self._build_constitutional_patterns()
        self.regulation_patterns = self._build_regulation_patterns()
        
        # Common reporter abbreviations
        self.reporters = {
            "U.S.": "United States Reports",
            "S. Ct.": "Supreme Court Reporter",
            "L. Ed.": "Lawyers' Edition",
            "F.3d": "Federal Reporter, Third Series",
            "F.2d": "Federal Reporter, Second Series", 
            "F. Supp.": "Federal Supplement",
            "F. Supp. 2d": "Federal Supplement, Second Series",
            "F. Supp. 3d": "Federal Supplement, Third Series"
        }
        
        # Court abbreviations
        self.courts = {
            "S.D.N.Y.": "Southern District of New York",
            "E.D. Va.": "Eastern District of Virginia",
            "N.D. Cal.": "Northern District of California",
            "D.D.C.": "District of Columbia",
            "9th Cir.": "Ninth Circuit Court of Appeals",
            "2d Cir.": "Second Circuit Court of Appeals"
        }
    
    def _build_case_patterns(self) -> List[re.Pattern]:
        """Build regex patterns for case citations."""
        patterns = [
            # Supreme Court: Brown v. Board of Education, 347 U.S. 483 (1954)
            re.compile(r'([A-Z][^,\n]+?)\s+v\.\s+([^,\n]+?),\s+(\d+)\s+(U\.S\.)\s+(\d+)\s*\((\d{4})\)', re.IGNORECASE),
            
            # Federal Reporter: Smith v. Jones, 123 F.3d 456 (9th Cir. 2001)
            re.compile(r'([A-Z][^,\n]+?)\s+v\.\s+([^,\n]+?),\s+(\d+)\s+(F\.\s*(?:2d|3d)?)\s+(\d+)\s*\(([^)]+?)\s+(\d{4})\)', re.IGNORECASE),
            
            # Federal Supplement: Doe v. Smith, 789 F. Supp. 2d 123 (S.D.N.Y. 2010)
            re.compile(r'([A-Z][^,\n]+?)\s+v\.\s+([^,\n]+?),\s+(\d+)\s+(F\.\s*Supp\.\s*(?:2d|3d)?)\s+(\d+)\s*\(([^)]+?)\s+(\d{4})\)', re.IGNORECASE),
            
            # State Court: People v. Johnson, 456 Cal. App. 4th 789 (2012)
            re.compile(r'([A-Z][^,\n]+?)\s+v\.\s+([^,\n]+?),\s+(\d+)\s+([A-Z][a-z]*\.?\s*(?:App\.?\s*)?(?:\d+[a-z]*)?)\s+(\d+)\s*\((\d{4})\)', re.IGNORECASE),
            
            # Short form: Smith, 123 F.3d at 459
            re.compile(r'([A-Z][A-Za-z\s]+),\s+(\d+)\s+((?:U\.S\.|F\.\s*(?:2d|3d)?|F\.\s*Supp\.\s*(?:2d|3d)?|[A-Z][a-z]*\.?))\s+at\s+(\d+)', re.IGNORECASE)
        ]
        return patterns
    
    def _build_statute_patterns(self) -> List[re.Pattern]:
        """Build regex patterns for statute citations."""
        patterns = [
            # USC: 42 U.S.C. § 1983
            re.compile(r'(\d+)\s+(U\.S\.C\.)\s*§\s*(\d+[a-z]*(?:\([^)]*\))?)', re.IGNORECASE),
            
            # USC with year: 42 U.S.C. § 1983 (2018)
            re.compile(r'(\d+)\s+(U\.S\.C\.)\s*§\s*(\d+[a-z]*(?:\([^)]*\))?)\s*\((\d{4})\)', re.IGNORECASE),
            
            # State statutes: Cal. Civ. Code § 1234
            re.compile(r'([A-Z][a-z]*\.?\s*[A-Z][a-z]*\.?\s*Code)\s*§\s*(\d+[a-z]*(?:\([^)]*\))?)', re.IGNORECASE),
            
            # Public Law: Pub. L. No. 111-203, § 619, 124 Stat. 1376 (2010)
            re.compile(r'Pub\.\s*L\.\s*No\.\s*([\d-]+),\s*§\s*(\d+),\s*(\d+)\s*Stat\.\s*(\d+)\s*\((\d{4})\)', re.IGNORECASE),
            
            # Session Law: 2020 Cal. Legis. Serv. Ch. 123
            re.compile(r'(\d{4})\s+([A-Z][a-z]*\.?\s*Legis\.\s*Serv\.)\s*Ch\.\s*(\d+)', re.IGNORECASE)
        ]
        return patterns
    
    def _build_constitutional_patterns(self) -> List[re.Pattern]:
        """Build regex patterns for constitutional citations."""
        patterns = [
            # U.S. Constitution: U.S. Const. amend. XIV, § 1
            re.compile(r'(U\.S\.\s*Const\.)\s*amend\.\s*([IVXLCDM]+),?\s*§?\s*(\d+)?', re.IGNORECASE),
            
            # U.S. Constitution: U.S. Const. art. I, § 8, cl. 3
            re.compile(r'(U\.S\.\s*Const\.)\s*art\.\s*([IVXLCDM]+),?\s*§\s*(\d+)(?:,?\s*cl\.\s*(\d+))?', re.IGNORECASE),
            
            # State Constitution: Cal. Const. art. I, § 7
            re.compile(r'([A-Z][a-z]*\.?\s*Const\.)\s*art\.\s*([IVXLCDM]+),?\s*§\s*(\d+)', re.IGNORECASE),
            
            # Bill of Rights: First Amendment
            re.compile(r'(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)\s+Amendment', re.IGNORECASE)
        ]
        return patterns
    
    def _build_regulation_patterns(self) -> List[re.Pattern]:
        """Build regex patterns for regulation citations."""
        patterns = [
            # CFR: 29 C.F.R. § 1630.2(g)
            re.compile(r'(\d+)\s+(C\.F\.R\.)\s*§\s*(\d+(?:\.\d+)*(?:\([^)]*\))?)', re.IGNORECASE),
            
            # Federal Register: 85 Fed. Reg. 12345 (Mar. 15, 2020)
            re.compile(r'(\d+)\s+(Fed\.\s*Reg\.)\s*(\d+)\s*\(([^)]+)\)', re.IGNORECASE),
            
            # Treasury Regulation: Treas. Reg. § 1.501(c)(3)-1
            re.compile(r'(Treas\.\s*Reg\.)\s*§\s*(\d+(?:\.\d+)*(?:\([^)]*\))*(?:-\d+)?)', re.IGNORECASE)
        ]
        return patterns
    
    def parse_citations(self, text: str) -> List[ParsedCitation]:
        """
        Parse all citations from text.
        
        Args:
            text: Text containing citations to parse
            
        Returns:
            List of ParsedCitation objects
        """
        citations = []
        
        # Parse different types of citations
        citations.extend(self._parse_case_citations(text))
        citations.extend(self._parse_statute_citations(text))
        citations.extend(self._parse_constitutional_citations(text))
        citations.extend(self._parse_regulation_citations(text))
        
        # Remove duplicates and sort by position
        seen = set()
        unique_citations = []
        for citation in citations:
            if citation.original_text not in seen:
                seen.add(citation.original_text)
                unique_citations.append(citation)
        
        return unique_citations
    
    def _parse_case_citations(self, text: str) -> List[ParsedCitation]:
        """Parse case citations from text."""
        citations = []
        
        for pattern in self.case_patterns:
            matches = pattern.finditer(text)
            for match in matches:
                try:
                    citation = self._extract_case_citation(match)
                    if citation:
                        citations.append(citation)
                except Exception as e:
                    logger.warning(f"Failed to parse case citation: {e}")
        
        return citations
    
    def _extract_case_citation(self, match: re.Match) -> Optional[ParsedCitation]:
        """Extract case citation from regex match."""
        groups = match.groups()
        
        if len(groups) >= 6:  # Full case citation
            case_name = f"{groups[0]} v. {groups[1]}"
            volume = groups[2]
            reporter = groups[3]
            page = groups[4]
            year = groups[5] if len(groups) > 5 else None
            court = groups[6] if len(groups) > 6 else None
            
            return ParsedCitation(
                citation_type=CitationType.CASE,
                case_name=case_name,
                volume=volume,
                reporter=reporter,
                page=page,
                year=year,
                court=court,
                original_text=match.group(0),
                confidence=0.9
            )
        
        elif len(groups) >= 4:  # Short form citation
            case_name = groups[0]
            volume = groups[1]
            reporter = groups[2]
            page = groups[3]
            
            return ParsedCitation(
                citation_type=CitationType.CASE,
                case_name=case_name,
                volume=volume,
                reporter=reporter,
                page=page,
                original_text=match.group(0),
                confidence=0.7
            )
        
        return None
    
    def _parse_statute_citations(self, text: str) -> List[ParsedCitation]:
        """Parse statute citations from text."""
        citations = []
        
        for pattern in self.statute_patterns:
            matches = pattern.finditer(text)
            for match in matches:
                try:
                    citation = self._extract_statute_citation(match)
                    if citation:
                        citations.append(citation)
                except Exception as e:
                    logger.warning(f"Failed to parse statute citation: {e}")
        
        return citations
    
    def _extract_statute_citation(self, match: re.Match) -> Optional[ParsedCitation]:
        """Extract statute citation from regex match."""
        groups = match.groups()
        
        if "U.S.C." in match.group(0):
            # USC citation
            title = groups[0] if groups else None
            code = groups[1] if len(groups) > 1 else "U.S.C."
            section = groups[2] if len(groups) > 2 else None
            year = groups[3] if len(groups) > 3 else None
            
            return ParsedCitation(
                citation_type=CitationType.STATUTE,
                title=title,
                code=code,
                section=section,
                year=year,
                original_text=match.group(0),
                confidence=0.95
            )
        
        elif "Code" in match.group(0):
            # State code citation
            code = groups[0] if groups else None
            section = groups[1] if len(groups) > 1 else None
            
            return ParsedCitation(
                citation_type=CitationType.STATUTE,
                code=code,
                section=section,
                original_text=match.group(0),
                confidence=0.9
            )
        
        return None
    
    def _parse_constitutional_citations(self, text: str) -> List[ParsedCitation]:
        """Parse constitutional citations from text."""
        citations = []
        
        for pattern in self.constitutional_patterns:
            matches = pattern.finditer(text)
            for match in matches:
                try:
                    citation = self._extract_constitutional_citation(match)
                    if citation:
                        citations.append(citation)
                except Exception as e:
                    logger.warning(f"Failed to parse constitutional citation: {e}")
        
        return citations
    
    def _extract_constitutional_citation(self, match: re.Match) -> Optional[ParsedCitation]:
        """Extract constitutional citation from regex match."""
        groups = match.groups()
        text = match.group(0)
        
        if "amend" in text.lower():
            # Amendment citation
            constitution = groups[0] if groups else "U.S. Const."
            amendment = groups[1] if len(groups) > 1 else None
            section = groups[2] if len(groups) > 2 else None
            
            return ParsedCitation(
                citation_type=CitationType.CONSTITUTIONAL,
                constitution=constitution,
                amendment=amendment,
                section=section,
                original_text=text,
                confidence=0.95
            )
        
        elif "art" in text.lower():
            # Article citation
            constitution = groups[0] if groups else "U.S. Const."
            article = groups[1] if len(groups) > 1 else None
            section = groups[2] if len(groups) > 2 else None
            
            return ParsedCitation(
                citation_type=CitationType.CONSTITUTIONAL,
                constitution=constitution,
                article=article,
                section=section,
                original_text=text,
                confidence=0.95
            )
        
        elif "Amendment" in text:
            # Named amendment
            amendment_name = groups[0] if groups else None
            
            return ParsedCitation(
                citation_type=CitationType.CONSTITUTIONAL,
                constitution="U.S. Const.",
                amendment=amendment_name,
                original_text=text,
                confidence=0.9
            )
        
        return None
    
    def _parse_regulation_citations(self, text: str) -> List[ParsedCitation]:
        """Parse regulation citations from text."""
        citations = []
        
        for pattern in self.regulation_patterns:
            matches = pattern.finditer(text)
            for match in matches:
                try:
                    citation = self._extract_regulation_citation(match)
                    if citation:
                        citations.append(citation)
                except Exception as e:
                    logger.warning(f"Failed to parse regulation citation: {e}")
        
        return citations
    
    def _extract_regulation_citation(self, match: re.Match) -> Optional[ParsedCitation]:
        """Extract regulation citation from regex match."""
        groups = match.groups()
        text = match.group(0)
        
        if "C.F.R." in text:
            # CFR citation
            title = groups[0] if groups else None
            code = groups[1] if len(groups) > 1 else "C.F.R."
            section = groups[2] if len(groups) > 2 else None
            
            return ParsedCitation(
                citation_type=CitationType.REGULATION,
                title=title,
                code=code,
                section=section,
                original_text=text,
                confidence=0.95
            )
        
        elif "Fed. Reg." in text:
            # Federal Register citation
            volume = groups[0] if groups else None
            publication = groups[1] if len(groups) > 1 else "Fed. Reg."
            page = groups[2] if len(groups) > 2 else None
            date = groups[3] if len(groups) > 3 else None
            
            return ParsedCitation(
                citation_type=CitationType.REGULATION,
                volume=volume,
                publication=publication,
                page=page,
                date=date,
                original_text=text,
                confidence=0.9
            )
        
        return None

class CitationFormatter:
    """
    Citation formatter for multiple legal citation styles.
    
    Formats parsed citations according to various legal citation styles
    including Bluebook, ALWD, and custom formats.
    """
    
    def __init__(self):
        """Initialize the citation formatter."""
        self.formats = self._initialize_formats()
    
    def _initialize_formats(self) -> Dict[CitationStyle, Dict[CitationType, CitationFormat]]:
        """Initialize citation format specifications."""
        formats = {}
        
        # Bluebook formats
        formats[CitationStyle.BLUEBOOK] = {
            CitationType.CASE: CitationFormat(
                style=CitationStyle.BLUEBOOK,
                template="{case_name}, {volume} {reporter} {page} ({court} {year})",
                example="Brown v. Board of Educ., 347 U.S. 483 (1954)",
                components_required=["case_name", "volume", "reporter", "page", "year"],
                components_optional=["court", "pinpoint"]
            ),
            CitationType.STATUTE: CitationFormat(
                style=CitationStyle.BLUEBOOK,
                template="{title} U.S.C. § {section} ({year})",
                example="42 U.S.C. § 1983 (2018)",
                components_required=["title", "section"],
                components_optional=["year"]
            ),
            CitationType.CONSTITUTIONAL: CitationFormat(
                style=CitationStyle.BLUEBOOK,
                template="U.S. Const. {element}",
                example="U.S. Const. amend. XIV, § 1",
                components_required=["constitution"],
                components_optional=["article", "amendment", "section"]
            ),
            CitationType.REGULATION: CitationFormat(
                style=CitationStyle.BLUEBOOK,
                template="{title} C.F.R. § {section} ({year})",
                example="29 C.F.R. § 1630.2(g) (2020)",
                components_required=["title", "section"],
                components_optional=["year"]
            )
        }
        
        # ALWD formats (similar to Bluebook with minor differences)
        formats[CitationStyle.ALWD] = {
            CitationType.CASE: CitationFormat(
                style=CitationStyle.ALWD,
                template="{case_name}, {volume} {reporter} {page} ({court} {year})",
                example="Brown v. Board of Education, 347 U.S. 483 (1954)",
                components_required=["case_name", "volume", "reporter", "page", "year"],
                components_optional=["court", "pinpoint"]
            ),
            CitationType.STATUTE: CitationFormat(
                style=CitationStyle.ALWD,
                template="{title} U.S.C. § {section} ({year})",
                example="42 U.S.C. § 1983 (2018)",
                components_required=["title", "section"],
                components_optional=["year"]
            )
        }
        
        return formats
    
    def format_citation(
        self,
        citation: ParsedCitation,
        style: CitationStyle = CitationStyle.BLUEBOOK,
        include_pinpoint: bool = True
    ) -> str:
        """
        Format a parsed citation according to specified style.
        
        Args:
            citation: ParsedCitation to format
            style: Citation style to use
            include_pinpoint: Whether to include pinpoint citations
            
        Returns:
            Formatted citation string
        """
        try:
            if style not in self.formats:
                logger.warning(f"Style {style} not supported, using Bluebook")
                style = CitationStyle.BLUEBOOK
            
            if citation.citation_type not in self.formats[style]:
                logger.warning(f"Citation type {citation.citation_type} not supported for {style}")
                return citation.original_text
            
            format_spec = self.formats[style][citation.citation_type]
            
            # Prepare formatting variables
            format_vars = self._prepare_format_variables(citation)
            
            # Apply specific formatting logic by citation type
            if citation.citation_type == CitationType.CASE:
                return self._format_case_citation(citation, format_spec, format_vars, include_pinpoint)
            elif citation.citation_type == CitationType.STATUTE:
                return self._format_statute_citation(citation, format_spec, format_vars)
            elif citation.citation_type == CitationType.CONSTITUTIONAL:
                return self._format_constitutional_citation(citation, format_spec, format_vars)
            elif citation.citation_type == CitationType.REGULATION:
                return self._format_regulation_citation(citation, format_spec, format_vars)
            else:
                return citation.original_text
                
        except Exception as e:
            logger.error(f"Citation formatting failed: {e}")
            return citation.original_text
    
    def _prepare_format_variables(self, citation: ParsedCitation) -> Dict[str, str]:
        """Prepare variables for citation formatting."""
        vars_dict = {}
        
        # Add all citation fields as potential variables
        for field_name in citation.__dataclass_fields__:
            value = getattr(citation, field_name)
            if value is not None:
                vars_dict[field_name] = str(value)
        
        return vars_dict
    
    def _format_case_citation(
        self,
        citation: ParsedCitation,
        format_spec: CitationFormat,
        format_vars: Dict[str, str],
        include_pinpoint: bool
    ) -> str:
        """Format case citation."""
        components = []
        
        # Case name
        if citation.case_name:
            components.append(citation.case_name)
        
        # Volume, reporter, page
        if citation.volume and citation.reporter and citation.page:
            citation_part = f"{citation.volume} {citation.reporter} {citation.page}"
            if include_pinpoint and citation.pinpoint:
                citation_part += f", {citation.pinpoint}"
            components.append(citation_part)
        
        # Court and year
        court_year_parts = []
        if citation.court and citation.court.strip():
            court_year_parts.append(citation.court)
        if citation.year:
            court_year_parts.append(citation.year)
        
        if court_year_parts:
            components.append(f"({' '.join(court_year_parts)})")
        
        return ", ".join(components)
    
    def _format_statute_citation(
        self,
        citation: ParsedCitation,
        format_spec: CitationFormat,
        format_vars: Dict[str, str]
    ) -> str:
        """Format statute citation."""
        components = []
        
        if citation.title and citation.section:
            base = f"{citation.title} U.S.C. § {citation.section}"
            components.append(base)
        
        if citation.year:
            components.append(f"({citation.year})")
        
        return " ".join(components)
    
    def _format_constitutional_citation(
        self,
        citation: ParsedCitation,
        format_spec: CitationFormat,
        format_vars: Dict[str, str]
    ) -> str:
        """Format constitutional citation."""
        parts = ["U.S. Const."]
        
        if citation.amendment:
            if citation.amendment.isdigit():
                parts.append(f"amend. {citation.amendment}")
            else:
                parts.append(f"amend. {citation.amendment}")
        elif citation.article:
            parts.append(f"art. {citation.article}")
        
        if citation.section:
            parts.append(f"§ {citation.section}")
        
        return " ".join(parts)
    
    def _format_regulation_citation(
        self,
        citation: ParsedCitation,
        format_spec: CitationFormat,
        format_vars: Dict[str, str]
    ) -> str:
        """Format regulation citation."""
        components = []
        
        if citation.title and citation.section:
            base = f"{citation.title} C.F.R. § {citation.section}"
            components.append(base)
        
        if citation.year:
            components.append(f"({citation.year})")
        
        return " ".join(components)
    
    def format_citation_list(
        self,
        citations: List[ParsedCitation],
        style: CitationStyle = CitationStyle.BLUEBOOK,
        group_by_type: bool = True
    ) -> str:
        """
        Format a list of citations.
        
        Args:
            citations: List of citations to format
            style: Citation style to use
            group_by_type: Whether to group citations by type
            
        Returns:
            Formatted citation list
        """
        if not citations:
            return ""
        
        formatted_citations = []
        
        if group_by_type:
            # Group by citation type
            by_type = {}
            for citation in citations:
                if citation.citation_type not in by_type:
                    by_type[citation.citation_type] = []
                by_type[citation.citation_type].append(citation)
            
            # Format each group
            for citation_type in [CitationType.CONSTITUTIONAL, CitationType.STATUTE, 
                                CitationType.REGULATION, CitationType.CASE]:
                if citation_type in by_type:
                    type_citations = by_type[citation_type]
                    formatted_group = []
                    for citation in type_citations:
                        formatted = self.format_citation(citation, style)
                        if formatted:
                            formatted_group.append(formatted)
                    
                    if formatted_group:
                        formatted_citations.extend(formatted_group)
        else:
            # Format in original order
            for citation in citations:
                formatted = self.format_citation(citation, style)
                if formatted:
                    formatted_citations.append(formatted)
        
        return "; ".join(formatted_citations)

class CitationManager:
    """
    Complete citation management system.
    
    Combines parsing and formatting capabilities with citation validation,
    normalization, and integration with legal document processing.
    """
    
    def __init__(self):
        """Initialize the citation manager."""
        self.parser = CitationParser()
        self.formatter = CitationFormatter()
    
    def process_text_citations(
        self,
        text: str,
        style: CitationStyle = CitationStyle.BLUEBOOK,
        normalize: bool = True
    ) -> Tuple[str, List[ParsedCitation]]:
        """
        Process all citations in text, optionally normalizing them.
        
        Args:
            text: Text containing citations
            style: Citation style for formatting
            normalize: Whether to normalize citations in text
            
        Returns:
            Tuple of (processed_text, list_of_citations)
        """
        # Parse citations
        citations = self.parser.parse_citations(text)
        
        if not normalize:
            return text, citations
        
        # Normalize citations in text
        processed_text = text
        for citation in sorted(citations, key=lambda c: len(c.original_text), reverse=True):
            formatted = self.formatter.format_citation(citation, style)
            if formatted and formatted != citation.original_text:
                processed_text = processed_text.replace(citation.original_text, formatted)
        
        return processed_text, citations
    
    def generate_citation_summary(self, citations: List[ParsedCitation]) -> Dict[str, Any]:
        """Generate summary statistics for a list of citations."""
        if not citations:
            return {"total": 0}
        
        by_type = {}
        by_court = {}
        years = []
        
        for citation in citations:
            # Count by type
            citation_type = citation.citation_type.value
            by_type[citation_type] = by_type.get(citation_type, 0) + 1
            
            # Count by court
            if citation.court:
                by_court[citation.court] = by_court.get(citation.court, 0) + 1
            
            # Collect years
            if citation.year and citation.year.isdigit():
                years.append(int(citation.year))
        
        summary = {
            "total": len(citations),
            "by_type": by_type,
            "by_court": by_court,
            "year_range": {
                "earliest": min(years) if years else None,
                "latest": max(years) if years else None,
                "span": max(years) - min(years) + 1 if years else 0
            },
            "high_confidence": len([c for c in citations if c.confidence > 0.8])
        }
        
        return summary
    
    def validate_citations(self, citations: List[ParsedCitation]) -> List[Dict[str, Any]]:
        """Validate citations and return validation results."""
        validation_results = []
        
        for citation in citations:
            result = {
                "citation": citation.original_text,
                "type": citation.citation_type.value,
                "valid": True,
                "issues": []
            }
            
            # Validate based on citation type
            if citation.citation_type == CitationType.CASE:
                if not citation.case_name:
                    result["issues"].append("Missing case name")
                if not citation.volume or not citation.reporter or not citation.page:
                    result["issues"].append("Incomplete case citation")
                if not citation.year:
                    result["issues"].append("Missing year")
            
            elif citation.citation_type == CitationType.STATUTE:
                if not citation.title or not citation.section:
                    result["issues"].append("Incomplete statute citation")
            
            elif citation.citation_type == CitationType.CONSTITUTIONAL:
                if not citation.constitution:
                    result["issues"].append("Missing constitutional document")
            
            result["valid"] = len(result["issues"]) == 0
            validation_results.append(result)
        
        return validation_results

def test_citation_system():
    """Test the complete citation system."""
    print("🚀 Testing Citation Formatting System...")
    print("=" * 50)
    
    manager = CitationManager()
    
    # Test text with various citations
    test_text = """
    The Supreme Court held in Brown v. Board of Education, 347 U.S. 483 (1954), that separate 
    educational facilities are inherently unequal. This principle was later applied in 
    Loving v. Virginia, 388 U.S. 1 (1967). The Civil Rights Act, 42 U.S.C. § 1983, provides 
    a remedy for civil rights violations. Constitutional protections are found in U.S. Const. 
    amend. XIV, § 1, which guarantees equal protection under law.
    """
    
    print("📄 Test text with citations:")
    print(test_text[:200] + "...")
    
    # Process citations
    processed_text, citations = manager.process_text_citations(
        test_text,
        style=CitationStyle.BLUEBOOK,
        normalize=True
    )
    
    print(f"\n🔍 Found {len(citations)} citations:")
    for i, citation in enumerate(citations, 1):
        print(f"  {i}. {citation.citation_type.value}: {citation.original_text}")
        if citation.case_name:
            print(f"     Case: {citation.case_name}")
        if citation.title and citation.section:
            print(f"     Statute: {citation.title} U.S.C. § {citation.section}")
    
    # Test formatting
    print(f"\n📝 Formatted citations (Bluebook style):")
    for citation in citations:
        formatted = manager.formatter.format_citation(citation, CitationStyle.BLUEBOOK)
        print(f"  Original: {citation.original_text}")
        print(f"  Formatted: {formatted}")
        print()
    
    # Generate summary
    summary = manager.generate_citation_summary(citations)
    print(f"📊 Citation summary:")
    print(f"  Total citations: {summary['total']}")
    print(f"  By type: {summary['by_type']}")
    print(f"  Year range: {summary['year_range']}")
    
    # Validate citations
    validation = manager.validate_citations(citations)
    valid_count = sum(1 for v in validation if v['valid'])
    print(f"✅ Valid citations: {valid_count}/{len(citations)}")
    
    print("\n✅ Citation system test completed!")

if __name__ == "__main__":
    test_citation_system()
