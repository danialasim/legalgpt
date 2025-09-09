#!/usr/bin/env python3
"""
Legal Query Preprocessing Module

Handles preprocessing of legal queries including:
- Legal citation extraction and normalization
- Entity recognition for legal concepts
- Query cleaning and standardization
- Legal abbreviation expansion
"""

import re
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import string

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except (ImportError, OSError):
    logging.warning("SpaCy not available. Using basic preprocessing.")
    HAS_SPACY = False
    nlp = None

logger = logging.getLogger(__name__)

class QueryType(Enum):
    """Legal query types for specialized preprocessing."""
    CONSTITUTIONAL = "constitutional"
    STATUTORY = "statutory"
    CASE_LAW = "case_law"
    PROCEDURAL = "procedural"
    CONTRACTUAL = "contractual"
    CRIMINAL = "criminal"
    CIVIL = "civil"
    ADMINISTRATIVE = "administrative"
    GENERAL = "general"

@dataclass
class ProcessedQuery:
    """Processed query with extracted information."""
    original_query: str
    cleaned_query: str
    normalized_query: str
    extracted_citations: List[str]
    legal_entities: List[str]
    query_type: QueryType
    key_terms: List[str]
    expanded_terms: List[str]
    confidence: float
    processing_notes: List[str]

class LegalQueryProcessor:
    """Advanced legal query preprocessing system."""
    
    def __init__(self):
        """Initialize the legal query processor."""
        self.citation_patterns = self._build_citation_patterns()
        self.legal_abbreviations = self._build_legal_abbreviations()
        self.legal_entities = self._build_legal_entities()
        self.stop_words = self._build_legal_stop_words()
        
    def _build_citation_patterns(self) -> List[Tuple[str, str]]:
        """Build regex patterns for legal citations."""
        return [
            # Federal cases
            (r'\b\d+\s+U\.S\.?\s+\d+', 'us_reports'),
            (r'\b\d+\s+S\.?\s*Ct\.?\s+\d+', 'supreme_court'),
            (r'\b\d+\s+F\.\d*d?\s+\d+', 'federal_reporter'),
            (r'\b\d+\s+F\.?\s*Supp\.?\d*\s+\d+', 'federal_supplement'),
            
            # State cases
            (r'\b\d+\s+[A-Z][a-z]*\.?\d*\s+\d+', 'state_reporter'),
            
            # Statutes
            (r'\b\d+\s+U\.S\.C\.?\s+§?\s*\d+', 'usc'),
            (r'\b\d+\s+C\.F\.R\.?\s+§?\s*\d+', 'cfr'),
            
            # Constitutional
            (r'\bU\.S\.?\s*Const\.?\s+[aA]rt\.?\s*[IVX]+', 'constitution_article'),
            (r'\bU\.S\.?\s*Const\.?\s+[aA]mend\.?\s*[IVX]+', 'constitution_amendment'),
        ]
    
    def _build_legal_abbreviations(self) -> Dict[str, str]:
        """Build legal abbreviation expansions."""
        return {
            # Court abbreviations
            'SCOTUS': 'Supreme Court of the United States',
            'Fed. Cir.': 'Federal Circuit',
            'D.C. Cir.': 'District of Columbia Circuit',
            'S.D.N.Y.': 'Southern District of New York',
            'N.D. Cal.': 'Northern District of California',
            
            # Legal concepts
            'P&A': 'Principal and Agent',
            'K': 'Contract',
            'Ks': 'Contracts',
            'UCC': 'Uniform Commercial Code',
            'FRCP': 'Federal Rules of Civil Procedure',
            'FRE': 'Federal Rules of Evidence',
            
            # Common legal terms
            'w/': 'with',
            'w/o': 'without',
            'b/c': 'because',
            'inter alia': 'among other things',
            'i.e.': 'that is',
            'e.g.': 'for example',
            'cf.': 'compare',
            'see also': 'see also',
            
            # Procedural terms
            'MSJ': 'Motion for Summary Judgment',
            'MTD': 'Motion to Dismiss',
            'TRO': 'Temporary Restraining Order',
            'PI': 'Preliminary Injunction',
        }
    
    def _build_legal_entities(self) -> Dict[str, List[str]]:
        """Build legal entity categories."""
        return {
            'courts': [
                'Supreme Court', 'Circuit Court', 'District Court', 'Appellate Court',
                'Trial Court', 'Federal Court', 'State Court', 'Administrative Court'
            ],
            'legal_concepts': [
                'due process', 'equal protection', 'substantive due process',
                'procedural due process', 'strict scrutiny', 'intermediate scrutiny',
                'rational basis', 'commerce clause', 'dormant commerce clause'
            ],
            'practice_areas': [
                'constitutional law', 'contract law', 'tort law', 'criminal law',
                'civil rights', 'employment law', 'intellectual property',
                'securities law', 'antitrust', 'administrative law'
            ],
            'legal_standards': [
                'preponderance of evidence', 'clear and convincing evidence',
                'beyond reasonable doubt', 'probable cause', 'reasonable suspicion'
            ]
        }
    
    def _build_legal_stop_words(self) -> Set[str]:
        """Build legal-specific stop words."""
        common_stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being'
        }
        
        # Remove some words that are important in legal context
        legal_important = {'case', 'court', 'law', 'rule', 'act', 'section'}
        
        return common_stop_words - legal_important
    
    def process_query(self, query: str) -> ProcessedQuery:
        """
        Process a legal query with comprehensive preprocessing.
        
        Args:
            query: Raw legal query
            
        Returns:
            ProcessedQuery with all extracted information
        """
        logger.info(f"Processing legal query: {query[:50]}...")
        
        processing_notes = []
        
        # 1. Extract citations
        citations = self._extract_citations(query)
        if citations:
            processing_notes.append(f"Extracted {len(citations)} citations")
        
        # 2. Clean and normalize query
        cleaned_query = self._clean_query(query)
        normalized_query = self._normalize_query(cleaned_query)
        
        # 3. Expand abbreviations
        expanded_query = self._expand_abbreviations(normalized_query)
        if expanded_query != normalized_query:
            processing_notes.append("Expanded legal abbreviations")
        
        # 4. Extract legal entities
        legal_entities = self._extract_legal_entities(expanded_query)
        
        # 5. Determine query type
        query_type = self._classify_query_type(expanded_query)
        
        # 6. Extract key terms
        key_terms = self._extract_key_terms(expanded_query)
        
        # 7. Generate expanded terms (will be used by query expansion module)
        expanded_terms = self._generate_expanded_terms(key_terms, query_type)
        
        # 8. Calculate confidence
        confidence = self._calculate_confidence(query, citations, legal_entities, query_type)
        
        return ProcessedQuery(
            original_query=query,
            cleaned_query=cleaned_query,
            normalized_query=normalized_query,
            extracted_citations=citations,
            legal_entities=legal_entities,
            query_type=query_type,
            key_terms=key_terms,
            expanded_terms=expanded_terms,
            confidence=confidence,
            processing_notes=processing_notes
        )
    
    def _extract_citations(self, query: str) -> List[str]:
        """Extract legal citations from query."""
        citations = []
        
        for pattern, citation_type in self.citation_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            for match in matches:
                citations.append({
                    'text': match,
                    'type': citation_type,
                    'normalized': self._normalize_citation(match, citation_type)
                })
        
        return citations
    
    def _normalize_citation(self, citation: str, citation_type: str) -> str:
        """Normalize citation format."""
        # Basic normalization - can be expanded
        citation = re.sub(r'\s+', ' ', citation.strip())
        
        if citation_type == 'us_reports':
            citation = re.sub(r'U\.S\.?', 'U.S.', citation)
        elif citation_type == 'supreme_court':
            citation = re.sub(r'S\.?\s*Ct\.?', 'S. Ct.', citation)
        elif citation_type.startswith('federal'):
            citation = re.sub(r'F\.\d*d?', lambda m: m.group().replace('d', 'd'), citation)
        
        return citation
    
    def _clean_query(self, query: str) -> str:
        """Clean query of unnecessary characters and formatting."""
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query.strip())
        
        # Fix common punctuation issues
        query = re.sub(r'\s+([,.;!?])', r'\1', query)
        query = re.sub(r'([,.;!?])\s*([,.;!?])', r'\1\2', query)
        
        # Remove excessive punctuation
        query = re.sub(r'[!]{2,}', '!', query)
        query = re.sub(r'[?]{2,}', '?', query)
        
        return query
    
    def _normalize_query(self, query: str) -> str:
        """Normalize query for better processing."""
        # Convert to lowercase for processing (preserve original case)
        normalized = query.lower()
        
        # Normalize legal terms
        normalized = re.sub(r'\bdue\s+process\s+clause\b', 'due process', normalized)
        normalized = re.sub(r'\bequal\s+protection\s+clause\b', 'equal protection', normalized)
        normalized = re.sub(r'\bcommerce\s+clause\b', 'commerce clause', normalized)
        
        # Normalize court references
        normalized = re.sub(r'\bsupreme\s+court\s+of\s+the\s+united\s+states\b', 'supreme court', normalized)
        normalized = re.sub(r'\bu\.s\.\s+supreme\s+court\b', 'supreme court', normalized)
        
        return normalized
    
    def _expand_abbreviations(self, query: str) -> str:
        """Expand legal abbreviations in query."""
        expanded = query
        
        for abbrev, expansion in self.legal_abbreviations.items():
            # Case-insensitive replacement with word boundaries
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            expanded = re.sub(pattern, expansion, expanded, flags=re.IGNORECASE)
        
        return expanded
    
    def _extract_legal_entities(self, query: str) -> List[str]:
        """Extract legal entities from query."""
        entities = []
        
        # Extract using predefined entity lists
        for category, entity_list in self.legal_entities.items():
            for entity in entity_list:
                if entity.lower() in query.lower():
                    entities.append({
                        'text': entity,
                        'category': category,
                        'start': query.lower().find(entity.lower()),
                        'end': query.lower().find(entity.lower()) + len(entity)
                    })
        
        # Use spaCy if available for additional entity extraction
        if HAS_SPACY and nlp:
            doc = nlp(query)
            for ent in doc.ents:
                if ent.label_ in ['PERSON', 'ORG', 'LAW', 'EVENT']:
                    entities.append({
                        'text': ent.text,
                        'category': 'spacy_' + ent.label_.lower(),
                        'start': ent.start_char,
                        'end': ent.end_char
                    })
        
        # Remove duplicates and sort by position
        unique_entities = []
        seen = set()
        for entity in sorted(entities, key=lambda x: x['start']):
            if entity['text'].lower() not in seen:
                unique_entities.append(entity)
                seen.add(entity['text'].lower())
        
        return unique_entities
    
    def _classify_query_type(self, query: str) -> QueryType:
        """Classify the type of legal query."""
        query_lower = query.lower()
        
        # Constitutional law indicators
        constitutional_terms = [
            'constitution', 'constitutional', 'amendment', 'due process',
            'equal protection', 'first amendment', 'fourth amendment',
            'commerce clause', 'supremacy clause'
        ]
        
        # Contract law indicators
        contract_terms = [
            'contract', 'agreement', 'breach', 'consideration', 'offer',
            'acceptance', 'damages', 'specific performance'
        ]
        
        # Criminal law indicators
        criminal_terms = [
            'criminal', 'crime', 'prosecution', 'defendant', 'guilty',
            'sentence', 'conviction', 'bail', 'warrant'
        ]
        
        # Civil procedure indicators
        procedural_terms = [
            'motion', 'procedure', 'jurisdiction', 'venue', 'discovery',
            'trial', 'appeal', 'summary judgment'
        ]
        
        # Score each category
        scores = {
            QueryType.CONSTITUTIONAL: sum(1 for term in constitutional_terms if term in query_lower),
            QueryType.CONTRACTUAL: sum(1 for term in contract_terms if term in query_lower),
            QueryType.CRIMINAL: sum(1 for term in criminal_terms if term in query_lower),
            QueryType.PROCEDURAL: sum(1 for term in procedural_terms if term in query_lower),
        }
        
        # Check for case law indicators
        if re.search(r'\bv\.\s+\w+|\bversus\b|\bcase\s+law\b', query_lower):
            scores[QueryType.CASE_LAW] = scores.get(QueryType.CASE_LAW, 0) + 2
        
        # Check for statutory indicators
        if re.search(r'\bstatute\b|\bcode\b|\bu\.s\.c\.\b|\bc\.f\.r\.\b', query_lower):
            scores[QueryType.STATUTORY] = scores.get(QueryType.STATUTORY, 0) + 2
        
        # Return type with highest score, default to GENERAL
        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        
        return QueryType.GENERAL
    
    def _extract_key_terms(self, query: str) -> List[str]:
        """Extract key legal terms from query."""
        # Remove stop words and extract meaningful terms
        words = re.findall(r'\b\w+\b', query.lower())
        key_terms = [word for word in words if word not in self.stop_words and len(word) > 2]
        
        # Add multi-word legal phrases
        legal_phrases = [
            'due process', 'equal protection', 'strict scrutiny',
            'rational basis', 'commerce clause', 'summary judgment',
            'preliminary injunction', 'class action'
        ]
        
        for phrase in legal_phrases:
            if phrase in query.lower():
                key_terms.append(phrase.replace(' ', '_'))
        
        return list(set(key_terms))
    
    def _generate_expanded_terms(self, key_terms: List[str], query_type: QueryType) -> List[str]:
        """Generate expanded terms for query enhancement."""
        expanded = set(key_terms)
        
        # Add synonyms and related terms based on query type
        expansions = {
            QueryType.CONSTITUTIONAL: {
                'rights': ['liberties', 'freedoms', 'protections'],
                'amendment': ['constitutional_amendment', 'bill_of_rights'],
                'due_process': ['procedural_due_process', 'substantive_due_process']
            },
            QueryType.CONTRACTUAL: {
                'contract': ['agreement', 'covenant', 'promise'],
                'breach': ['violation', 'default', 'non_performance'],
                'damages': ['compensation', 'remedy', 'relief']
            },
            QueryType.CRIMINAL: {
                'criminal': ['penal', 'offense', 'crime'],
                'defendant': ['accused', 'perpetrator'],
                'sentence': ['punishment', 'penalty']
            }
        }
        
        if query_type in expansions:
            for term in key_terms:
                if term in expansions[query_type]:
                    expanded.update(expansions[query_type][term])
        
        return list(expanded)
    
    def _calculate_confidence(
        self, 
        query: str, 
        citations: List[str], 
        entities: List[str], 
        query_type: QueryType
    ) -> float:
        """Calculate confidence score for query processing."""
        confidence = 0.5  # Base confidence
        
        # Boost for citations
        if citations:
            confidence += min(len(citations) * 0.1, 0.2)
        
        # Boost for legal entities
        if entities:
            confidence += min(len(entities) * 0.05, 0.15)
        
        # Boost for specific query types
        if query_type != QueryType.GENERAL:
            confidence += 0.1
        
        # Penalty for very short queries
        if len(query.split()) < 3:
            confidence -= 0.1
        
        # Boost for longer, more detailed queries
        if len(query.split()) > 10:
            confidence += 0.1
        
        return min(confidence, 1.0)

def test_legal_query_processor():
    """Test the legal query processor."""
    processor = LegalQueryProcessor()
    
    test_queries = [
        "What is the constitutional standard for due process violations?",
        "Brown v. Board 347 U.S. 483 equal protection analysis",
        "FRCP 12(b)(6) MTD standard of review",
        "Contract formation under UCC section 2-207",
        "First Amendment free speech strict scrutiny test"
    ]
    
    print("🧪 Testing Legal Query Processor...")
    print("=" * 50)
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        processed = processor.process_query(query)
        
        print(f"  Type: {processed.query_type.value}")
        print(f"  Citations: {len(processed.extracted_citations)}")
        print(f"  Entities: {len(processed.legal_entities)}")
        print(f"  Key Terms: {processed.key_terms[:5]}")
        print(f"  Confidence: {processed.confidence:.2f}")
        print(f"  Notes: {', '.join(processed.processing_notes)}")
    
    print("\n✅ Legal Query Processor test completed!")

if __name__ == "__main__":
    test_legal_query_processor()
