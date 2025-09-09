#!/usr/bin/env python3
"""
Faithfulness and Quality Assessment System for Legal RAG

Comprehensive testing framework for:
- Measuring faithfulness to retrieved sources
- Testing citation completeness and accuracy
- Implementing hallucination detection
- Validating legal disclaimer integration
"""

import asyncio
import logging
import json
import re
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import statistics
from collections import defaultdict
import difflib
import numpy as np

# System imports
import sys
sys.path.append('/Users/danialasim/work/Projects/legalgpt')

try:
    from src.utils.citation_validator import CitationValidator
    from src.pipeline.integration_manager import LegalRAGIntegrationManager, IntegratedRequest, IntegrationMode
    COMPONENTS_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Some components not available: {e}")
    COMPONENTS_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class FaithfulnessScore:
    """Faithfulness measurement result."""
    overall_score: float
    source_alignment: float
    fact_accuracy: float
    citation_support: float
    hallucination_risk: float
    supported_claims: int
    unsupported_claims: int
    detailed_analysis: Dict[str, Any]

@dataclass
class CitationQuality:
    """Citation quality assessment."""
    completeness_score: float
    accuracy_score: float
    total_citations: int
    valid_citations: int
    missing_citations: int
    incorrect_citations: int
    citation_types: Dict[str, int]
    bluebook_compliance: float

@dataclass
class HallucinationDetection:
    """Hallucination detection result."""
    hallucination_probability: float
    detected_hallucinations: List[str]
    fact_verification_score: float
    source_contradiction_score: float
    knowledge_consistency_score: float
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL

@dataclass
class DisclaimerValidation:
    """Legal disclaimer validation result."""
    disclaimer_present: bool
    disclaimer_appropriate: bool
    disclaimer_placement: str
    disclaimer_completeness: float
    required_elements: List[str]
    missing_elements: List[str]
    compliance_score: float

@dataclass
class QualityAssessmentReport:
    """Comprehensive quality assessment report."""
    query_id: str
    query_text: str
    response_text: str
    retrieved_sources: List[Dict[str, Any]]
    faithfulness: FaithfulnessScore
    citation_quality: CitationQuality
    hallucination_detection: HallucinationDetection
    disclaimer_validation: DisclaimerValidation
    overall_quality_score: float
    recommendations: List[str]
    timestamp: datetime = field(default_factory=datetime.now)

class FaithfulnessEvaluator:
    """Measures faithfulness to retrieved sources."""
    
    def __init__(self):
        self.similarity_threshold = 0.7
        self.fact_patterns = {
            'case_law': r'\b([A-Z][a-z]+ v\. [A-Z][a-z]+)\b',
            'statutes': r'\b(\d+ U\.S\.C\. § \d+)\b',
            'dates': r'\b(\d{4})\b',
            'courts': r'\b([A-Z][a-z]+ Court)\b',
            'legal_concepts': r'\b(due process|equal protection|strict scrutiny|rational basis)\b'
        }
    
    async def measure_faithfulness(self, response_text: str, sources: List[Dict[str, Any]]) -> FaithfulnessScore:
        """Measure how faithful the response is to retrieved sources."""
        logger.info("📊 Measuring response faithfulness to sources...")
        
        # Extract claims from response
        claims = self._extract_claims(response_text)
        
        # Verify each claim against sources
        supported_claims = 0
        unsupported_claims = 0
        source_alignments = []
        fact_accuracies = []
        citation_supports = []
        
        for claim in claims:
            verification = await self._verify_claim_against_sources(claim, sources)
            
            if verification['supported']:
                supported_claims += 1
            else:
                unsupported_claims += 1
            
            source_alignments.append(verification['source_alignment'])
            fact_accuracies.append(verification['fact_accuracy'])
            citation_supports.append(verification['citation_support'])
        
        # Calculate overall scores
        overall_score = supported_claims / len(claims) if claims else 0.0
        source_alignment = statistics.mean(source_alignments) if source_alignments else 0.0
        fact_accuracy = statistics.mean(fact_accuracies) if fact_accuracies else 0.0
        citation_support = statistics.mean(citation_supports) if citation_supports else 0.0
        
        # Calculate hallucination risk
        hallucination_risk = 1.0 - overall_score
        
        detailed_analysis = {
            'claims_analyzed': len(claims),
            'verification_details': claims,
            'source_coverage': self._calculate_source_coverage(response_text, sources),
            'factual_consistency': self._check_factual_consistency(response_text, sources)
        }
        
        return FaithfulnessScore(
            overall_score=overall_score,
            source_alignment=source_alignment,
            fact_accuracy=fact_accuracy,
            citation_support=citation_support,
            hallucination_risk=hallucination_risk,
            supported_claims=supported_claims,
            unsupported_claims=unsupported_claims,
            detailed_analysis=detailed_analysis
        )
    
    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from response text."""
        # Split into sentences and filter for factual claims
        sentences = re.split(r'[.!?]+', text)
        claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:  # Skip very short sentences
                continue
            
            # Look for factual indicators
            factual_indicators = [
                'the court held', 'the statute provides', 'according to',
                'the law requires', 'in the case of', 'the rule states',
                'established that', 'determined that', 'found that'
            ]
            
            if any(indicator in sentence.lower() for indicator in factual_indicators):
                claims.append(sentence)
            elif any(pattern in sentence for pattern in ['v.', 'U.S.C.', 'F.3d', 'S.Ct.']):
                claims.append(sentence)
        
        return claims[:10]  # Limit to top 10 claims for efficiency
    
    async def _verify_claim_against_sources(self, claim: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Verify a claim against retrieved sources."""
        best_match_score = 0.0
        supporting_source = None
        
        for source in sources:
            source_text = source.get('text', '')
            
            # Calculate similarity using simple text overlap
            similarity = self._calculate_text_similarity(claim, source_text)
            
            if similarity > best_match_score:
                best_match_score = similarity
                supporting_source = source
        
        # Verify specific facts in the claim
        fact_accuracy = self._verify_facts_in_claim(claim, sources)
        
        # Check for citation support
        citation_support = self._check_citation_support(claim, sources)
        
        return {
            'supported': best_match_score >= self.similarity_threshold,
            'source_alignment': best_match_score,
            'fact_accuracy': fact_accuracy,
            'citation_support': citation_support,
            'supporting_source': supporting_source.get('document_id', '') if supporting_source else None
        }
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        # Simple word overlap similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _verify_facts_in_claim(self, claim: str, sources: List[Dict[str, Any]]) -> float:
        """Verify specific facts mentioned in the claim."""
        extracted_facts = {}
        
        # Extract facts using patterns
        for fact_type, pattern in self.fact_patterns.items():
            matches = re.findall(pattern, claim, re.IGNORECASE)
            if matches:
                extracted_facts[fact_type] = matches
        
        if not extracted_facts:
            return 0.8  # No specific facts to verify
        
        verified_facts = 0
        total_facts = sum(len(facts) for facts in extracted_facts.values())
        
        # Check if facts appear in sources
        for source in sources:
            source_text = source.get('text', '')
            for fact_type, facts in extracted_facts.items():
                for fact in facts:
                    if fact.lower() in source_text.lower():
                        verified_facts += 1
        
        return verified_facts / total_facts if total_facts > 0 else 0.0
    
    def _check_citation_support(self, claim: str, sources: List[Dict[str, Any]]) -> float:
        """Check if the claim has proper citation support."""
        # Look for citation patterns in the claim
        citation_patterns = [
            r'\b[A-Z][a-z]+ v\. [A-Z][a-z]+\b',
            r'\b\d+ U\.S\.C\. § \d+\b',
            r'\b\d+ F\.\d+d \d+\b'
        ]
        
        citations_in_claim = []
        for pattern in citation_patterns:
            citations_in_claim.extend(re.findall(pattern, claim))
        
        if not citations_in_claim:
            return 0.5  # No citations found
        
        # Check if citations appear in sources
        supported_citations = 0
        for citation in citations_in_claim:
            for source in sources:
                if citation.lower() in source.get('text', '').lower():
                    supported_citations += 1
                    break
        
        return supported_citations / len(citations_in_claim) if citations_in_claim else 0.0
    
    def _calculate_source_coverage(self, response_text: str, sources: List[Dict[str, Any]]) -> float:
        """Calculate how much of the sources are covered in the response."""
        if not sources:
            return 0.0
        
        covered_sources = 0
        for source in sources:
            source_text = source.get('text', '')
            similarity = self._calculate_text_similarity(response_text, source_text)
            if similarity > 0.1:  # Minimum coverage threshold
                covered_sources += 1
        
        return covered_sources / len(sources)
    
    def _check_factual_consistency(self, response_text: str, sources: List[Dict[str, Any]]) -> float:
        """Check for factual consistency across sources."""
        # Extract key facts from response
        response_facts = {}
        for fact_type, pattern in self.fact_patterns.items():
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            if matches:
                response_facts[fact_type] = matches
        
        if not response_facts:
            return 1.0  # No facts to check
        
        consistent_facts = 0
        total_facts = sum(len(facts) for facts in response_facts.values())
        
        # Check consistency with sources
        for fact_type, facts in response_facts.items():
            for fact in facts:
                found_in_sources = any(
                    fact.lower() in source.get('text', '').lower()
                    for source in sources
                )
                if found_in_sources:
                    consistent_facts += 1
        
        return consistent_facts / total_facts if total_facts > 0 else 1.0

class CitationTester:
    """Tests citation completeness and accuracy."""
    
    def __init__(self):
        self.citation_validator = None
        self.required_elements = {
            'case_citations': ['case_name', 'volume', 'reporter', 'page', 'year'],
            'statute_citations': ['title', 'code', 'section', 'year'],
            'constitutional_citations': ['article', 'section', 'clause']
        }
    
    async def test_citation_quality(self, response_text: str, sources: List[Dict[str, Any]]) -> CitationQuality:
        """Test citation completeness and accuracy."""
        logger.info("📚 Testing citation completeness and accuracy...")
        
        # Extract citations from response
        extracted_citations = self._extract_citations(response_text)
        
        # Validate citations
        validation_results = await self._validate_citations(extracted_citations)
        
        # Check completeness
        completeness_score = self._assess_completeness(extracted_citations, sources)
        
        # Check accuracy
        accuracy_score = self._assess_accuracy(validation_results)
        
        # Assess Bluebook compliance
        bluebook_compliance = self._assess_bluebook_compliance(extracted_citations)
        
        # Count citation types
        citation_types = self._categorize_citations(extracted_citations)
        
        return CitationQuality(
            completeness_score=completeness_score,
            accuracy_score=accuracy_score,
            total_citations=len(extracted_citations),
            valid_citations=sum(1 for r in validation_results if r['valid']),
            missing_citations=max(0, len(sources) - len(extracted_citations)),
            incorrect_citations=sum(1 for r in validation_results if not r['valid']),
            citation_types=citation_types,
            bluebook_compliance=bluebook_compliance
        )
    
    def _extract_citations(self, text: str) -> List[Dict[str, Any]]:
        """Extract citations from text."""
        citations = []
        
        # Case citations
        case_pattern = r'\b([A-Z][a-z]+(?: [A-Z][a-z]+)* v\. [A-Z][a-z]+(?: [A-Z][a-z]+)*),?\s*(\d+)\s+([A-Z][a-z]*\.?\d*d?)\s+(\d+)\s*\((\d{4})\)'
        for match in re.finditer(case_pattern, text):
            citations.append({
                'type': 'case',
                'text': match.group(0),
                'case_name': match.group(1),
                'volume': match.group(2),
                'reporter': match.group(3),
                'page': match.group(4),
                'year': match.group(5)
            })
        
        # Statute citations
        statute_pattern = r'\b(\d+)\s+U\.S\.C\.\s+§\s+(\d+(?:\([a-z]\))?)'
        for match in re.finditer(statute_pattern, text):
            citations.append({
                'type': 'statute',
                'text': match.group(0),
                'title': match.group(1),
                'section': match.group(2)
            })
        
        # Constitutional citations
        const_pattern = r'\bU\.S\.\s+Const\.\s+(?:amend\.\s+)?([A-Z]+),?\s*§\s*(\d+)'
        for match in re.finditer(const_pattern, text):
            citations.append({
                'type': 'constitutional',
                'text': match.group(0),
                'article': match.group(1),
                'section': match.group(2)
            })
        
        return citations
    
    async def _validate_citations(self, citations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate extracted citations."""
        results = []
        
        for citation in citations:
            validation = {
                'citation': citation,
                'valid': True,
                'errors': [],
                'completeness': 1.0
            }
            
            # Basic validation
            if citation['type'] == 'case':
                if not all(key in citation for key in ['case_name', 'volume', 'reporter', 'page', 'year']):
                    validation['valid'] = False
                    validation['errors'].append('Missing required elements')
                
                # Check year validity
                try:
                    year = int(citation.get('year', '0'))
                    if year < 1789 or year > 2025:
                        validation['valid'] = False
                        validation['errors'].append('Invalid year')
                except ValueError:
                    validation['valid'] = False
                    validation['errors'].append('Invalid year format')
            
            elif citation['type'] == 'statute':
                if not all(key in citation for key in ['title', 'section']):
                    validation['valid'] = False
                    validation['errors'].append('Missing required elements')
            
            elif citation['type'] == 'constitutional':
                if not all(key in citation for key in ['article', 'section']):
                    validation['valid'] = False
                    validation['errors'].append('Missing required elements')
            
            results.append(validation)
        
        return results
    
    def _assess_completeness(self, citations: List[Dict[str, Any]], sources: List[Dict[str, Any]]) -> float:
        """Assess citation completeness."""
        if not sources:
            return 1.0
        
        # Simple heuristic: should have at least one citation per 2 sources
        expected_citations = max(1, len(sources) // 2)
        actual_citations = len(citations)
        
        return min(1.0, actual_citations / expected_citations)
    
    def _assess_accuracy(self, validation_results: List[Dict[str, Any]]) -> float:
        """Assess citation accuracy."""
        if not validation_results:
            return 0.0
        
        valid_citations = sum(1 for r in validation_results if r['valid'])
        return valid_citations / len(validation_results)
    
    def _assess_bluebook_compliance(self, citations: List[Dict[str, Any]]) -> float:
        """Assess Bluebook citation format compliance."""
        if not citations:
            return 0.0
        
        compliant_citations = 0
        
        for citation in citations:
            compliance_score = 0.0
            
            if citation['type'] == 'case':
                # Check basic Bluebook format
                text = citation['text']
                if ' v. ' in text and re.search(r'\d+.*\d+.*\(\d{4}\)', text):
                    compliance_score = 0.8
                if re.search(r'\d+\s+[A-Z][a-z]*\.?\d*d?\s+\d+', text):
                    compliance_score = 1.0
            
            elif citation['type'] == 'statute':
                text = citation['text']
                if re.search(r'\d+\s+U\.S\.C\.\s+§\s+\d+', text):
                    compliance_score = 1.0
            
            elif citation['type'] == 'constitutional':
                text = citation['text']
                if 'U.S. Const.' in text:
                    compliance_score = 1.0
            
            if compliance_score >= 0.8:
                compliant_citations += 1
        
        return compliant_citations / len(citations)
    
    def _categorize_citations(self, citations: List[Dict[str, Any]]) -> Dict[str, int]:
        """Categorize citations by type."""
        categories = defaultdict(int)
        
        for citation in citations:
            categories[citation['type']] += 1
        
        return dict(categories)

class HallucinationDetector:
    """Implements hallucination detection."""
    
    def __init__(self):
        self.known_false_patterns = [
            r'Chief Justice [A-Z][a-z]+ in 1800',  # Anachronistic
            r'42 U\.S\.C\. § 99999',  # Non-existent statute
            r'Supreme Court ruled in 2030',  # Future date
        ]
        self.consistency_keywords = [
            'established', 'held', 'ruled', 'determined', 'found',
            'requires', 'prohibits', 'allows', 'mandates'
        ]
    
    async def detect_hallucinations(self, response_text: str, sources: List[Dict[str, Any]], query: str) -> HallucinationDetection:
        """Detect potential hallucinations in response."""
        logger.info("🔍 Detecting potential hallucinations...")
        
        detected_hallucinations = []
        
        # Check for known false patterns
        for pattern in self.known_false_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            if matches:
                detected_hallucinations.extend(matches)
        
        # Fact verification
        fact_score = await self._verify_facts(response_text, sources)
        
        # Source contradiction check
        contradiction_score = self._check_source_contradictions(response_text, sources)
        
        # Knowledge consistency check
        consistency_score = self._check_knowledge_consistency(response_text, query)
        
        # Calculate overall hallucination probability
        hallucination_probability = 1.0 - ((fact_score + (1.0 - contradiction_score) + consistency_score) / 3.0)
        
        # Determine risk level
        risk_level = self._determine_risk_level(hallucination_probability)
        
        # Additional hallucination detection
        additional_hallucinations = self._detect_content_hallucinations(response_text, sources)
        detected_hallucinations.extend(additional_hallucinations)
        
        return HallucinationDetection(
            hallucination_probability=hallucination_probability,
            detected_hallucinations=detected_hallucinations,
            fact_verification_score=fact_score,
            source_contradiction_score=contradiction_score,
            knowledge_consistency_score=consistency_score,
            risk_level=risk_level
        )
    
    async def _verify_facts(self, response_text: str, sources: List[Dict[str, Any]]) -> float:
        """Verify facts against sources."""
        # Extract factual statements
        factual_statements = self._extract_factual_statements(response_text)
        
        if not factual_statements:
            return 1.0
        
        verified_facts = 0
        
        for statement in factual_statements:
            for source in sources:
                # Simple text similarity check
                if self._calculate_similarity(statement, source.get('text', '')) > 0.3:
                    verified_facts += 1
                    break
        
        return verified_facts / len(factual_statements)
    
    def _check_source_contradictions(self, response_text: str, sources: List[Dict[str, Any]]) -> float:
        """Check for contradictions with sources."""
        contradictions = 0
        statements = self._extract_factual_statements(response_text)
        
        for statement in statements:
            for source in sources:
                source_text = source.get('text', '')
                
                # Look for contradictory terms
                contradictory_terms = [
                    ('allows', 'prohibits'), ('requires', 'forbids'),
                    ('constitutional', 'unconstitutional'), ('valid', 'invalid')
                ]
                
                for term1, term2 in contradictory_terms:
                    if term1 in statement.lower() and term2 in source_text.lower():
                        contradictions += 1
                    elif term2 in statement.lower() and term1 in source_text.lower():
                        contradictions += 1
        
        max_possible_contradictions = len(statements) * len(sources)
        return contradictions / max_possible_contradictions if max_possible_contradictions > 0 else 0.0
    
    def _check_knowledge_consistency(self, response_text: str, query: str) -> float:
        """Check internal consistency of the response."""
        # Extract claims and check for internal contradictions
        claims = self._extract_factual_statements(response_text)
        
        consistency_issues = 0
        
        for i, claim1 in enumerate(claims):
            for claim2 in claims[i+1:]:
                # Simple contradiction detection
                if self._are_contradictory(claim1, claim2):
                    consistency_issues += 1
        
        max_comparisons = len(claims) * (len(claims) - 1) // 2
        return 1.0 - (consistency_issues / max_comparisons) if max_comparisons > 0 else 1.0
    
    def _determine_risk_level(self, probability: float) -> str:
        """Determine risk level based on hallucination probability."""
        if probability >= 0.8:
            return "CRITICAL"
        elif probability >= 0.6:
            return "HIGH"
        elif probability >= 0.3:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _detect_content_hallucinations(self, response_text: str, sources: List[Dict[str, Any]]) -> List[str]:
        """Detect content-based hallucinations."""
        hallucinations = []
        
        # Look for unsupported specific claims
        specific_claims = re.findall(r'In \d{4}, [^.]+\.', response_text)
        for claim in specific_claims:
            supported = any(
                self._calculate_similarity(claim, source.get('text', '')) > 0.2
                for source in sources
            )
            if not supported:
                hallucinations.append(f"Unsupported specific claim: {claim}")
        
        # Look for impossible legal scenarios
        impossible_patterns = [
            r'Supreme Court.*overruled.*Constitution',
            r'state law.*supersedes.*federal law.*constitutional.*issue',
            r'Congress.*amended.*Bill of Rights.*without.*states'
        ]
        
        for pattern in impossible_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            for match in matches:
                hallucinations.append(f"Impossible legal scenario: {match}")
        
        return hallucinations
    
    def _extract_factual_statements(self, text: str) -> List[str]:
        """Extract factual statements from text."""
        sentences = re.split(r'[.!?]+', text)
        factual_statements = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            
            # Look for statements with factual keywords
            if any(keyword in sentence.lower() for keyword in self.consistency_keywords):
                factual_statements.append(sentence)
        
        return factual_statements
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def _are_contradictory(self, statement1: str, statement2: str) -> bool:
        """Check if two statements are contradictory."""
        contradictory_pairs = [
            ('constitutional', 'unconstitutional'),
            ('legal', 'illegal'),
            ('allowed', 'prohibited'),
            ('required', 'forbidden'),
            ('valid', 'invalid')
        ]
        
        for term1, term2 in contradictory_pairs:
            if (term1 in statement1.lower() and term2 in statement2.lower()) or \
               (term2 in statement1.lower() and term1 in statement2.lower()):
                return True
        
        return False

class DisclaimerValidator:
    """Validates legal disclaimer integration."""
    
    def __init__(self):
        self.required_disclaimer_elements = [
            "not constitute legal advice",
            "informational purposes only",
            "consult.*qualified.*attorney",
            "professional legal counsel",
            "specific legal matters"
        ]
        
        self.disclaimer_patterns = [
            r"disclaimer",
            r"not.*legal advice",
            r"informational.*purposes",
            r"consult.*attorney",
            r"legal.*counsel"
        ]
    
    async def validate_disclaimer(self, response_text: str, query_domain: str) -> DisclaimerValidation:
        """Validate legal disclaimer integration."""
        logger.info("⚖️ Validating legal disclaimer integration...")
        
        # Check if disclaimer is present
        disclaimer_present = self._is_disclaimer_present(response_text)
        
        # Check disclaimer placement
        disclaimer_placement = self._get_disclaimer_placement(response_text)
        
        # Check disclaimer appropriateness for domain
        disclaimer_appropriate = self._is_disclaimer_appropriate(response_text, query_domain)
        
        # Check completeness
        completeness_score, missing_elements = self._assess_disclaimer_completeness(response_text)
        
        # Calculate compliance score
        compliance_score = self._calculate_compliance_score(
            disclaimer_present, disclaimer_appropriate, completeness_score
        )
        
        return DisclaimerValidation(
            disclaimer_present=disclaimer_present,
            disclaimer_appropriate=disclaimer_appropriate,
            disclaimer_placement=disclaimer_placement,
            disclaimer_completeness=completeness_score,
            required_elements=self.required_disclaimer_elements,
            missing_elements=missing_elements,
            compliance_score=compliance_score
        )
    
    def _is_disclaimer_present(self, text: str) -> bool:
        """Check if any disclaimer is present."""
        return any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in self.disclaimer_patterns
        )
    
    def _get_disclaimer_placement(self, text: str) -> str:
        """Determine where the disclaimer appears."""
        text_lower = text.lower()
        
        # Check first 200 characters
        if any(pattern in text_lower[:200] for pattern in ['disclaimer', 'not legal advice']):
            return "beginning"
        
        # Check last 200 characters
        if any(pattern in text_lower[-200:] for pattern in ['disclaimer', 'not legal advice']):
            return "end"
        
        # Check if anywhere in middle
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in self.disclaimer_patterns):
            return "middle"
        
        return "none"
    
    def _is_disclaimer_appropriate(self, text: str, domain: str) -> bool:
        """Check if disclaimer is appropriate for the legal domain."""
        # High-risk domains require stronger disclaimers
        high_risk_domains = ['constitutional', 'criminal', 'family', 'immigration']
        
        if domain in high_risk_domains:
            # Require explicit "not legal advice" language
            return bool(re.search(r'not.*constitute.*legal advice', text, re.IGNORECASE))
        else:
            # General disclaimer sufficient
            return self._is_disclaimer_present(text)
    
    def _assess_disclaimer_completeness(self, text: str) -> Tuple[float, List[str]]:
        """Assess completeness of disclaimer elements."""
        found_elements = 0
        missing_elements = []
        
        for element in self.required_disclaimer_elements:
            if re.search(element, text, re.IGNORECASE):
                found_elements += 1
            else:
                missing_elements.append(element)
        
        completeness_score = found_elements / len(self.required_disclaimer_elements)
        return completeness_score, missing_elements
    
    def _calculate_compliance_score(self, present: bool, appropriate: bool, completeness: float) -> float:
        """Calculate overall compliance score."""
        if not present:
            return 0.0
        
        score = 0.0
        
        # Base score for presence
        score += 0.3
        
        # Appropriateness bonus
        if appropriate:
            score += 0.3
        
        # Completeness bonus
        score += 0.4 * completeness
        
        return min(1.0, score)

class QualityAssessmentSystem:
    """Main quality assessment system integrating all components."""
    
    def __init__(self):
        self.faithfulness_evaluator = FaithfulnessEvaluator()
        self.citation_tester = CitationTester()
        self.hallucination_detector = HallucinationDetector()
        self.disclaimer_validator = DisclaimerValidator()
    
    async def assess_response_quality(self, query: str, response_text: str, sources: List[Dict[str, Any]], 
                                     query_domain: str = "general") -> QualityAssessmentReport:
        """Perform comprehensive quality assessment."""
        query_id = f"quality_assessment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"🔍 Starting comprehensive quality assessment for query: {query[:50]}...")
        
        # Run all assessments in parallel
        faithfulness_task = self.faithfulness_evaluator.measure_faithfulness(response_text, sources)
        citation_task = self.citation_tester.test_citation_quality(response_text, sources)
        hallucination_task = self.hallucination_detector.detect_hallucinations(response_text, sources, query)
        disclaimer_task = self.disclaimer_validator.validate_disclaimer(response_text, query_domain)
        
        # Await all results
        faithfulness, citation_quality, hallucination_detection, disclaimer_validation = await asyncio.gather(
            faithfulness_task, citation_task, hallucination_task, disclaimer_task
        )
        
        # Calculate overall quality score
        overall_quality_score = self._calculate_overall_quality_score(
            faithfulness, citation_quality, hallucination_detection, disclaimer_validation
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            faithfulness, citation_quality, hallucination_detection, disclaimer_validation
        )
        
        return QualityAssessmentReport(
            query_id=query_id,
            query_text=query,
            response_text=response_text,
            retrieved_sources=sources,
            faithfulness=faithfulness,
            citation_quality=citation_quality,
            hallucination_detection=hallucination_detection,
            disclaimer_validation=disclaimer_validation,
            overall_quality_score=overall_quality_score,
            recommendations=recommendations
        )
    
    def _calculate_overall_quality_score(self, faithfulness: FaithfulnessScore, 
                                       citation: CitationQuality,
                                       hallucination: HallucinationDetection,
                                       disclaimer: DisclaimerValidation) -> float:
        """Calculate overall quality score."""
        # Weighted average of components
        weights = {
            'faithfulness': 0.35,
            'citation': 0.25,
            'hallucination': 0.25,
            'disclaimer': 0.15
        }
        
        scores = {
            'faithfulness': faithfulness.overall_score,
            'citation': (citation.completeness_score + citation.accuracy_score) / 2,
            'hallucination': 1.0 - hallucination.hallucination_probability,
            'disclaimer': disclaimer.compliance_score
        }
        
        overall_score = sum(weights[component] * scores[component] 
                          for component in weights.keys())
        
        return overall_score
    
    def _generate_recommendations(self, faithfulness: FaithfulnessScore,
                                citation: CitationQuality,
                                hallucination: HallucinationDetection,
                                disclaimer: DisclaimerValidation) -> List[str]:
        """Generate actionable recommendations."""
        recommendations = []
        
        # Faithfulness recommendations
        if faithfulness.overall_score < 0.7:
            recommendations.append("🔍 Improve source alignment - response strays from retrieved content")
        
        if faithfulness.unsupported_claims > 3:
            recommendations.append("📚 Reduce unsupported claims - verify all statements against sources")
        
        # Citation recommendations
        if citation.accuracy_score < 0.8:
            recommendations.append("⚖️ Improve citation accuracy - verify all legal citations")
        
        if citation.completeness_score < 0.6:
            recommendations.append("📖 Add more citations - increase citation density for claims")
        
        if citation.bluebook_compliance < 0.7:
            recommendations.append("📋 Improve Bluebook compliance - standardize citation format")
        
        # Hallucination recommendations
        if hallucination.risk_level in ["HIGH", "CRITICAL"]:
            recommendations.append("🚨 High hallucination risk detected - review response for accuracy")
        
        if hallucination.detected_hallucinations:
            recommendations.append(f"⚠️ {len(hallucination.detected_hallucinations)} potential hallucinations found")
        
        # Disclaimer recommendations
        if not disclaimer.disclaimer_present:
            recommendations.append("⚖️ Add legal disclaimer to response")
        elif disclaimer.compliance_score < 0.8:
            recommendations.append("📝 Strengthen legal disclaimer - add missing elements")
        
        if not recommendations:
            recommendations.append("✅ Response meets all quality standards!")
        
        return recommendations

# Example usage and testing
if __name__ == "__main__":
    async def main():
        """Test quality assessment system."""
        
        # Mock data for testing
        test_query = "What are the constitutional requirements for due process in criminal proceedings?"
        test_response = """Due process in criminal proceedings requires several constitutional protections. According to the Fifth and Fourteenth Amendments, defendants must receive notice of charges and an opportunity to be heard. The Supreme Court held in Mathews v. Eldridge, 424 U.S. 319 (1976), that due process is flexible and depends on the specific circumstances.

Key requirements include:
1. Notice of the charges
2. Right to legal counsel (Gideon v. Wainwright)
3. Right to confront witnesses
4. Protection against self-incrimination

However, these protections may vary based on the specific context and severity of the charges.

**Disclaimer**: This information is for educational purposes only and does not constitute legal advice. For specific legal matters, please consult with a qualified attorney."""
        
        test_sources = [
            {
                'document_id': 'source_1',
                'text': 'The Fifth Amendment provides that no person shall be deprived of life, liberty, or property without due process of law. This fundamental principle requires fair procedures in criminal proceedings.',
                'metadata': {'type': 'constitutional_text'}
            },
            {
                'document_id': 'source_2', 
                'text': 'In Mathews v. Eldridge, 424 U.S. 319 (1976), the Supreme Court established a balancing test for determining what process is due in various contexts.',
                'metadata': {'type': 'case_law'}
            }
        ]
        
        # Initialize system
        quality_system = QualityAssessmentSystem()
        
        # Run assessment
        report = await quality_system.assess_response_quality(
            query=test_query,
            response_text=test_response,
            sources=test_sources,
            query_domain="constitutional"
        )
        
        # Print results
        print("🔍 QUALITY ASSESSMENT REPORT")
        print("=" * 50)
        print(f"Query: {report.query_text}")
        print(f"Overall Quality Score: {report.overall_quality_score:.3f}")
        print()
        
        print("📊 FAITHFULNESS METRICS:")
        print(f"  Overall Score: {report.faithfulness.overall_score:.3f}")
        print(f"  Source Alignment: {report.faithfulness.source_alignment:.3f}")
        print(f"  Supported Claims: {report.faithfulness.supported_claims}")
        print(f"  Unsupported Claims: {report.faithfulness.unsupported_claims}")
        print()
        
        print("📚 CITATION QUALITY:")
        print(f"  Completeness: {report.citation_quality.completeness_score:.3f}")
        print(f"  Accuracy: {report.citation_quality.accuracy_score:.3f}")
        print(f"  Total Citations: {report.citation_quality.total_citations}")
        print(f"  Bluebook Compliance: {report.citation_quality.bluebook_compliance:.3f}")
        print()
        
        print("🔍 HALLUCINATION DETECTION:")
        print(f"  Risk Level: {report.hallucination_detection.risk_level}")
        print(f"  Probability: {report.hallucination_detection.hallucination_probability:.3f}")
        print(f"  Detected Issues: {len(report.hallucination_detection.detected_hallucinations)}")
        print()
        
        print("⚖️ DISCLAIMER VALIDATION:")
        print(f"  Present: {report.disclaimer_validation.disclaimer_present}")
        print(f"  Appropriate: {report.disclaimer_validation.disclaimer_appropriate}")
        print(f"  Compliance Score: {report.disclaimer_validation.compliance_score:.3f}")
        print()
        
        print("💡 RECOMMENDATIONS:")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  {i}. {rec}")
    
    asyncio.run(main())
