#!/usr/bin/env python3
"""
Confidence Scoring System for Legal AI Responses

Advanced confidence scoring system that evaluates the reliability,
accuracy, and trustworthiness of AI-generated legal responses using
multiple scoring dimensions and validation methods.
"""

import logging
import re
import math
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class ConfidenceLevel(Enum):
    """Confidence levels for legal responses."""
    VERY_HIGH = "very_high"      # 90-100%
    HIGH = "high"                # 75-89%
    MODERATE = "moderate"        # 60-74%
    LOW = "low"                  # 40-59%
    VERY_LOW = "very_low"        # 0-39%

class ScoringDimension(Enum):
    """Dimensions for confidence scoring."""
    FACTUAL_ACCURACY = "factual_accuracy"
    LEGAL_REASONING = "legal_reasoning"
    CITATION_QUALITY = "citation_quality"
    CONTEXTUAL_RELEVANCE = "contextual_relevance"
    COMPLETENESS = "completeness"
    CLARITY = "clarity"
    CONSISTENCY = "consistency"
    AUTHORITY_SOURCES = "authority_sources"

@dataclass
class DimensionScore:
    """Score for a specific confidence dimension."""
    dimension: ScoringDimension
    score: float  # 0.0 to 1.0
    confidence: float  # How confident we are in this score
    evidence: List[str] = field(default_factory=list)
    reasoning: str = ""
    weight: float = 1.0

@dataclass
class ConfidenceAssessment:
    """Complete confidence assessment for a legal response."""
    overall_score: float
    confidence_level: ConfidenceLevel
    dimension_scores: Dict[ScoringDimension, DimensionScore] = field(default_factory=dict)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    reliability_factors: Dict[str, Any] = field(default_factory=dict)
    uncertainty_areas: List[str] = field(default_factory=list)
    recommendation: str = ""

class FactualAccuracyScorer:
    """
    Evaluates the factual accuracy of legal content.
    
    Assesses the correctness of legal statements, procedural information,
    and statutory/regulatory references within the response.
    """
    
    def __init__(self):
        """Initialize the factual accuracy scorer."""
        self.legal_facts_patterns = self._initialize_legal_patterns()
        self.accuracy_indicators = self._initialize_accuracy_indicators()
        self.uncertainty_markers = [
            "may", "might", "could", "generally", "typically", "often",
            "in most cases", "usually", "commonly", "frequently"
        ]
    
    def _initialize_legal_patterns(self) -> Dict[str, List[str]]:
        """Initialize patterns for legal fact verification."""
        return {
            "constitutional_facts": [
                r"First Amendment.*freedom of speech",
                r"Fourth Amendment.*unreasonable searches",
                r"Fifth Amendment.*(due process|self-incrimination)",
                r"Fourteenth Amendment.*equal protection"
            ],
            "procedural_facts": [
                r"statute of limitations.*years",
                r"Federal Rules of Civil Procedure.*Rule \d+",
                r"appeal.*\d+ days",
                r"motion.*filed within"
            ],
            "statutory_facts": [
                r"\d+ U\.S\.C\. § \d+",
                r"Title \d+.*USC",
                r"Section \d+.*Code"
            ]
        }
    
    def _initialize_accuracy_indicators(self) -> Dict[str, float]:
        """Initialize indicators of factual accuracy."""
        return {
            "specific_citations": 0.3,
            "precise_dates": 0.2,
            "exact_procedures": 0.25,
            "qualified_statements": 0.15,
            "uncertainty_acknowledgment": 0.1
        }
    
    def score_factual_accuracy(
        self,
        content: str,
        query: str,
        context: str = "",
        citations: List[str] = None
    ) -> DimensionScore:
        """
        Score the factual accuracy of legal content.
        
        Args:
            content: Generated content to score
            query: Original query
            context: Supporting context
            citations: List of citations in content
            
        Returns:
            Factual accuracy dimension score
        """
        try:
            score = 0.0
            evidence = []
            reasoning_parts = []
            
            # Check for specific legal citations
            citations = citations or []
            if citations:
                citation_score = min(1.0, len(citations) * 0.2)
                score += citation_score * self.accuracy_indicators["specific_citations"]
                evidence.append(f"Contains {len(citations)} legal citations")
                reasoning_parts.append(f"Citation quality contributes {citation_score:.2f}")
            
            # Check for precise procedural information
            procedural_patterns = [
                r"\d+ days?",
                r"\d+ years?",
                r"Rule \d+",
                r"Section \d+",
                r"within \d+"
            ]
            
            procedural_matches = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                                   for pattern in procedural_patterns)
            if procedural_matches > 0:
                procedural_score = min(1.0, procedural_matches * 0.15)
                score += procedural_score * self.accuracy_indicators["precise_dates"]
                evidence.append(f"Contains {procedural_matches} precise procedural references")
                reasoning_parts.append(f"Procedural precision contributes {procedural_score:.2f}")
            
            # Check for qualified statements (indicates awareness of complexity)
            uncertainty_count = sum(1 for marker in self.uncertainty_markers 
                                  if marker.lower() in content.lower())
            if uncertainty_count > 0:
                qualification_score = min(1.0, uncertainty_count * 0.1)
                score += qualification_score * self.accuracy_indicators["qualified_statements"]
                evidence.append(f"Uses {uncertainty_count} qualifying terms")
                reasoning_parts.append(f"Appropriate qualification contributes {qualification_score:.2f}")
            
            # Check for legal reasoning patterns
            reasoning_patterns = [
                r"under.*(?:statute|law|regulation)",
                r"pursuant to.*(?:section|rule)",
                r"as established in.*(?:case|precedent)",
                r"the court held.*that",
                r"in accordance with.*(?:law|regulation)"
            ]
            
            reasoning_matches = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                                  for pattern in reasoning_patterns)
            if reasoning_matches > 0:
                reasoning_score = min(1.0, reasoning_matches * 0.2)
                score += reasoning_score * self.accuracy_indicators["exact_procedures"]
                evidence.append(f"Contains {reasoning_matches} legal reasoning patterns")
                reasoning_parts.append(f"Legal reasoning contributes {reasoning_score:.2f}")
            
            # Penalize absolute statements without qualification
            absolute_patterns = [
                r"\b(?:always|never|all|none|every|any).*(?:court|law|legal)",
                r"\b(?:guaranteed|certain|definitely).*(?:outcome|result)"
            ]
            
            absolute_matches = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                                 for pattern in absolute_patterns)
            if absolute_matches > 0:
                penalty = min(0.3, absolute_matches * 0.1)
                score -= penalty
                evidence.append(f"Contains {absolute_matches} problematic absolute statements")
                reasoning_parts.append(f"Absolute statements penalty: -{penalty:.2f}")
            
            # Normalize score
            final_score = max(0.0, min(1.0, score))
            
            # Calculate confidence in this score
            confidence = 0.8 if citations and reasoning_matches > 0 else 0.6
            
            reasoning = "; ".join(reasoning_parts) if reasoning_parts else "Basic factual assessment"
            
            return DimensionScore(
                dimension=ScoringDimension.FACTUAL_ACCURACY,
                score=final_score,
                confidence=confidence,
                evidence=evidence,
                reasoning=reasoning,
                weight=0.25  # 25% of overall confidence score
            )
            
        except Exception as e:
            logger.error(f"Factual accuracy scoring failed: {e}")
            return DimensionScore(
                dimension=ScoringDimension.FACTUAL_ACCURACY,
                score=0.5,
                confidence=0.3,
                evidence=[f"Scoring error: {str(e)}"],
                reasoning="Error in factual accuracy assessment"
            )

class LegalReasoningScorer:
    """
    Evaluates the quality of legal reasoning in responses.
    
    Assesses logical structure, legal argumentation patterns,
    and adherence to legal reasoning principles.
    """
    
    def __init__(self):
        """Initialize the legal reasoning scorer."""
        self.reasoning_patterns = self._initialize_reasoning_patterns()
        self.logical_connectors = [
            "therefore", "thus", "consequently", "as a result", "because",
            "since", "given that", "in light of", "accordingly", "hence"
        ]
        self.legal_arguments = [
            "established precedent", "controlling authority", "persuasive authority",
            "statutory interpretation", "legislative intent", "plain meaning",
            "policy considerations", "constitutional analysis"
        ]
    
    def _initialize_reasoning_patterns(self) -> List[Dict[str, Any]]:
        """Initialize legal reasoning patterns."""
        return [
            {
                "name": "rule_application",
                "pattern": r"under.*(?:law|statute|rule).*(?:requires|prohibits|allows)",
                "weight": 0.3,
                "description": "Applies legal rules to facts"
            },
            {
                "name": "case_analysis",
                "pattern": r"(?:court|judge).*(?:held|ruled|found).*(?:that|because)",
                "weight": 0.25,
                "description": "Analyzes case law"
            },
            {
                "name": "balancing_test",
                "pattern": r"(?:balance|weigh|consider).*(?:against|versus|with)",
                "weight": 0.2,
                "description": "Performs legal balancing analysis"
            },
            {
                "name": "policy_reasoning",
                "pattern": r"(?:policy|purpose|intent).*(?:behind|underlying|of)",
                "weight": 0.15,
                "description": "Considers policy implications"
            },
            {
                "name": "distinction_making",
                "pattern": r"(?:distinguish|different|unlike|in contrast)",
                "weight": 0.1,
                "description": "Makes legal distinctions"
            }
        ]
    
    def score_legal_reasoning(
        self,
        content: str,
        query: str,
        context: str = ""
    ) -> DimensionScore:
        """
        Score the quality of legal reasoning.
        
        Args:
            content: Generated content to score
            query: Original query
            context: Supporting context
            
        Returns:
            Legal reasoning dimension score
        """
        try:
            score = 0.0
            evidence = []
            reasoning_parts = []
            
            # Check for legal reasoning patterns
            total_pattern_score = 0.0
            for pattern_info in self.reasoning_patterns:
                matches = len(re.findall(pattern_info["pattern"], content, re.IGNORECASE))
                if matches > 0:
                    pattern_score = min(1.0, matches * 0.2) * pattern_info["weight"]
                    total_pattern_score += pattern_score
                    evidence.append(f"{pattern_info['description']}: {matches} instances")
                    reasoning_parts.append(f"{pattern_info['name']}: {pattern_score:.2f}")
            
            score += min(1.0, total_pattern_score)
            
            # Check for logical connectors
            connector_count = sum(1 for connector in self.logical_connectors 
                                if connector.lower() in content.lower())
            if connector_count > 0:
                connector_score = min(0.3, connector_count * 0.05)
                score += connector_score
                evidence.append(f"Uses {connector_count} logical connectors")
                reasoning_parts.append(f"Logical flow: {connector_score:.2f}")
            
            # Check for legal argument types
            argument_count = sum(1 for arg in self.legal_arguments 
                               if arg.lower() in content.lower())
            if argument_count > 0:
                argument_score = min(0.3, argument_count * 0.1)
                score += argument_score
                evidence.append(f"Employs {argument_count} legal argument types")
                reasoning_parts.append(f"Argument quality: {argument_score:.2f}")
            
            # Check for structured analysis (IRAC-like patterns)
            structure_indicators = [
                r"(?:issue|question).*(?:is|whether)",
                r"(?:rule|law|statute).*(?:states|provides|requires)",
                r"(?:analysis|application|here)",
                r"(?:conclusion|therefore|thus)"
            ]
            
            structure_matches = sum(len(re.findall(indicator, content, re.IGNORECASE)) 
                                  for indicator in structure_indicators)
            if structure_matches >= 2:  # At least 2 IRAC elements
                structure_score = min(0.2, structure_matches * 0.05)
                score += structure_score
                evidence.append(f"Shows structured analysis with {structure_matches} elements")
                reasoning_parts.append(f"Structure: {structure_score:.2f}")
            
            # Penalty for conclusory statements without reasoning
            conclusory_patterns = [
                r"(?:clearly|obviously|undoubtedly).*(?:illegal|legal|required)",
                r"(?:simply|just|merely).*(?:need to|must|should)"
            ]
            
            conclusory_matches = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                                   for pattern in conclusory_patterns)
            if conclusory_matches > 0:
                penalty = min(0.2, conclusory_matches * 0.05)
                score -= penalty
                evidence.append(f"Contains {conclusory_matches} conclusory statements")
                reasoning_parts.append(f"Conclusory penalty: -{penalty:.2f}")
            
            # Normalize score
            final_score = max(0.0, min(1.0, score))
            
            # Calculate confidence based on evidence strength
            confidence = 0.8 if total_pattern_score > 0.3 and connector_count > 2 else 0.6
            
            reasoning = "; ".join(reasoning_parts) if reasoning_parts else "Basic reasoning assessment"
            
            return DimensionScore(
                dimension=ScoringDimension.LEGAL_REASONING,
                score=final_score,
                confidence=confidence,
                evidence=evidence,
                reasoning=reasoning,
                weight=0.25  # 25% of overall confidence score
            )
            
        except Exception as e:
            logger.error(f"Legal reasoning scoring failed: {e}")
            return DimensionScore(
                dimension=ScoringDimension.LEGAL_REASONING,
                score=0.5,
                confidence=0.3,
                evidence=[f"Scoring error: {str(e)}"],
                reasoning="Error in legal reasoning assessment"
            )

class CitationQualityScorer:
    """
    Evaluates the quality and appropriateness of legal citations.
    
    Assesses citation accuracy, relevance, authority level,
    and proper formatting according to legal citation standards.
    """
    
    def __init__(self):
        """Initialize the citation quality scorer."""
        self.authority_hierarchy = {
            "supreme_court": 1.0,
            "circuit_court": 0.9,
            "district_court": 0.7,
            "state_supreme": 0.85,
            "state_appellate": 0.75,
            "state_trial": 0.6,
            "constitution": 1.0,
            "federal_statute": 0.95,
            "state_statute": 0.85,
            "regulation": 0.8,
            "law_review": 0.6,
            "treatise": 0.7
        }
        
        self.citation_patterns = {
            "supreme_court": r"\d+\s+U\.S\.\s+\d+",
            "circuit_court": r"\d+\s+F\.\s*(?:2d|3d)\s+\d+",
            "district_court": r"\d+\s+F\.\s*Supp\.\s*(?:2d|3d)?\s+\d+",
            "federal_statute": r"\d+\s+U\.S\.C\.\s*§?\s*\d+",
            "constitution": r"U\.S\.\s*Const\.\s*(?:art\.|amend\.)",
            "regulation": r"\d+\s+C\.F\.R\.\s*§?\s*\d+"
        }
    
    def score_citation_quality(
        self,
        content: str,
        citations: List[str] = None,
        legal_domain: str = "general"
    ) -> DimensionScore:
        """
        Score the quality of citations in legal content.
        
        Args:
            content: Generated content to score
            citations: List of parsed citations
            legal_domain: Legal domain for relevance assessment
            
        Returns:
            Citation quality dimension score
        """
        try:
            score = 0.0
            evidence = []
            reasoning_parts = []
            citations = citations or []
            
            if not citations and not self._has_citation_patterns(content):
                # No citations found
                return DimensionScore(
                    dimension=ScoringDimension.CITATION_QUALITY,
                    score=0.3,  # Neutral score for content without citations
                    confidence=0.9,
                    evidence=["No citations found in content"],
                    reasoning="Content lacks legal citations",
                    weight=0.15
                )
            
            # Analyze citation patterns in content
            detected_citations = self._detect_citations(content)
            all_citations = citations + detected_citations
            
            if all_citations:
                # Quantity score (diminishing returns)
                quantity_score = min(0.3, len(all_citations) * 0.1)
                score += quantity_score
                evidence.append(f"Contains {len(all_citations)} citations")
                reasoning_parts.append(f"Citation quantity: {quantity_score:.2f}")
                
                # Authority score based on source hierarchy
                authority_scores = []
                for citation in all_citations:
                    authority_score = self._assess_citation_authority(citation)
                    authority_scores.append(authority_score)
                
                if authority_scores:
                    avg_authority = sum(authority_scores) / len(authority_scores)
                    authority_contribution = avg_authority * 0.4
                    score += authority_contribution
                    evidence.append(f"Average citation authority: {avg_authority:.2f}")
                    reasoning_parts.append(f"Citation authority: {authority_contribution:.2f}")
                
                # Relevance score (basic keyword matching)
                relevance_score = self._assess_citation_relevance(all_citations, content, legal_domain)
                score += relevance_score * 0.2
                evidence.append(f"Citation relevance score: {relevance_score:.2f}")
                reasoning_parts.append(f"Citation relevance: {relevance_score * 0.2:.2f}")
                
                # Formatting score
                formatting_score = self._assess_citation_formatting(all_citations)
                score += formatting_score * 0.1
                evidence.append(f"Citation formatting score: {formatting_score:.2f}")
                reasoning_parts.append(f"Citation formatting: {formatting_score * 0.1:.2f}")
            
            # Normalize score
            final_score = max(0.0, min(1.0, score))
            
            # Calculate confidence based on citation analysis
            confidence = 0.8 if len(all_citations) > 0 else 0.5
            
            reasoning = "; ".join(reasoning_parts) if reasoning_parts else "Citation quality assessment"
            
            return DimensionScore(
                dimension=ScoringDimension.CITATION_QUALITY,
                score=final_score,
                confidence=confidence,
                evidence=evidence,
                reasoning=reasoning,
                weight=0.15  # 15% of overall confidence score
            )
            
        except Exception as e:
            logger.error(f"Citation quality scoring failed: {e}")
            return DimensionScore(
                dimension=ScoringDimension.CITATION_QUALITY,
                score=0.3,
                confidence=0.3,
                evidence=[f"Scoring error: {str(e)}"],
                reasoning="Error in citation quality assessment"
            )
    
    def _has_citation_patterns(self, content: str) -> bool:
        """Check if content contains citation patterns."""
        for pattern in self.citation_patterns.values():
            if re.search(pattern, content):
                return True
        return False
    
    def _detect_citations(self, content: str) -> List[str]:
        """Detect citations in content using patterns."""
        citations = []
        for citation_type, pattern in self.citation_patterns.items():
            matches = re.findall(pattern, content)
            citations.extend(matches)
        return citations
    
    def _assess_citation_authority(self, citation: str) -> float:
        """Assess the authority level of a citation."""
        citation_lower = citation.lower()
        
        # Check against authority patterns
        if "u.s." in citation_lower and not "c.f.r" in citation_lower:
            return self.authority_hierarchy["supreme_court"]
        elif "f.2d" in citation_lower or "f.3d" in citation_lower:
            return self.authority_hierarchy["circuit_court"]
        elif "f. supp" in citation_lower:
            return self.authority_hierarchy["district_court"]
        elif "u.s.c" in citation_lower:
            return self.authority_hierarchy["federal_statute"]
        elif "const" in citation_lower:
            return self.authority_hierarchy["constitution"]
        elif "c.f.r" in citation_lower:
            return self.authority_hierarchy["regulation"]
        else:
            return 0.5  # Unknown authority level
    
    def _assess_citation_relevance(self, citations: List[str], content: str, legal_domain: str) -> float:
        """Assess relevance of citations to content and domain."""
        if not citations:
            return 0.0
        
        relevance_score = 0.5  # Base relevance score
        
        # Domain-specific relevance indicators
        domain_indicators = {
            "contract": ["contract", "agreement", "breach", "damages"],
            "constitutional": ["amendment", "constitution", "rights", "due process"],
            "criminal": ["criminal", "prosecution", "defendant", "guilty"],
            "civil": ["civil", "plaintiff", "defendant", "damages"]
        }
        
        if legal_domain in domain_indicators:
            domain_terms = domain_indicators[legal_domain]
            content_lower = content.lower()
            
            matching_terms = sum(1 for term in domain_terms if term in content_lower)
            if matching_terms > 0:
                relevance_score += min(0.3, matching_terms * 0.1)
        
        return min(1.0, relevance_score)
    
    def _assess_citation_formatting(self, citations: List[str]) -> float:
        """Assess citation formatting quality."""
        if not citations:
            return 0.0
        
        formatting_score = 0.0
        
        for citation in citations:
            # Check for proper spacing and punctuation
            if re.search(r'\d+\s+[A-Z]', citation):  # Volume and reporter
                formatting_score += 0.3
            if re.search(r'\(\d{4}\)', citation):  # Year in parentheses
                formatting_score += 0.2
            if '.' in citation:  # Proper abbreviations
                formatting_score += 0.1
        
        return min(1.0, formatting_score / len(citations))

class ConfidenceScorer:
    """
    Main confidence scoring system for legal AI responses.
    
    Combines multiple scoring dimensions to provide comprehensive
    confidence assessment for legal content reliability.
    """
    
    def __init__(self):
        """Initialize the confidence scorer."""
        self.factual_scorer = FactualAccuracyScorer()
        self.reasoning_scorer = LegalReasoningScorer()
        self.citation_scorer = CitationQualityScorer()
        
        # Default dimension weights
        self.dimension_weights = {
            ScoringDimension.FACTUAL_ACCURACY: 0.25,
            ScoringDimension.LEGAL_REASONING: 0.25,
            ScoringDimension.CITATION_QUALITY: 0.15,
            ScoringDimension.CONTEXTUAL_RELEVANCE: 0.15,
            ScoringDimension.COMPLETENESS: 0.10,
            ScoringDimension.CLARITY: 0.10
        }
    
    def calculate_confidence(
        self,
        content: str,
        query: str,
        context: str = "",
        citations: List[str] = None,
        legal_domain: str = "general",
        custom_weights: Dict[ScoringDimension, float] = None
    ) -> ConfidenceAssessment:
        """
        Calculate comprehensive confidence score for legal content.
        
        Args:
            content: Generated content to score
            query: Original query
            context: Supporting context
            citations: List of citations in content
            legal_domain: Legal domain for context
            custom_weights: Custom dimension weights
            
        Returns:
            Complete confidence assessment
        """
        try:
            dimension_scores = {}
            weights = custom_weights or self.dimension_weights
            
            # Calculate individual dimension scores
            dimension_scores[ScoringDimension.FACTUAL_ACCURACY] = self.factual_scorer.score_factual_accuracy(
                content, query, context, citations
            )
            
            dimension_scores[ScoringDimension.LEGAL_REASONING] = self.reasoning_scorer.score_legal_reasoning(
                content, query, context
            )
            
            dimension_scores[ScoringDimension.CITATION_QUALITY] = self.citation_scorer.score_citation_quality(
                content, citations, legal_domain
            )
            
            # Additional dimension scores
            dimension_scores[ScoringDimension.CONTEXTUAL_RELEVANCE] = self._score_contextual_relevance(
                content, query, context
            )
            
            dimension_scores[ScoringDimension.COMPLETENESS] = self._score_completeness(
                content, query
            )
            
            dimension_scores[ScoringDimension.CLARITY] = self._score_clarity(content)
            
            # Calculate weighted overall score
            overall_score = 0.0
            total_weight = 0.0
            
            for dimension, score_obj in dimension_scores.items():
                weight = weights.get(dimension, 0.0)
                if weight > 0:
                    weighted_contribution = score_obj.score * score_obj.confidence * weight
                    overall_score += weighted_contribution
                    total_weight += weight * score_obj.confidence
            
            if total_weight > 0:
                overall_score = overall_score / total_weight
            else:
                overall_score = 0.5  # Default neutral score
            
            # Determine confidence level
            confidence_level = self._score_to_confidence_level(overall_score)
            
            # Generate strengths and weaknesses
            strengths, weaknesses = self._analyze_strengths_weaknesses(dimension_scores)
            
            # Generate reliability factors
            reliability_factors = self._calculate_reliability_factors(
                dimension_scores, content, query, citations
            )
            
            # Identify uncertainty areas
            uncertainty_areas = self._identify_uncertainty_areas(dimension_scores, content)
            
            # Generate recommendation
            recommendation = self._generate_recommendation(overall_score, confidence_level, weaknesses)
            
            return ConfidenceAssessment(
                overall_score=overall_score,
                confidence_level=confidence_level,
                dimension_scores=dimension_scores,
                strengths=strengths,
                weaknesses=weaknesses,
                reliability_factors=reliability_factors,
                uncertainty_areas=uncertainty_areas,
                recommendation=recommendation
            )
            
        except Exception as e:
            logger.error(f"Confidence scoring failed: {e}")
            return ConfidenceAssessment(
                overall_score=0.3,
                confidence_level=ConfidenceLevel.LOW,
                dimension_scores={},
                weaknesses=[f"Confidence assessment error: {str(e)}"],
                recommendation="Manual review required due to scoring error"
            )
    
    def _score_contextual_relevance(self, content: str, query: str, context: str) -> DimensionScore:
        """Score contextual relevance of the response."""
        try:
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            content_words = set(re.findall(r'\b\w+\b', content.lower()))
            
            # Remove stop words
            stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
            query_words -= stop_words
            content_words -= stop_words
            
            if not query_words:
                overlap_ratio = 0.5
            else:
                overlap = len(query_words & content_words)
                overlap_ratio = overlap / len(query_words)
            
            # Boost for legal-specific relevance
            legal_terms_query = query_words & {"law", "legal", "court", "statute", "case", "regulation"}
            legal_terms_content = content_words & {"law", "legal", "court", "statute", "case", "regulation"}
            legal_overlap = len(legal_terms_query & legal_terms_content)
            
            final_score = min(1.0, overlap_ratio + (legal_overlap * 0.1))
            
            return DimensionScore(
                dimension=ScoringDimension.CONTEXTUAL_RELEVANCE,
                score=final_score,
                confidence=0.8,
                evidence=[f"Word overlap: {overlap_ratio:.2f}", f"Legal term overlap: {legal_overlap}"],
                reasoning=f"Relevance based on word overlap ({overlap_ratio:.2f}) and legal terms ({legal_overlap})"
            )
            
        except Exception as e:
            return DimensionScore(
                dimension=ScoringDimension.CONTEXTUAL_RELEVANCE,
                score=0.5,
                confidence=0.3,
                evidence=[f"Error: {str(e)}"],
                reasoning="Error in relevance assessment"
            )
    
    def _score_completeness(self, content: str, query: str) -> DimensionScore:
        """Score completeness of the response."""
        try:
            # Basic completeness indicators
            word_count = len(content.split())
            sentence_count = len(re.split(r'[.!?]+', content.strip()))
            paragraph_count = len([p for p in content.split('\n\n') if p.strip()])
            
            # Score based on response length and structure
            length_score = min(1.0, word_count / 200)  # Optimal around 200 words
            structure_score = min(1.0, (sentence_count / 5) * (paragraph_count / 2))
            
            # Check for comprehensive coverage
            coverage_indicators = [
                "background", "analysis", "conclusion", "considerations",
                "factors", "requirements", "procedures", "implications"
            ]
            
            coverage_count = sum(1 for indicator in coverage_indicators 
                               if indicator in content.lower())
            coverage_score = min(1.0, coverage_count / 4)
            
            final_score = (length_score + structure_score + coverage_score) / 3
            
            return DimensionScore(
                dimension=ScoringDimension.COMPLETENESS,
                score=final_score,
                confidence=0.7,
                evidence=[
                    f"Word count: {word_count}",
                    f"Sentences: {sentence_count}",
                    f"Coverage indicators: {coverage_count}"
                ],
                reasoning=f"Completeness based on length ({length_score:.2f}), structure ({structure_score:.2f}), and coverage ({coverage_score:.2f})"
            )
            
        except Exception as e:
            return DimensionScore(
                dimension=ScoringDimension.COMPLETENESS,
                score=0.5,
                confidence=0.3,
                evidence=[f"Error: {str(e)}"],
                reasoning="Error in completeness assessment"
            )
    
    def _score_clarity(self, content: str) -> DimensionScore:
        """Score clarity and readability of the response."""
        try:
            sentences = re.split(r'[.!?]+', content.strip())
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return DimensionScore(
                    dimension=ScoringDimension.CLARITY,
                    score=0.0,
                    confidence=0.9,
                    evidence=["No sentences found"],
                    reasoning="Content lacks sentence structure"
                )
            
            # Average sentence length
            avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
            length_score = max(0.0, 1.0 - max(0, avg_sentence_length - 25) / 25)
            
            # Legal jargon density (should be moderate)
            legal_jargon = [
                "whereas", "heretofore", "aforementioned", "pursuant",
                "notwithstanding", "thereunder", "herein", "thereof"
            ]
            jargon_count = sum(1 for term in legal_jargon if term in content.lower())
            jargon_ratio = jargon_count / len(sentences)
            jargon_score = max(0.0, 1.0 - jargon_ratio)  # Lower jargon is better for clarity
            
            # Passive voice detection (lower is better for clarity)
            passive_patterns = [r'\b(?:was|were|is|are|been)\s+\w+ed\b']
            passive_count = sum(len(re.findall(pattern, content, re.IGNORECASE)) 
                              for pattern in passive_patterns)
            passive_ratio = passive_count / len(sentences) if sentences else 0
            passive_score = max(0.0, 1.0 - passive_ratio)
            
            final_score = (length_score + jargon_score + passive_score) / 3
            
            return DimensionScore(
                dimension=ScoringDimension.CLARITY,
                score=final_score,
                confidence=0.8,
                evidence=[
                    f"Average sentence length: {avg_sentence_length:.1f}",
                    f"Legal jargon ratio: {jargon_ratio:.2f}",
                    f"Passive voice ratio: {passive_ratio:.2f}"
                ],
                reasoning=f"Clarity based on sentence length ({length_score:.2f}), jargon usage ({jargon_score:.2f}), and passive voice ({passive_score:.2f})"
            )
            
        except Exception as e:
            return DimensionScore(
                dimension=ScoringDimension.CLARITY,
                score=0.5,
                confidence=0.3,
                evidence=[f"Error: {str(e)}"],
                reasoning="Error in clarity assessment"
            )
    
    def _score_to_confidence_level(self, score: float) -> ConfidenceLevel:
        """Convert numeric score to confidence level."""
        if score >= 0.9:
            return ConfidenceLevel.VERY_HIGH
        elif score >= 0.75:
            return ConfidenceLevel.HIGH
        elif score >= 0.6:
            return ConfidenceLevel.MODERATE
        elif score >= 0.4:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW
    
    def _analyze_strengths_weaknesses(
        self,
        dimension_scores: Dict[ScoringDimension, DimensionScore]
    ) -> Tuple[List[str], List[str]]:
        """Analyze strengths and weaknesses from dimension scores."""
        strengths = []
        weaknesses = []
        
        for dimension, score_obj in dimension_scores.items():
            if score_obj.score >= 0.8:
                strengths.append(f"Strong {dimension.value.replace('_', ' ')}: {score_obj.score:.2f}")
            elif score_obj.score <= 0.4:
                weaknesses.append(f"Weak {dimension.value.replace('_', ' ')}: {score_obj.score:.2f}")
        
        return strengths, weaknesses
    
    def _calculate_reliability_factors(
        self,
        dimension_scores: Dict[ScoringDimension, DimensionScore],
        content: str,
        query: str,
        citations: List[str] = None
    ) -> Dict[str, Any]:
        """Calculate reliability factors."""
        citations = citations or []
        
        return {
            "citation_count": len(citations),
            "content_length": len(content.split()),
            "legal_reasoning_present": any(
                score.dimension == ScoringDimension.LEGAL_REASONING and score.score > 0.6
                for score in dimension_scores.values()
            ),
            "high_authority_citations": sum(
                1 for citation in citations
                if any(term in citation.lower() for term in ["u.s.", "supreme", "circuit"])
            ),
            "uncertainty_acknowledged": any(
                term in content.lower() for term in ["may", "might", "generally", "typically"]
            )
        }
    
    def _identify_uncertainty_areas(
        self,
        dimension_scores: Dict[ScoringDimension, DimensionScore],
        content: str
    ) -> List[str]:
        """Identify areas of uncertainty in the response."""
        uncertainty_areas = []
        
        # Low scoring dimensions indicate uncertainty
        for dimension, score_obj in dimension_scores.items():
            if score_obj.score < 0.5:
                uncertainty_areas.append(f"Low confidence in {dimension.value.replace('_', ' ')}")
        
        # Content-based uncertainty indicators
        uncertainty_phrases = [
            "may depend on", "could vary", "might require", "generally speaking",
            "in most cases", "typically", "often", "usually"
        ]
        
        found_uncertainty = [phrase for phrase in uncertainty_phrases if phrase in content.lower()]
        if found_uncertainty:
            uncertainty_areas.append(f"Qualified statements present: {', '.join(found_uncertainty[:3])}")
        
        return uncertainty_areas
    
    def _generate_recommendation(
        self,
        overall_score: float,
        confidence_level: ConfidenceLevel,
        weaknesses: List[str]
    ) -> str:
        """Generate recommendation based on confidence assessment."""
        if confidence_level == ConfidenceLevel.VERY_HIGH:
            return "High confidence response suitable for informational use with standard disclaimers."
        elif confidence_level == ConfidenceLevel.HIGH:
            return "Good confidence response appropriate for general guidance with disclaimers."
        elif confidence_level == ConfidenceLevel.MODERATE:
            return "Moderate confidence response requiring additional disclaimers and professional consultation advice."
        elif confidence_level == ConfidenceLevel.LOW:
            return "Low confidence response requiring significant disclaimers and strong professional consultation recommendations."
        else:
            return "Very low confidence response not recommended for user presentation without major revision."

def test_confidence_scoring():
    """Test the confidence scoring system."""
    print("🚀 Testing Confidence Scoring System...")
    print("=" * 60)
    
    # Initialize scorer
    scorer = ConfidenceScorer()
    
    # Test cases with different quality levels
    test_cases = [
        {
            "content": """
            Under federal contract law, a valid contract requires three essential elements: offer, acceptance, and consideration. 
            As established in Lucy v. Zehmer, 196 Va. 493 (1954), the objective intent of the parties determines whether a 
            valid offer exists. The Restatement (Second) of Contracts § 24 defines an offer as a manifestation of willingness 
            to enter into a bargain. Therefore, in analyzing your situation, the court would examine whether the parties' 
            communications constitute a valid offer under these established principles.
            """,
            "query": "What makes a contract valid?",
            "citations": ["Lucy v. Zehmer, 196 Va. 493 (1954)", "Restatement (Second) of Contracts § 24"],
            "expected": "High confidence - strong legal reasoning and citations"
        },
        {
            "content": """
            You should definitely file a motion to dismiss immediately. This will guarantee success in your case. 
            Courts always grant these motions when filed properly. There's no need to consult an attorney 
            because this is a simple matter that you can handle yourself.
            """,
            "query": "Should I file a motion to dismiss?",
            "citations": [],
            "expected": "Low confidence - overly confident advice without reasoning"
        },
        {
            "content": """
            Constitutional rights vary by jurisdiction. Generally, the Fourth Amendment may provide some protections. 
            Courts might consider various factors. You should probably consult someone about this.
            """,
            "query": "What are my Fourth Amendment rights?",
            "citations": [],
            "expected": "Low confidence - vague and uncertain"
        },
        {
            "content": """
            The Supreme Court's decision in Miranda v. Arizona, 384 U.S. 436 (1966), established that suspects 
            must be informed of their rights before custodial interrogation. However, the application of Miranda 
            rights depends on several factors including whether the individual is in custody and whether 
            interrogation is occurring. Courts analyze these factors on a case-by-case basis, considering 
            the totality of circumstances.
            """,
            "query": "When do Miranda rights apply?",
            "citations": ["Miranda v. Arizona, 384 U.S. 436 (1966)"],
            "expected": "High confidence - good authority and qualified analysis"
        }
    ]
    
    print(f"📝 Testing {len(test_cases)} confidence scoring scenarios...")
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n🔍 Test Case {i}: {case['expected']}")
        print(f"   Query: {case['query']}")
        print(f"   Content: {case['content'][:80].strip()}...")
        
        assessment = scorer.calculate_confidence(
            content=case["content"],
            query=case["query"],
            citations=case["citations"],
            legal_domain="general"
        )
        
        print(f"   📊 Confidence Assessment:")
        print(f"      Overall Score: {assessment.overall_score:.2f}")
        print(f"      Confidence Level: {assessment.confidence_level.value}")
        print(f"      Strengths: {len(assessment.strengths)}")
        print(f"      Weaknesses: {len(assessment.weaknesses)}")
        
        if assessment.strengths:
            print(f"      💪 Top Strength: {assessment.strengths[0]}")
        
        if assessment.weaknesses:
            print(f"      ⚠️ Top Weakness: {assessment.weaknesses[0]}")
        
        print(f"      🎯 Recommendation: {assessment.recommendation[:80]}...")
        
        # Show dimension scores
        print(f"      📈 Dimension Scores:")
        for dimension, score_obj in assessment.dimension_scores.items():
            print(f"         {dimension.value}: {score_obj.score:.2f} (confidence: {score_obj.confidence:.2f})")
    
    print(f"\n✅ Confidence scoring system test completed!")

if __name__ == "__main__":
    test_confidence_scoring()
