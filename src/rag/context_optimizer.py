#!/usr/bin/env python3
"""
Context Window Optimization Module

Optimizes context window size and relevance for legal document retrieval
to maximize information density while staying within model token limits.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum
import math
import re
from collections import Counter

from .query_processor import ProcessedQuery, QueryType
from .query_expansion import ExpandedQuery

logger = logging.getLogger(__name__)

class ContextType(Enum):
    """Types of context segments."""
    LEGAL_CITATION = "legal_citation"
    CASE_HOLDING = "case_holding"
    STATUTORY_TEXT = "statutory_text"
    LEGAL_DOCTRINE = "legal_doctrine"
    PROCEDURAL_RULE = "procedural_rule"
    FACTUAL_BACKGROUND = "factual_background"
    LEGAL_ANALYSIS = "legal_analysis"
    CONCLUSION = "conclusion"

@dataclass
class ContextSegment:
    """Individual context segment with metadata."""
    text: str
    segment_type: ContextType
    relevance_score: float
    token_count: int
    source_document: str
    position_in_document: int
    contains_citations: bool
    legal_concepts: List[str]
    query_term_matches: int
    expansion_term_matches: int
    
@dataclass
class OptimizedContext:
    """Optimized context window with segments and metadata."""
    segments: List[ContextSegment]
    total_tokens: int
    total_relevance: float
    coverage_score: float
    diversity_score: float
    citation_density: float
    concept_coverage: Set[str]
    optimization_strategy: str
    query_coverage: float

class ContextOptimizer:
    """Advanced context window optimization for legal queries."""
    
    def __init__(self, max_tokens: int = 4000, min_tokens: int = 1000):
        """
        Initialize the context optimizer.
        
        Args:
            max_tokens: Maximum tokens allowed in context window
            min_tokens: Minimum tokens required for effective context
        """
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        
        # Token estimation (rough approximation: 1 token ≈ 4 characters)
        self.chars_per_token = 4
        
        # Legal text patterns for context type detection
        self.context_patterns = {
            ContextType.LEGAL_CITATION: [
                r'\d+\s+U\.S\.?\s+\d+',
                r'\d+\s+F\.?\d*d?\s+\d+',
                r'\d+\s+S\.Ct\.?\s+\d+',
                r'§\s*\d+',
                r'U\.S\.C\.?\s*§'
            ],
            ContextType.CASE_HOLDING: [
                r'(held|holding|rule|ruled that)',
                r'(court.*held|court.*found|court.*concluded)',
                r'(decision|judgment).*that'
            ],
            ContextType.STATUTORY_TEXT: [
                r'(section|subsection|paragraph)',
                r'(shall|must|may not|prohibited)',
                r'(statute|code|regulation)'
            ],
            ContextType.LEGAL_DOCTRINE: [
                r'(doctrine|principle|test|standard)',
                r'(strict scrutiny|rational basis|intermediate)',
                r'(due process|equal protection)'
            ],
            ContextType.PROCEDURAL_RULE: [
                r'(rule|procedure|motion|filing)',
                r'(Fed\.?\s*R\.?\s*Civ\.?\s*P)',
                r'(summary judgment|discovery|pleading)'
            ]
        }
        
        # Query type priority weights for context types
        self.type_priorities = {
            QueryType.CONSTITUTIONAL: {
                ContextType.LEGAL_DOCTRINE: 1.0,
                ContextType.CASE_HOLDING: 0.9,
                ContextType.LEGAL_CITATION: 0.8,
                ContextType.LEGAL_ANALYSIS: 0.7,
                ContextType.STATUTORY_TEXT: 0.6
            },
            QueryType.STATUTORY: {
                ContextType.STATUTORY_TEXT: 1.0,
                ContextType.LEGAL_CITATION: 0.9,
                ContextType.LEGAL_ANALYSIS: 0.8,
                ContextType.CASE_HOLDING: 0.7,
                ContextType.LEGAL_DOCTRINE: 0.6
            },
            QueryType.CASE_LAW: {
                ContextType.CASE_HOLDING: 1.0,
                ContextType.LEGAL_CITATION: 0.9,
                ContextType.LEGAL_ANALYSIS: 0.8,
                ContextType.LEGAL_DOCTRINE: 0.7,
                ContextType.FACTUAL_BACKGROUND: 0.6
            },
            QueryType.PROCEDURAL: {
                ContextType.PROCEDURAL_RULE: 1.0,
                ContextType.LEGAL_CITATION: 0.9,
                ContextType.LEGAL_ANALYSIS: 0.8,
                ContextType.CASE_HOLDING: 0.7,
                ContextType.STATUTORY_TEXT: 0.6
            }
        }
    
    def optimize_context(
        self,
        retrieved_documents: List[Dict[str, Any]],
        expanded_query: ExpandedQuery,
        strategy: str = "balanced"
    ) -> OptimizedContext:
        """
        Optimize context window from retrieved documents.
        
        Args:
            retrieved_documents: List of retrieved document dictionaries
            expanded_query: ExpandedQuery with expansion terms
            strategy: Optimization strategy ("balanced", "coverage", "relevance", "diversity")
            
        Returns:
            OptimizedContext with selected segments
        """
        logger.info(f"Optimizing context for {len(retrieved_documents)} documents using '{strategy}' strategy")
        
        # 1. Extract and analyze segments from documents
        all_segments = self._extract_segments(retrieved_documents, expanded_query)
        
        # 2. Calculate relevance scores for all segments
        scored_segments = self._score_segments(all_segments, expanded_query)
        
        # 3. Apply optimization strategy
        if strategy == "relevance":
            selected_segments = self._optimize_for_relevance(scored_segments)
        elif strategy == "coverage":
            selected_segments = self._optimize_for_coverage(scored_segments, expanded_query)
        elif strategy == "diversity":
            selected_segments = self._optimize_for_diversity(scored_segments)
        else:  # balanced
            selected_segments = self._optimize_balanced(scored_segments, expanded_query)
        
        # 4. Calculate optimization metrics
        metrics = self._calculate_optimization_metrics(selected_segments, expanded_query)
        
        return OptimizedContext(
            segments=selected_segments,
            total_tokens=sum(seg.token_count for seg in selected_segments),
            total_relevance=sum(seg.relevance_score for seg in selected_segments),
            coverage_score=metrics['coverage_score'],
            diversity_score=metrics['diversity_score'],
            citation_density=metrics['citation_density'],
            concept_coverage=metrics['concept_coverage'],
            optimization_strategy=strategy,
            query_coverage=metrics['query_coverage']
        )
    
    def _extract_segments(
        self,
        documents: List[Dict[str, Any]],
        expanded_query: ExpandedQuery
    ) -> List[ContextSegment]:
        """Extract meaningful segments from documents."""
        segments = []
        
        for doc_idx, doc in enumerate(documents):
            text = doc.get('content', '')
            metadata = doc.get('metadata', {})
            
            # Split document into logical segments (paragraphs)
            paragraphs = self._split_into_paragraphs(text)
            
            for para_idx, paragraph in enumerate(paragraphs):
                if len(paragraph.strip()) < 50:  # Skip very short paragraphs
                    continue
                
                # Determine segment type
                segment_type = self._classify_segment_type(paragraph)
                
                # Calculate token count
                token_count = self._estimate_tokens(paragraph)
                
                # Extract legal concepts
                legal_concepts = self._extract_legal_concepts(paragraph)
                
                # Count query and expansion term matches
                query_matches = self._count_term_matches(
                    paragraph, expanded_query.processed_query.key_terms
                )
                expansion_matches = self._count_expansion_matches(
                    paragraph, expanded_query.expanded_terms
                )
                
                # Check for citations
                contains_citations = self._contains_citations(paragraph)
                
                segment = ContextSegment(
                    text=paragraph,
                    segment_type=segment_type,
                    relevance_score=0.0,  # Will be calculated later
                    token_count=token_count,
                    source_document=metadata.get('filename', f'doc_{doc_idx}'),
                    position_in_document=para_idx,
                    contains_citations=contains_citations,
                    legal_concepts=legal_concepts,
                    query_term_matches=query_matches,
                    expansion_term_matches=expansion_matches
                )
                
                segments.append(segment)
        
        return segments
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into logical paragraphs."""
        # Split on double newlines and filter empty paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # Further split very long paragraphs at sentence boundaries
        refined_paragraphs = []
        for para in paragraphs:
            if len(para) > 1000:  # Split long paragraphs
                sentences = re.split(r'\.(?:\s+[A-Z])', para)
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk + sentence) > 800:
                        if current_chunk:
                            refined_paragraphs.append(current_chunk.strip())
                        current_chunk = sentence
                    else:
                        current_chunk += sentence + ". "
                
                if current_chunk:
                    refined_paragraphs.append(current_chunk.strip())
            else:
                refined_paragraphs.append(para)
        
        return refined_paragraphs
    
    def _classify_segment_type(self, text: str) -> ContextType:
        """Classify the type of context segment."""
        text_lower = text.lower()
        
        # Score each context type based on pattern matches
        type_scores = {}
        
        for context_type, patterns in self.context_patterns.items():
            score = 0
            for pattern in patterns:
                matches = len(re.findall(pattern, text, re.IGNORECASE))
                score += matches
            type_scores[context_type] = score
        
        # Return type with highest score, or default to LEGAL_ANALYSIS
        if type_scores and max(type_scores.values()) > 0:
            return max(type_scores, key=type_scores.get)
        else:
            # Default classification based on content characteristics
            if 'held' in text_lower or 'holding' in text_lower:
                return ContextType.CASE_HOLDING
            elif 'analysis' in text_lower or 'reasoning' in text_lower:
                return ContextType.LEGAL_ANALYSIS
            elif 'conclusion' in text_lower or 'therefore' in text_lower:
                return ContextType.CONCLUSION
            else:
                return ContextType.LEGAL_ANALYSIS
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return max(1, len(text) // self.chars_per_token)
    
    def _extract_legal_concepts(self, text: str) -> List[str]:
        """Extract legal concepts from text."""
        concepts = []
        
        # Common legal concept patterns
        concept_patterns = [
            r'due process',
            r'equal protection',
            r'strict scrutiny',
            r'rational basis',
            r'summary judgment',
            r'negligence',
            r'breach of contract',
            r'constitutional rights',
            r'federal jurisdiction',
            r'appellate review'
        ]
        
        for pattern in concept_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                concepts.append(pattern.replace(' ', '_'))
        
        return concepts
    
    def _count_term_matches(self, text: str, terms: List[str]) -> int:
        """Count matches of query terms in text."""
        text_lower = text.lower()
        matches = 0
        
        for term in terms:
            term_lower = term.lower()
            matches += len(re.findall(rf'\b{re.escape(term_lower)}\b', text_lower))
        
        return matches
    
    def _count_expansion_matches(self, text: str, expansion_terms) -> int:
        """Count matches of expansion terms in text."""
        text_lower = text.lower()
        matches = 0
        
        for exp_term in expansion_terms:
            term_lower = exp_term.term.lower()
            term_matches = len(re.findall(rf'\b{re.escape(term_lower)}\b', text_lower))
            # Weight by expansion term weight
            matches += int(term_matches * exp_term.weight)
        
        return matches
    
    def _contains_citations(self, text: str) -> bool:
        """Check if text contains legal citations."""
        citation_patterns = [
            r'\d+\s+U\.S\.?\s+\d+',
            r'\d+\s+F\.?\d*d?\s+\d+',
            r'\d+\s+S\.Ct\.?\s+\d+',
            r'§\s*\d+',
            r'U\.S\.C\.?\s*§'
        ]
        
        for pattern in citation_patterns:
            if re.search(pattern, text):
                return True
        
        return False
    
    def _score_segments(
        self,
        segments: List[ContextSegment],
        expanded_query: ExpandedQuery
    ) -> List[ContextSegment]:
        """Calculate relevance scores for all segments."""
        query_type = expanded_query.processed_query.query_type
        
        for segment in segments:
            # Base relevance from term matches
            query_score = segment.query_term_matches * 2.0
            expansion_score = segment.expansion_term_matches * 0.5
            
            # Type-based bonus
            type_priorities = self.type_priorities.get(query_type, {})
            type_bonus = type_priorities.get(segment.segment_type, 0.5)
            
            # Citation bonus
            citation_bonus = 0.3 if segment.contains_citations else 0.0
            
            # Concept coverage bonus
            concept_bonus = len(segment.legal_concepts) * 0.2
            
            # Position bonus (earlier segments slightly preferred)
            position_bonus = max(0, 0.2 - (segment.position_in_document * 0.02))
            
            # Length normalization (prefer segments with good content density)
            length_factor = min(1.0, segment.token_count / 200)
            
            # Calculate final relevance score
            relevance = (
                (query_score + expansion_score) * type_bonus +
                citation_bonus + concept_bonus + position_bonus
            ) * length_factor
            
            segment.relevance_score = relevance
        
        return segments
    
    def _optimize_for_relevance(self, segments: List[ContextSegment]) -> List[ContextSegment]:
        """Optimize for maximum relevance within token limit."""
        # Sort by relevance score descending
        sorted_segments = sorted(segments, key=lambda x: x.relevance_score, reverse=True)
        
        selected = []
        total_tokens = 0
        
        for segment in sorted_segments:
            if total_tokens + segment.token_count <= self.max_tokens:
                selected.append(segment)
                total_tokens += segment.token_count
            
            if total_tokens >= self.min_tokens and len(selected) >= 3:
                break
        
        return selected
    
    def _optimize_for_coverage(
        self,
        segments: List[ContextSegment],
        expanded_query: ExpandedQuery
    ) -> List[ContextSegment]:
        """Optimize for maximum query term coverage."""
        selected = []
        total_tokens = 0
        covered_terms = set()
        all_query_terms = set(expanded_query.processed_query.key_terms)
        
        # Add expansion terms
        for exp_term in expanded_query.expanded_terms:
            all_query_terms.add(exp_term.term)
        
        # Greedy selection for coverage
        remaining_segments = sorted(segments, key=lambda x: x.relevance_score, reverse=True)
        
        while remaining_segments and total_tokens < self.max_tokens:
            best_segment = None
            best_new_coverage = 0
            
            for segment in remaining_segments:
                if total_tokens + segment.token_count > self.max_tokens:
                    continue
                
                # Calculate new terms this segment would cover
                segment_terms = self._extract_terms_from_segment(segment, all_query_terms)
                new_terms = segment_terms - covered_terms
                new_coverage = len(new_terms)
                
                # Tie-break with relevance score
                if new_coverage > best_new_coverage or (new_coverage == best_new_coverage and 
                    (best_segment is None or segment.relevance_score > best_segment.relevance_score)):
                    best_segment = segment
                    best_new_coverage = new_coverage
            
            if best_segment is None:
                break
            
            selected.append(best_segment)
            total_tokens += best_segment.token_count
            remaining_segments.remove(best_segment)
            
            # Update covered terms
            segment_terms = self._extract_terms_from_segment(best_segment, all_query_terms)
            covered_terms.update(segment_terms)
        
        return selected
    
    def _optimize_for_diversity(self, segments: List[ContextSegment]) -> List[ContextSegment]:
        """Optimize for maximum type diversity."""
        selected = []
        total_tokens = 0
        type_counts = Counter()
        
        # Sort by relevance first
        sorted_segments = sorted(segments, key=lambda x: x.relevance_score, reverse=True)
        
        for segment in sorted_segments:
            if total_tokens + segment.token_count > self.max_tokens:
                continue
            
            # Prefer segments of types we haven't seen much
            type_penalty = type_counts[segment.segment_type] * 0.1
            effective_score = segment.relevance_score - type_penalty
            
            if effective_score > 0.1:  # Minimum threshold
                selected.append(segment)
                total_tokens += segment.token_count
                type_counts[segment.segment_type] += 1
            
            if total_tokens >= self.min_tokens and len(type_counts) >= 3:
                break
        
        return selected
    
    def _optimize_balanced(
        self,
        segments: List[ContextSegment],
        expanded_query: ExpandedQuery
    ) -> List[ContextSegment]:
        """Balanced optimization considering relevance, coverage, and diversity."""
        # Start with high-relevance segments
        high_relevance = [s for s in segments if s.relevance_score > 1.0]
        medium_relevance = [s for s in segments if 0.5 <= s.relevance_score <= 1.0]
        
        selected = []
        total_tokens = 0
        type_counts = Counter()
        covered_terms = set()
        
        all_query_terms = set(expanded_query.processed_query.key_terms)
        for exp_term in expanded_query.expanded_terms:
            all_query_terms.add(exp_term.term)
        
        # Phase 1: Add highest relevance segments with diversity constraint
        candidates = sorted(high_relevance, key=lambda x: x.relevance_score, reverse=True)
        
        for segment in candidates:
            if total_tokens + segment.token_count > self.max_tokens * 0.7:  # Reserve 30% for coverage
                continue
            
            # Check type diversity
            if type_counts[segment.segment_type] >= 2:
                continue
            
            selected.append(segment)
            total_tokens += segment.token_count
            type_counts[segment.segment_type] += 1
            
            segment_terms = self._extract_terms_from_segment(segment, all_query_terms)
            covered_terms.update(segment_terms)
        
        # Phase 2: Fill remaining space with coverage-optimized segments
        remaining_candidates = [s for s in medium_relevance + high_relevance if s not in selected]
        
        while remaining_candidates and total_tokens < self.max_tokens:
            best_segment = None
            best_score = 0
            
            for segment in remaining_candidates:
                if total_tokens + segment.token_count > self.max_tokens:
                    continue
                
                # Calculate composite score
                segment_terms = self._extract_terms_from_segment(segment, all_query_terms)
                new_terms = segment_terms - covered_terms
                coverage_bonus = len(new_terms) * 0.3
                
                diversity_bonus = 0.2 if type_counts[segment.segment_type] == 0 else 0
                
                composite_score = segment.relevance_score + coverage_bonus + diversity_bonus
                
                if composite_score > best_score:
                    best_segment = segment
                    best_score = composite_score
            
            if best_segment is None:
                break
            
            selected.append(best_segment)
            total_tokens += best_segment.token_count
            remaining_candidates.remove(best_segment)
            
            segment_terms = self._extract_terms_from_segment(best_segment, all_query_terms)
            covered_terms.update(segment_terms)
        
        return selected
    
    def _extract_terms_from_segment(self, segment: ContextSegment, all_terms: Set[str]) -> Set[str]:
        """Extract matching terms from a segment."""
        text_lower = segment.text.lower()
        found_terms = set()
        
        for term in all_terms:
            if re.search(rf'\b{re.escape(term.lower())}\b', text_lower):
                found_terms.add(term)
        
        return found_terms
    
    def _calculate_optimization_metrics(
        self,
        segments: List[ContextSegment],
        expanded_query: ExpandedQuery
    ) -> Dict[str, Any]:
        """Calculate metrics for optimization quality."""
        if not segments:
            return {
                'coverage_score': 0.0,
                'diversity_score': 0.0,
                'citation_density': 0.0,
                'concept_coverage': set(),
                'query_coverage': 0.0
            }
        
        # Query coverage
        all_query_terms = set(expanded_query.processed_query.key_terms)
        for exp_term in expanded_query.expanded_terms:
            all_query_terms.add(exp_term.term)
        
        covered_terms = set()
        for segment in segments:
            segment_terms = self._extract_terms_from_segment(segment, all_query_terms)
            covered_terms.update(segment_terms)
        
        query_coverage = len(covered_terms) / len(all_query_terms) if all_query_terms else 0.0
        
        # Type diversity
        types_present = set(segment.segment_type for segment in segments)
        diversity_score = len(types_present) / len(ContextType)
        
        # Citation density
        citation_segments = sum(1 for segment in segments if segment.contains_citations)
        citation_density = citation_segments / len(segments)
        
        # Concept coverage
        all_concepts = set()
        for segment in segments:
            all_concepts.update(segment.legal_concepts)
        
        # Coverage score (weighted by relevance)
        total_relevance = sum(segment.relevance_score for segment in segments)
        avg_relevance = total_relevance / len(segments)
        coverage_score = query_coverage * avg_relevance
        
        return {
            'coverage_score': coverage_score,
            'diversity_score': diversity_score,
            'citation_density': citation_density,
            'concept_coverage': all_concepts,
            'query_coverage': query_coverage
        }

def test_context_optimizer():
    """Test the context optimizer."""
    from .query_processor import LegalQueryProcessor
    from .query_expansion import LegalQueryExpander
    
    processor = LegalQueryProcessor()
    expander = LegalQueryExpander()
    optimizer = ContextOptimizer(max_tokens=2000)
    
    # Mock retrieved documents
    mock_documents = [
        {
            'content': '''Due process is a fundamental constitutional principle that requires fair treatment through the normal judicial system. The Supreme Court held in Mathews v. Eldridge, 424 U.S. 319 (1976), that due process analysis requires balancing three factors: the private interest affected, the risk of erroneous deprivation, and the government's interest.
            
            Procedural due process ensures that individuals receive notice and an opportunity to be heard before the government deprives them of life, liberty, or property. This includes the right to a fair hearing before an impartial tribunal.
            
            Substantive due process protects certain fundamental rights from government interference, regardless of the fairness of the procedures used. These rights include privacy, marriage, and reproductive autonomy.''',
            'metadata': {'filename': 'constitutional_law.txt', 'category': 'constitutional'}
        },
        {
            'content': '''Summary judgment is appropriate when there is no genuine issue of material fact and the moving party is entitled to judgment as a matter of law. Fed. R. Civ. P. 56. The court must view the evidence in the light most favorable to the non-moving party.
            
            The burden of proof varies depending on whether the moving party bears the burden of proof at trial. If the moving party bears the burden, they must present evidence sufficient to support a finding in their favor on all elements of their claim.
            
            Expert testimony may be considered on summary judgment motions, but only if it would be admissible at trial under the Federal Rules of Evidence.''',
            'metadata': {'filename': 'civil_procedure.txt', 'category': 'procedure'}
        }
    ]
    
    test_query = "due process constitutional rights summary judgment"
    
    print("🚀 Testing Context Optimizer...")
    print("=" * 50)
    
    # Process and expand query
    processed = processor.process_query(test_query)
    expanded = expander.expand_query(processed)
    
    print(f"Original Query: {test_query}")
    print(f"Expanded Terms: {len(expanded.expanded_terms)}")
    
    # Test different optimization strategies
    strategies = ["relevance", "coverage", "diversity", "balanced"]
    
    for strategy in strategies:
        print(f"\n--- {strategy.upper()} Strategy ---")
        
        optimized = optimizer.optimize_context(mock_documents, expanded, strategy)
        
        print(f"Segments: {len(optimized.segments)}")
        print(f"Total Tokens: {optimized.total_tokens}")
        print(f"Coverage Score: {optimized.coverage_score:.3f}")
        print(f"Diversity Score: {optimized.diversity_score:.3f}")
        print(f"Citation Density: {optimized.citation_density:.3f}")
        print(f"Query Coverage: {optimized.query_coverage:.3f}")
        print(f"Concept Coverage: {len(optimized.concept_coverage)} concepts")
        
        # Show segment types
        type_counts = Counter(seg.segment_type for seg in optimized.segments)
        print(f"Segment Types: {dict(type_counts)}")
    
    print("\n✅ Context Optimizer test completed!")

if __name__ == "__main__":
    test_context_optimizer()
