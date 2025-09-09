#!/usr/bin/env python3
"""
Query Router for Tiered Legal Document Retrieval

Routes queries to appropriate tiers based on query characteristics:
- Tier 1: Supreme Court, Circuit Courts, High-value precedents
- Tier 2: District Courts, State Courts, Standard cases
"""

import logging
import re
from typing import List, Dict, Any, Optional, Set
from enum import Enum
from dataclasses import dataclass
import spacy

logger = logging.getLogger(__name__)

# Try to load spacy model, fall back to basic routing if not available
try:
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except OSError:
    logger.warning("SpaCy model not found. Using basic routing.")
    HAS_SPACY = False
    nlp = None

class QueryType(Enum):
    """Query type classification."""
    CONSTITUTIONAL = "constitutional"
    PRECEDENT = "precedent"
    CIRCUIT_SPLIT = "circuit_split"
    SUPREME_COURT = "supreme_court"
    APPELLATE = "appellate"
    DISTRICT = "district"
    STATE = "state"
    GENERAL = "general"
    SPECIALIZED = "specialized"

@dataclass
class RoutingDecision:
    """Query routing decision."""
    primary_tier: str  # 'tier_1' or 'tier_2'
    secondary_tier: Optional[str]  # Optional fallback tier
    query_type: QueryType
    confidence: float  # 0.0 to 1.0
    reasoning: str
    suggested_weights: Dict[str, float]  # Weight distribution across tiers

class QueryRouter:
    """Intelligent query router for tiered legal document retrieval."""
    
    def __init__(self):
        """Initialize query router with legal patterns and classifiers."""
        
        # High-value court indicators (Tier 1)
        self.tier_1_indicators = {
            'courts': {
                'supreme court', 'scotus', 'u.s. supreme court',
                'circuit court', 'court of appeals', 'appellate court',
                'federal circuit', 'first circuit', 'second circuit',
                'third circuit', 'fourth circuit', 'fifth circuit',
                'sixth circuit', 'seventh circuit', 'eighth circuit',
                'ninth circuit', 'tenth circuit', 'eleventh circuit',
                'd.c. circuit', 'dc circuit'
            },
            'constitutional': {
                'constitutional', 'constitution', 'first amendment',
                'second amendment', 'fourth amendment', 'fifth amendment',
                'sixth amendment', 'eighth amendment', 'fourteenth amendment',
                'due process', 'equal protection', 'commerce clause',
                'supremacy clause', 'bill of rights'
            },
            'precedent': {
                'precedent', 'landmark', 'overrule', 'overturn',
                'en banc', 'cert granted', 'certiorari', 'writ of certiorari',
                'circuit split', 'split of authority', 'conflict',
                'binding precedent', 'stare decisis'
            },
            'legal_standards': {
                'strict scrutiny', 'intermediate scrutiny', 'rational basis',
                'compelling interest', 'narrowly tailored', 'substantial burden',
                'undue burden', 'fundamental right'
            }
        }
        
        # Standard court indicators (Tier 2)
        self.tier_2_indicators = {
            'courts': {
                'district court', 'bankruptcy court', 'magistrate',
                'state court', 'superior court', 'county court',
                'municipal court', 'family court', 'probate court',
                'trial court', 'lower court'
            },
            'procedural': {
                'motion to dismiss', 'summary judgment', 'discovery',
                'deposition', 'interrogatories', 'settlement',
                'plea bargain', 'sentencing', 'damages',
                'injunctive relief', 'temporary restraining order'
            },
            'routine_matters': {
                'contract dispute', 'tort claim', 'negligence',
                'personal injury', 'property dispute', 'employment',
                'insurance claim', 'debt collection', 'foreclosure'
            }
        }
        
        # Query complexity indicators
        self.complexity_patterns = {
            'high': [
                r'constitutional\s+challenge',
                r'circuit\s+split',
                r'supreme\s+court',
                r'en\s+banc',
                r'certiorari',
                r'landmark\s+case',
                r'precedent\s+setting',
                r'first\s+impression'
            ],
            'medium': [
                r'appellate\s+court',
                r'court\s+of\s+appeals',
                r'federal\s+question',
                r'class\s+action',
                r'injunctive\s+relief'
            ],
            'low': [
                r'motion\s+to\s+dismiss',
                r'summary\s+judgment',
                r'settlement\s+agreement',
                r'discovery\s+dispute'
            ]
        }
        
    def route_query(self, query: str, metadata: Optional[Dict[str, Any]] = None) -> RoutingDecision:
        """
        Route query to appropriate tier(s).
        
        Args:
            query: The search query
            metadata: Optional metadata for routing hints
            
        Returns:
            RoutingDecision with tier routing and reasoning
        """
        
        query_lower = query.lower()
        
        # Calculate tier scores
        tier_1_score = self._calculate_tier_score(query_lower, self.tier_1_indicators)
        tier_2_score = self._calculate_tier_score(query_lower, self.tier_2_indicators)
        
        # Analyze query complexity
        complexity = self._analyze_query_complexity(query_lower)
        
        # Determine query type
        query_type = self._classify_query_type(query_lower)
        
        # Apply spaCy analysis if available
        if HAS_SPACY and nlp:
            spacy_boost = self._spacy_analysis(query)
            tier_1_score += spacy_boost
        
        # Apply metadata hints if provided
        if metadata:
            metadata_boost = self._apply_metadata_hints(metadata)
            if metadata_boost > 0:
                tier_1_score += metadata_boost
            else:
                tier_2_score += abs(metadata_boost)
        
        # Determine primary tier
        if tier_1_score > tier_2_score:
            primary_tier = 'tier_1'
            secondary_tier = 'tier_2' if tier_2_score > 0.3 else None
            confidence = min(tier_1_score / (tier_1_score + tier_2_score + 0.01), 0.95)
        else:
            primary_tier = 'tier_2'
            secondary_tier = 'tier_1' if tier_1_score > 0.3 else None
            confidence = min(tier_2_score / (tier_1_score + tier_2_score + 0.01), 0.95)
        
        # Calculate suggested weights
        total_score = tier_1_score + tier_2_score + 0.01
        suggested_weights = {
            'tier_1': tier_1_score / total_score,
            'tier_2': tier_2_score / total_score
        }
        
        # Generate reasoning
        reasoning = self._generate_reasoning(
            query_type, complexity, tier_1_score, tier_2_score, primary_tier
        )
        
        return RoutingDecision(
            primary_tier=primary_tier,
            secondary_tier=secondary_tier,
            query_type=query_type,
            confidence=confidence,
            reasoning=reasoning,
            suggested_weights=suggested_weights
        )
    
    def _calculate_tier_score(self, query: str, indicators: Dict[str, Set[str]]) -> float:
        """Calculate tier score based on indicator presence."""
        total_score = 0.0
        total_categories = 0
        
        for category, terms in indicators.items():
            category_score = 0.0
            category_weight = self._get_category_weight(category)
            
            for term in terms:
                if term in query:
                    # Boost score for exact matches
                    category_score += 1.0
                elif any(word in query for word in term.split()):
                    # Partial score for partial matches
                    category_score += 0.5
            
            # Normalize by category size and apply weight
            if terms:
                normalized_score = min(category_score / len(terms), 1.0)
                total_score += normalized_score * category_weight
                total_categories += 1
        
        # Average across categories
        return total_score / max(total_categories, 1)
    
    def _get_category_weight(self, category: str) -> float:
        """Get weight for different indicator categories."""
        weights = {
            'courts': 2.0,
            'constitutional': 2.5,
            'precedent': 2.0,
            'legal_standards': 1.5,
            'procedural': 1.0,
            'routine_matters': 0.8
        }
        return weights.get(category, 1.0)
    
    def _analyze_query_complexity(self, query: str) -> str:
        """Analyze query complexity based on patterns."""
        
        for complexity_level, patterns in self.complexity_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE):
                    return complexity_level
        
        # Default complexity based on query length and structure
        word_count = len(query.split())
        if word_count > 10 or any(term in query for term in ['constitutional', 'circuit', 'supreme']):
            return 'high'
        elif word_count > 5:
            return 'medium'
        else:
            return 'low'
    
    def _classify_query_type(self, query: str) -> QueryType:
        """Classify query type based on content."""
        
        # Constitutional law
        if any(term in query for term in ['constitutional', 'amendment', 'due process', 'equal protection']):
            return QueryType.CONSTITUTIONAL
        
        # Supreme Court specific
        if any(term in query for term in ['supreme court', 'scotus', 'certiorari']):
            return QueryType.SUPREME_COURT
        
        # Circuit split
        if any(term in query for term in ['circuit split', 'split of authority', 'conflict']):
            return QueryType.CIRCUIT_SPLIT
        
        # Precedent
        if any(term in query for term in ['precedent', 'landmark', 'overrule', 'stare decisis']):
            return QueryType.PRECEDENT
        
        # Appellate
        if any(term in query for term in ['appellate', 'court of appeals', 'circuit court']):
            return QueryType.APPELLATE
        
        # District
        if any(term in query for term in ['district court', 'trial court', 'motion', 'discovery']):
            return QueryType.DISTRICT
        
        # State
        if any(term in query for term in ['state court', 'state law', 'superior court']):
            return QueryType.STATE
        
        # Specialized
        if any(term in query for term in ['patent', 'trademark', 'copyright', 'tax', 'admiralty']):
            return QueryType.SPECIALIZED
        
        return QueryType.GENERAL
    
    def _spacy_analysis(self, query: str) -> float:
        """Use spaCy for advanced query analysis."""
        try:
            doc = nlp(query)
            boost = 0.0
            
            # Look for legal entities and concepts
            for ent in doc.ents:
                if ent.label_ in ['ORG', 'GPE', 'LAW']:
                    if any(term in ent.text.lower() for term in ['supreme', 'circuit', 'constitutional']):
                        boost += 0.2
            
            # Analyze dependency patterns for legal complexity
            has_complex_legal_structure = False
            for token in doc:
                if token.pos_ == 'NOUN' and token.dep_ in ['nsubj', 'dobj']:
                    if token.text.lower() in ['court', 'amendment', 'constitution', 'precedent']:
                        has_complex_legal_structure = True
                        break
            
            if has_complex_legal_structure:
                boost += 0.1
            
            return boost
            
        except Exception as e:
            logger.warning(f"SpaCy analysis failed: {e}")
            return 0.0
    
    def _apply_metadata_hints(self, metadata: Dict[str, Any]) -> float:
        """Apply routing hints from metadata."""
        boost = 0.0
        
        # Court level hints
        court = metadata.get('court', '').lower()
        if any(term in court for term in ['supreme', 'circuit', 'appellate']):
            boost += 0.3
        elif any(term in court for term in ['district', 'trial', 'municipal']):
            boost -= 0.3
        
        # Date hints (older cases more likely to be precedential)
        date = metadata.get('date')
        if date:
            try:
                year = int(str(date)[:4])
                if year < 1980:  # Older cases more likely precedential
                    boost += 0.1
                elif year > 2020:  # Very recent cases less likely precedential
                    boost -= 0.1
            except (ValueError, TypeError):
                pass
        
        # Document type hints
        doc_type = metadata.get('document_type', '').lower()
        if 'opinion' in doc_type or 'decision' in doc_type:
            boost += 0.1
        
        return boost
    
    def _generate_reasoning(
        self,
        query_type: QueryType,
        complexity: str,
        tier_1_score: float,
        tier_2_score: float,
        primary_tier: str
    ) -> str:
        """Generate human-readable reasoning for routing decision."""
        
        reasons = []
        
        # Query type reasoning
        if query_type in [QueryType.CONSTITUTIONAL, QueryType.SUPREME_COURT, QueryType.PRECEDENT]:
            reasons.append(f"Query type ({query_type.value}) suggests high-value precedential content")
        elif query_type in [QueryType.DISTRICT, QueryType.STATE]:
            reasons.append(f"Query type ({query_type.value}) suggests routine court proceedings")
        
        # Complexity reasoning
        if complexity == 'high':
            reasons.append("High complexity query suggests appellate-level analysis")
        elif complexity == 'low':
            reasons.append("Simple query suggests trial court level content")
        
        # Score reasoning
        if tier_1_score > 0.5:
            reasons.append(f"Strong Tier 1 indicators (score: {tier_1_score:.2f})")
        if tier_2_score > 0.5:
            reasons.append(f"Strong Tier 2 indicators (score: {tier_2_score:.2f})")
        
        # Primary tier reasoning
        if primary_tier == 'tier_1':
            reasons.append("Routed to Tier 1 for precedential and appellate content")
        else:
            reasons.append("Routed to Tier 2 for trial court and routine content")
        
        return "; ".join(reasons) if reasons else "General routing based on query characteristics"

def test_query_router():
    """Test the query router with sample queries."""
    router = QueryRouter()
    
    test_queries = [
        "Supreme Court constitutional challenge First Amendment",
        "motion to dismiss summary judgment discovery",
        "circuit split commerce clause precedent",
        "district court contract breach damages",
        "employment discrimination workplace harassment",
        "patent infringement claim federal circuit"
    ]
    
    print("🧭 QUERY ROUTER TEST RESULTS")
    print("=" * 60)
    
    for query in test_queries:
        decision = router.route_query(query)
        print(f"\nQuery: '{query}'")
        print(f"Primary Tier: {decision.primary_tier}")
        print(f"Query Type: {decision.query_type.value}")
        print(f"Confidence: {decision.confidence:.2f}")
        print(f"Weights: T1={decision.suggested_weights['tier_1']:.2f}, T2={decision.suggested_weights['tier_2']:.2f}")
        print(f"Reasoning: {decision.reasoning}")

if __name__ == "__main__":
    test_query_router()
