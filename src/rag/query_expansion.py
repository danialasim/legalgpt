#!/usr/bin/env python3
"""
Legal Query Expansion Module

Expands legal queries with related terminology, synonyms, and legal concepts
to improve retrieval recall and precision in legal document search.
"""

import logging
from typing import List, Dict, Any, Set, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import re

from .query_processor import QueryType, ProcessedQuery

logger = logging.getLogger(__name__)

class ExpansionType(Enum):
    """Types of query expansion."""
    SYNONYM = "synonym"
    RELATED_CONCEPT = "related_concept"
    LEGAL_DOCTRINE = "legal_doctrine"
    PROCEDURAL_TERM = "procedural_term"
    CITATION_CONTEXT = "citation_context"
    JURISDICTIONAL = "jurisdictional"

@dataclass
class ExpansionTerm:
    """Expanded query term with metadata."""
    term: str
    expansion_type: ExpansionType
    weight: float
    confidence: float
    source: str

@dataclass
class ExpandedQuery:
    """Query with expanded terms and weights."""
    original_query: str
    processed_query: ProcessedQuery
    expanded_terms: List[ExpansionTerm]
    primary_query: str
    alternative_queries: List[str]
    boost_terms: Dict[str, float]
    total_confidence: float

class LegalQueryExpander:
    """Advanced legal query expansion system."""
    
    def __init__(self):
        """Initialize the legal query expander."""
        self.legal_synonyms = self._build_legal_synonyms()
        self.legal_concepts = self._build_legal_concept_map()
        self.procedural_terms = self._build_procedural_terms()
        self.doctrinal_expansions = self._build_doctrinal_expansions()
        self.jurisdictional_terms = self._build_jurisdictional_terms()
        
    def _build_legal_synonyms(self) -> Dict[str, List[Tuple[str, float]]]:
        """Build legal synonym mappings with weights."""
        return {
            # Constitutional law synonyms
            'due_process': [
                ('procedural_due_process', 0.9),
                ('substantive_due_process', 0.9),
                ('fundamental_fairness', 0.7),
                ('constitutional_protection', 0.6)
            ],
            'equal_protection': [
                ('equal_treatment', 0.8),
                ('discrimination', 0.7),
                ('fourteenth_amendment', 0.8),
                ('civil_rights', 0.6)
            ],
            'first_amendment': [
                ('free_speech', 0.9),
                ('freedom_of_expression', 0.9),
                ('freedom_of_religion', 0.8),
                ('establishment_clause', 0.7),
                ('free_exercise', 0.7)
            ],
            
            # Contract law synonyms
            'contract': [
                ('agreement', 0.9),
                ('covenant', 0.7),
                ('promise', 0.6),
                ('bargain', 0.6),
                ('understanding', 0.5)
            ],
            'breach': [
                ('violation', 0.9),
                ('default', 0.8),
                ('non_performance', 0.8),
                ('failure_to_perform', 0.7)
            ],
            'consideration': [
                ('bargained_for_exchange', 0.8),
                ('legal_detriment', 0.7),
                ('quid_pro_quo', 0.6)
            ],
            
            # Tort law synonyms
            'negligence': [
                ('carelessness', 0.8),
                ('breach_of_duty', 0.8),
                ('unreasonable_conduct', 0.7),
                ('standard_of_care', 0.7)
            ],
            'damages': [
                ('compensation', 0.9),
                ('remedy', 0.8),
                ('relief', 0.7),
                ('restitution', 0.6),
                ('recovery', 0.6)
            ],
            
            # Criminal law synonyms
            'criminal': [
                ('penal', 0.8),
                ('offense', 0.8),
                ('crime', 0.9),
                ('violation', 0.6)
            ],
            'defendant': [
                ('accused', 0.9),
                ('perpetrator', 0.7),
                ('suspect', 0.6)
            ],
            
            # Procedural synonyms
            'motion': [
                ('petition', 0.7),
                ('application', 0.6),
                ('request', 0.5)
            ],
            'summary_judgment': [
                ('judgment_as_matter_of_law', 0.8),
                ('no_genuine_issue', 0.7),
                ('undisputed_facts', 0.6)
            ]
        }
    
    def _build_legal_concept_map(self) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
        """Build legal concept relationship mappings."""
        return {
            QueryType.CONSTITUTIONAL.value: {
                'due_process': [
                    ('notice', 0.8),
                    ('hearing', 0.8),
                    ('fundamental_rights', 0.7),
                    ('liberty_interest', 0.7),
                    ('property_interest', 0.6)
                ],
                'equal_protection': [
                    ('strict_scrutiny', 0.9),
                    ('intermediate_scrutiny', 0.8),
                    ('rational_basis', 0.8),
                    ('suspect_classification', 0.7),
                    ('protected_class', 0.7)
                ],
                'first_amendment': [
                    ('prior_restraint', 0.8),
                    ('content_neutral', 0.7),
                    ('public_forum', 0.7),
                    ('compelling_interest', 0.6),
                    ('least_restrictive_means', 0.6)
                ]
            },
            
            QueryType.CONTRACTUAL.value: {
                'formation': [
                    ('offer', 0.9),
                    ('acceptance', 0.9),
                    ('consideration', 0.9),
                    ('mutual_assent', 0.8),
                    ('meeting_of_minds', 0.7)
                ],
                'performance': [
                    ('substantial_performance', 0.8),
                    ('material_breach', 0.8),
                    ('anticipatory_repudiation', 0.7),
                    ('impossibility', 0.6),
                    ('frustration_of_purpose', 0.6)
                ],
                'remedies': [
                    ('expectation_damages', 0.8),
                    ('reliance_damages', 0.7),
                    ('restitution', 0.7),
                    ('specific_performance', 0.8),
                    ('injunctive_relief', 0.6)
                ]
            },
            
            QueryType.CRIMINAL.value: {
                'constitutional_rights': [
                    ('miranda_rights', 0.8),
                    ('sixth_amendment', 0.8),
                    ('fourth_amendment', 0.8),
                    ('search_and_seizure', 0.7),
                    ('confrontation_clause', 0.7)
                ],
                'procedure': [
                    ('arraignment', 0.7),
                    ('grand_jury', 0.7),
                    ('plea_bargain', 0.7),
                    ('sentencing', 0.6),
                    ('appeals', 0.6)
                ]
            }
        }
    
    def _build_procedural_terms(self) -> Dict[str, List[Tuple[str, float]]]:
        """Build procedural term expansions."""
        return {
            'motion_to_dismiss': [
                ('12b6_motion', 0.9),
                ('failure_to_state_claim', 0.8),
                ('pleading_standard', 0.7),
                ('plausibility', 0.6)
            ],
            'summary_judgment': [
                ('rule_56', 0.8),
                ('genuine_issue_material_fact', 0.9),
                ('burden_of_proof', 0.7),
                ('affidavits', 0.6)
            ],
            'discovery': [
                ('interrogatories', 0.8),
                ('depositions', 0.8),
                ('document_production', 0.8),
                ('expert_witnesses', 0.6)
            ],
            'appeal': [
                ('appellate_review', 0.9),
                ('standard_of_review', 0.8),
                ('abuse_of_discretion', 0.7),
                ('de_novo', 0.7),
                ('clearly_erroneous', 0.6)
            ]
        }
    
    def _build_doctrinal_expansions(self) -> Dict[str, List[Tuple[str, float]]]:
        """Build legal doctrine expansions."""
        return {
            'strict_scrutiny': [
                ('compelling_government_interest', 0.9),
                ('narrowly_tailored', 0.9),
                ('least_restrictive_means', 0.8),
                ('fundamental_rights', 0.8)
            ],
            'rational_basis': [
                ('legitimate_government_interest', 0.8),
                ('rationally_related', 0.8),
                ('reasonable_classification', 0.7)
            ],
            'proximate_cause': [
                ('foreseeability', 0.8),
                ('but_for_causation', 0.7),
                ('intervening_cause', 0.7),
                ('scope_of_liability', 0.6)
            ],
            'res_ipsa_loquitur': [
                ('thing_speaks_for_itself', 0.9),
                ('exclusive_control', 0.8),
                ('ordinarily_occurs', 0.7),
                ('negligence_inference', 0.7)
            ]
        }
    
    def _build_jurisdictional_terms(self) -> Dict[str, List[Tuple[str, float]]]:
        """Build jurisdictional term expansions."""
        return {
            'federal_court': [
                ('district_court', 0.8),
                ('circuit_court', 0.8),
                ('court_of_appeals', 0.8),
                ('supreme_court', 0.7)
            ],
            'state_court': [
                ('trial_court', 0.7),
                ('appellate_court', 0.7),
                ('supreme_court_state', 0.6)
            ],
            'jurisdiction': [
                ('personal_jurisdiction', 0.8),
                ('subject_matter_jurisdiction', 0.8),
                ('venue', 0.6),
                ('forum_selection', 0.5)
            ]
        }
    
    def expand_query(self, processed_query: ProcessedQuery) -> ExpandedQuery:
        """
        Expand a processed legal query with related terms.
        
        Args:
            processed_query: ProcessedQuery from legal query processor
            
        Returns:
            ExpandedQuery with expansion terms and alternatives
        """
        logger.info(f"Expanding query: {processed_query.original_query[:50]}...")
        
        expanded_terms = []
        
        # 1. Expand key terms with synonyms
        synonym_terms = self._expand_with_synonyms(processed_query.key_terms)
        expanded_terms.extend(synonym_terms)
        
        # 2. Add concept-related terms
        concept_terms = self._expand_with_concepts(
            processed_query.key_terms, 
            processed_query.query_type
        )
        expanded_terms.extend(concept_terms)
        
        # 3. Add procedural terms if relevant
        procedural_terms = self._expand_with_procedural_terms(processed_query.normalized_query)
        expanded_terms.extend(procedural_terms)
        
        # 4. Add doctrinal expansions
        doctrinal_terms = self._expand_with_doctrines(processed_query.key_terms)
        expanded_terms.extend(doctrinal_terms)
        
        # 5. Add citation context if citations present
        citation_terms = self._expand_with_citation_context(processed_query.extracted_citations)
        expanded_terms.extend(citation_terms)
        
        # 6. Add jurisdictional terms
        jurisdictional_terms = self._expand_with_jurisdictional_terms(
            processed_query.normalized_query
        )
        expanded_terms.extend(jurisdictional_terms)
        
        # 7. Generate alternative query formulations
        alternative_queries = self._generate_alternative_queries(
            processed_query, expanded_terms
        )
        
        # 8. Create boost terms dictionary
        boost_terms = self._create_boost_terms(expanded_terms)
        
        # 9. Generate primary expanded query
        primary_query = self._generate_primary_query(processed_query, expanded_terms)
        
        # 10. Calculate total confidence
        total_confidence = self._calculate_expansion_confidence(
            processed_query, expanded_terms
        )
        
        return ExpandedQuery(
            original_query=processed_query.original_query,
            processed_query=processed_query,
            expanded_terms=expanded_terms,
            primary_query=primary_query,
            alternative_queries=alternative_queries,
            boost_terms=boost_terms,
            total_confidence=total_confidence
        )
    
    def _expand_with_synonyms(self, key_terms: List[str]) -> List[ExpansionTerm]:
        """Expand terms with legal synonyms."""
        expansions = []
        
        for term in key_terms:
            if term in self.legal_synonyms:
                for synonym, weight in self.legal_synonyms[term]:
                    expansions.append(ExpansionTerm(
                        term=synonym,
                        expansion_type=ExpansionType.SYNONYM,
                        weight=weight,
                        confidence=0.8,
                        source=f"synonym_of_{term}"
                    ))
        
        return expansions
    
    def _expand_with_concepts(self, key_terms: List[str], query_type: QueryType) -> List[ExpansionTerm]:
        """Expand with related legal concepts."""
        expansions = []
        
        if query_type.value in self.legal_concepts:
            concept_map = self.legal_concepts[query_type.value]
            
            for term in key_terms:
                if term in concept_map:
                    for related_term, weight in concept_map[term]:
                        expansions.append(ExpansionTerm(
                            term=related_term,
                            expansion_type=ExpansionType.RELATED_CONCEPT,
                            weight=weight,
                            confidence=0.7,
                            source=f"concept_related_to_{term}"
                        ))
        
        return expansions
    
    def _expand_with_procedural_terms(self, query: str) -> List[ExpansionTerm]:
        """Expand with procedural terms."""
        expansions = []
        
        for proc_term, related_terms in self.procedural_terms.items():
            if proc_term.replace('_', ' ') in query.lower():
                for related_term, weight in related_terms:
                    expansions.append(ExpansionTerm(
                        term=related_term,
                        expansion_type=ExpansionType.PROCEDURAL_TERM,
                        weight=weight,
                        confidence=0.8,
                        source=f"procedural_expansion_of_{proc_term}"
                    ))
        
        return expansions
    
    def _expand_with_doctrines(self, key_terms: List[str]) -> List[ExpansionTerm]:
        """Expand with legal doctrines."""
        expansions = []
        
        for term in key_terms:
            if term in self.doctrinal_expansions:
                for doctrine_term, weight in self.doctrinal_expansions[term]:
                    expansions.append(ExpansionTerm(
                        term=doctrine_term,
                        expansion_type=ExpansionType.LEGAL_DOCTRINE,
                        weight=weight,
                        confidence=0.9,
                        source=f"doctrinal_expansion_of_{term}"
                    ))
        
        return expansions
    
    def _expand_with_citation_context(self, citations: List[str]) -> List[ExpansionTerm]:
        """Expand based on citation context."""
        expansions = []
        
        for citation in citations:
            if isinstance(citation, dict):
                citation_type = citation.get('type', '')
                
                if citation_type == 'us_reports':
                    expansions.extend([
                        ExpansionTerm('supreme_court', ExpansionType.CITATION_CONTEXT, 0.9, 0.9, 'us_reports_citation'),
                        ExpansionTerm('constitutional_law', ExpansionType.CITATION_CONTEXT, 0.7, 0.8, 'us_reports_citation')
                    ])
                elif citation_type.startswith('federal'):
                    expansions.extend([
                        ExpansionTerm('federal_court', ExpansionType.CITATION_CONTEXT, 0.8, 0.8, 'federal_citation'),
                        ExpansionTerm('appellate_court', ExpansionType.CITATION_CONTEXT, 0.6, 0.7, 'federal_citation')
                    ])
        
        return expansions
    
    def _expand_with_jurisdictional_terms(self, query: str) -> List[ExpansionTerm]:
        """Expand with jurisdictional terms."""
        expansions = []
        
        for juris_term, related_terms in self.jurisdictional_terms.items():
            if juris_term.replace('_', ' ') in query.lower():
                for related_term, weight in related_terms:
                    expansions.append(ExpansionTerm(
                        term=related_term,
                        expansion_type=ExpansionType.JURISDICTIONAL,
                        weight=weight,
                        confidence=0.7,
                        source=f"jurisdictional_expansion_of_{juris_term}"
                    ))
        
        return expansions
    
    def _generate_alternative_queries(
        self, 
        processed_query: ProcessedQuery, 
        expanded_terms: List[ExpansionTerm]
    ) -> List[str]:
        """Generate alternative query formulations."""
        alternatives = []
        
        # Get high-weight expansion terms
        high_weight_terms = [
            term for term in expanded_terms 
            if term.weight > 0.7 and term.expansion_type in [
                ExpansionType.SYNONYM, ExpansionType.RELATED_CONCEPT
            ]
        ]
        
        # Create alternative using synonyms
        if high_weight_terms:
            synonym_terms = [term.term for term in high_weight_terms[:3]]
            alt_query = f"{processed_query.normalized_query} {' '.join(synonym_terms)}"
            alternatives.append(alt_query)
        
        # Create concept-focused alternative
        concept_terms = [
            term for term in expanded_terms 
            if term.expansion_type == ExpansionType.RELATED_CONCEPT
        ]
        if concept_terms:
            concept_query = f"{processed_query.normalized_query} {' '.join([t.term for t in concept_terms[:2]])}"
            alternatives.append(concept_query)
        
        # Create doctrine-focused alternative
        doctrine_terms = [
            term for term in expanded_terms 
            if term.expansion_type == ExpansionType.LEGAL_DOCTRINE
        ]
        if doctrine_terms:
            doctrine_query = f"{processed_query.normalized_query} {' '.join([t.term for t in doctrine_terms[:2]])}"
            alternatives.append(doctrine_query)
        
        return alternatives[:3]  # Limit to 3 alternatives
    
    def _create_boost_terms(self, expanded_terms: List[ExpansionTerm]) -> Dict[str, float]:
        """Create boost terms dictionary for weighted search."""
        boost_terms = {}
        
        for term in expanded_terms:
            # Combine weight and confidence for final boost score
            boost_score = term.weight * term.confidence
            
            # Adjust boost based on expansion type
            type_multipliers = {
                ExpansionType.SYNONYM: 1.0,
                ExpansionType.RELATED_CONCEPT: 0.8,
                ExpansionType.LEGAL_DOCTRINE: 1.2,
                ExpansionType.PROCEDURAL_TERM: 0.9,
                ExpansionType.CITATION_CONTEXT: 1.1,
                ExpansionType.JURISDICTIONAL: 0.7
            }
            
            final_boost = boost_score * type_multipliers.get(term.expansion_type, 1.0)
            boost_terms[term.term] = final_boost
        
        return boost_terms
    
    def _generate_primary_query(
        self, 
        processed_query: ProcessedQuery, 
        expanded_terms: List[ExpansionTerm]
    ) -> str:
        """Generate the primary expanded query."""
        # Start with normalized query
        base_query = processed_query.normalized_query
        
        # Add high-confidence, high-weight terms
        high_value_terms = [
            term.term for term in expanded_terms
            if term.weight > 0.8 and term.confidence > 0.8
        ]
        
        if high_value_terms:
            # Add top 3 expansion terms
            primary_query = f"{base_query} {' '.join(high_value_terms[:3])}"
        else:
            primary_query = base_query
        
        return primary_query
    
    def _calculate_expansion_confidence(
        self, 
        processed_query: ProcessedQuery, 
        expanded_terms: List[ExpansionTerm]
    ) -> float:
        """Calculate overall expansion confidence."""
        base_confidence = processed_query.confidence
        
        # Boost for successful expansions
        if expanded_terms:
            avg_expansion_confidence = sum(term.confidence for term in expanded_terms) / len(expanded_terms)
            expansion_boost = min(avg_expansion_confidence * 0.2, 0.2)
            base_confidence += expansion_boost
        
        # Boost for diverse expansion types
        expansion_types = set(term.expansion_type for term in expanded_terms)
        diversity_boost = min(len(expansion_types) * 0.05, 0.15)
        base_confidence += diversity_boost
        
        return min(base_confidence, 1.0)

def test_legal_query_expander():
    """Test the legal query expander."""
    from .query_processor import LegalQueryProcessor
    
    processor = LegalQueryProcessor()
    expander = LegalQueryExpander()
    
    test_queries = [
        "due process constitutional rights",
        "contract breach damages remedy",
        "summary judgment motion standard",
        "strict scrutiny equal protection",
        "negligence tort liability"
    ]
    
    print("🚀 Testing Legal Query Expander...")
    print("=" * 50)
    
    for query in test_queries:
        print(f"\nOriginal Query: {query}")
        
        # Process then expand
        processed = processor.process_query(query)
        expanded = expander.expand_query(processed)
        
        print(f"Primary Query: {expanded.primary_query}")
        print(f"Expansion Terms: {len(expanded.expanded_terms)}")
        print(f"Alternative Queries: {len(expanded.alternative_queries)}")
        print(f"Boost Terms: {len(expanded.boost_terms)}")
        print(f"Confidence: {expanded.total_confidence:.2f}")
        
        # Show top expansion terms
        top_terms = sorted(expanded.expanded_terms, key=lambda x: x.weight, reverse=True)[:3]
        for term in top_terms:
            print(f"  + {term.term} ({term.expansion_type.value}, weight: {term.weight:.2f})")
    
    print("\n✅ Legal Query Expander test completed!")

if __name__ == "__main__":
    test_legal_query_expander()
