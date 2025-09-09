"""
Metadata Enrichment Pipeline for Legal Documents
Enhances document metadata with legal-specific insights and relationships
"""

import re
import logging
from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date
from collections import Counter, defaultdict

from .document_schema import DocumentMetadata, LegalCitation, CourtInfo, DocumentTier
from .tiered_processor import ProcessedChunk

logger = logging.getLogger(__name__)


@dataclass
class EnrichmentConfig:
    """Configuration for metadata enrichment"""
    # Legal entity extraction
    extract_parties: bool = True
    extract_legal_entities: bool = True
    extract_statutes: bool = True
    
    # Relationship analysis
    analyze_precedent_relationships: bool = True
    extract_court_hierarchy: bool = True
    track_case_history: bool = True
    
    # Content analysis
    perform_topic_modeling: bool = True
    extract_legal_issues: bool = True
    analyze_reasoning_patterns: bool = True
    
    # Quality enhancement
    validate_citations: bool = True
    normalize_legal_terms: bool = True
    cross_reference_documents: bool = True


@dataclass
class LegalEntity:
    """Represents a legal entity found in documents"""
    name: str
    entity_type: str  # "person", "corporation", "government", "court"
    confidence: float
    positions: List[int] = field(default_factory=list)  # Character positions
    aliases: Set[str] = field(default_factory=set)


@dataclass
class LegalIssue:
    """Represents a legal issue or topic"""
    issue_type: str  # "constitutional", "contract", "tort", etc.
    description: str
    importance_score: float
    supporting_text: str
    related_citations: List[str] = field(default_factory=list)


@dataclass
class PrecedentRelationship:
    """Represents relationship between cases"""
    citing_document: str
    cited_document: str
    relationship_type: str  # "follows", "distinguishes", "overrules", "cites"
    context: str
    confidence: float


class LegalEntityExtractor:
    """Extracts legal entities from document text"""
    
    def __init__(self):
        # Party designation patterns
        self.PARTY_PATTERNS = [
            r'(?:Plaintiff|Defendant|Appellant|Appellee|Petitioner|Respondent)[s]?\s*([A-Z][a-zA-Z\s\.,]+?)(?:\s+(?:v\.|vs\.|versus|\,))',
            r'([A-Z][a-zA-Z\s\.,]+?)\s+v\.\s+([A-Z][a-zA-Z\s\.,]+)',
            r'(?:In\s+re\s+)([A-Z][a-zA-Z\s\.,]+)',
            r'(?:Ex\s+parte\s+)([A-Z][a-zA-Z\s\.,]+)'
        ]
        
        # Government entity patterns
        self.GOVERNMENT_PATTERNS = [
            r'United\s+States(?:\s+of\s+America)?',
            r'State\s+of\s+[A-Z][a-z]+',
            r'Commonwealth\s+of\s+[A-Z][a-z]+',
            r'People\s+of\s+(?:the\s+)?State\s+of\s+[A-Z][a-z]+',
            r'[A-Z][a-z]+\s+Department\s+of\s+[A-Z][a-zA-Z\s]+',
            r'Secretary\s+of\s+[A-Z][a-zA-Z\s]+',
            r'Commissioner\s+of\s+[A-Z][a-zA-Z\s]+'
        ]
        
        # Corporate entity patterns
        self.CORPORATE_PATTERNS = [
            r'[A-Z][a-zA-Z\s]+(?:\,?\s+)?(?:Inc\.|Corporation|Corp\.|LLC|L\.L\.C\.|LLP|L\.P\.|Co\.|Company)',
            r'[A-Z][a-zA-Z\s]+\s+&\s+[A-Z][a-zA-Z\s]+',
            r'[A-Z][a-zA-Z\s]+\s+(?:Bank|Insurance|Trust|Fund|Group|Holdings)'
        ]
    
    def extract_entities(self, text: str) -> List[LegalEntity]:
        """Extract all legal entities from text"""
        entities = []
        
        # Extract parties
        entities.extend(self._extract_parties(text))
        
        # Extract government entities
        entities.extend(self._extract_government_entities(text))
        
        # Extract corporate entities
        entities.extend(self._extract_corporate_entities(text))
        
        # Deduplicate and merge similar entities
        entities = self._merge_similar_entities(entities)
        
        return entities
    
    def _extract_parties(self, text: str) -> List[LegalEntity]:
        """Extract case parties"""
        entities = []
        
        for pattern in self.PARTY_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                for group in match.groups():
                    if group and len(group.strip()) > 2:
                        entity = LegalEntity(
                            name=group.strip(),
                            entity_type="party",
                            confidence=0.8,
                            positions=[match.start()]
                        )
                        entities.append(entity)
        
        return entities
    
    def _extract_government_entities(self, text: str) -> List[LegalEntity]:
        """Extract government entities"""
        entities = []
        
        for pattern in self.GOVERNMENT_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity = LegalEntity(
                    name=match.group(),
                    entity_type="government",
                    confidence=0.9,
                    positions=[match.start()]
                )
                entities.append(entity)
        
        return entities
    
    def _extract_corporate_entities(self, text: str) -> List[LegalEntity]:
        """Extract corporate entities"""
        entities = []
        
        for pattern in self.CORPORATE_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity = LegalEntity(
                    name=match.group(),
                    entity_type="corporation",
                    confidence=0.7,
                    positions=[match.start()]
                )
                entities.append(entity)
        
        return entities
    
    def _merge_similar_entities(self, entities: List[LegalEntity]) -> List[LegalEntity]:
        """Merge similar entities and track aliases"""
        merged = []
        processed = set()
        
        for i, entity in enumerate(entities):
            if i in processed:
                continue
            
            # Look for similar entities
            similar_indices = [i]
            for j, other in enumerate(entities[i+1:], i+1):
                if j in processed:
                    continue
                
                if self._are_similar_entities(entity, other):
                    similar_indices.append(j)
                    processed.add(j)
            
            # Merge similar entities
            if len(similar_indices) > 1:
                merged_entity = self._merge_entities([entities[idx] for idx in similar_indices])
                merged.append(merged_entity)
            else:
                merged.append(entity)
            
            processed.update(similar_indices)
        
        return merged
    
    def _are_similar_entities(self, entity1: LegalEntity, entity2: LegalEntity) -> bool:
        """Check if two entities are similar enough to merge"""
        if entity1.entity_type != entity2.entity_type:
            return False
        
        # Simple similarity check based on name overlap
        name1 = entity1.name.lower().split()
        name2 = entity2.name.lower().split()
        
        # Check for significant word overlap
        common_words = set(name1) & set(name2)
        return len(common_words) / max(len(name1), len(name2)) > 0.6
    
    def _merge_entities(self, entities: List[LegalEntity]) -> LegalEntity:
        """Merge multiple similar entities"""
        # Use longest name as primary
        primary = max(entities, key=lambda e: len(e.name))
        
        # Collect all positions and aliases
        all_positions = []
        all_aliases = set()
        
        for entity in entities:
            all_positions.extend(entity.positions)
            all_aliases.add(entity.name)
        
        primary.positions = all_positions
        primary.aliases = all_aliases - {primary.name}
        primary.confidence = max(e.confidence for e in entities)
        
        return primary


class LegalIssueExtractor:
    """Extracts legal issues and topics from documents"""
    
    def __init__(self):
        # Legal issue keywords and patterns
        self.ISSUE_PATTERNS = {
            'constitutional': [
                r'(?:constitutional|amendment|due\s+process|equal\s+protection|commerce\s+clause)',
                r'(?:first\s+amendment|fourth\s+amendment|fourteenth\s+amendment)',
                r'(?:bill\s+of\s+rights|constitutional\s+right)'
            ],
            'contract': [
                r'(?:contract|agreement|breach|performance|consideration)',
                r'(?:terms\s+and\s+conditions|material\s+breach|substantial\s+performance)',
                r'(?:offer\s+and\s+acceptance|meeting\s+of\s+minds)'
            ],
            'tort': [
                r'(?:negligence|liability|damages|duty\s+of\s+care)',
                r'(?:intentional\s+tort|strict\s+liability|causation)',
                r'(?:defamation|invasion\s+of\s+privacy|assault|battery)'
            ],
            'property': [
                r'(?:real\s+property|personal\s+property|intellectual\s+property)',
                r'(?:ownership|title|possession|easement)',
                r'(?:trademark|copyright|patent|trade\s+secret)'
            ],
            'criminal': [
                r'(?:criminal|felony|misdemeanor|crime)',
                r'(?:intent|mens\s+rea|actus\s+reus)',
                r'(?:beyond\s+reasonable\s+doubt|burden\s+of\s+proof)'
            ],
            'procedural': [
                r'(?:jurisdiction|venue|discovery|motion)',
                r'(?:summary\s+judgment|class\s+action|appeal)',
                r'(?:statute\s+of\s+limitations|res\s+judicata|collateral\s+estoppel)'
            ]
        }
    
    def extract_issues(self, text: str, chunks: List[ProcessedChunk]) -> List[LegalIssue]:
        """Extract legal issues from document text and chunks"""
        issues = []
        
        for issue_type, patterns in self.ISSUE_PATTERNS.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, text, re.IGNORECASE))
                
                if matches:
                    # Calculate importance based on frequency and position
                    importance = self._calculate_issue_importance(matches, text, chunks)
                    
                    # Extract supporting context
                    supporting_text = self._extract_supporting_context(matches, text)
                    
                    # Find related citations
                    related_citations = self._find_related_citations(matches, chunks)
                    
                    issue = LegalIssue(
                        issue_type=issue_type,
                        description=pattern,
                        importance_score=importance,
                        supporting_text=supporting_text,
                        related_citations=related_citations
                    )
                    
                    issues.append(issue)
        
        # Merge and deduplicate similar issues
        return self._consolidate_issues(issues)
    
    def _calculate_issue_importance(
        self, 
        matches: List[re.Match], 
        text: str, 
        chunks: List[ProcessedChunk]
    ) -> float:
        """Calculate importance score for an issue"""
        # Base score from frequency
        frequency_score = len(matches) / max(len(text.split()), 1) * 1000
        
        # Position bonus (earlier mentions are more important)
        position_score = 0
        text_length = len(text)
        for match in matches:
            position_ratio = 1 - (match.start() / text_length)
            position_score += position_ratio
        
        position_score /= len(matches) if matches else 1
        
        # Citation context bonus
        citation_bonus = 0
        for chunk in chunks:
            for match in matches:
                if chunk.citations and (chunk.text in text[max(0, match.start()-500):match.end()+500]):
                    citation_bonus += 0.2
        
        return min(1.0, frequency_score + position_score * 0.3 + citation_bonus)
    
    def _extract_supporting_context(self, matches: List[re.Match], text: str) -> str:
        """Extract supporting context around issue mentions"""
        contexts = []
        
        for match in matches[:3]:  # Limit to first 3 matches
            start = max(0, match.start() - 200)
            end = min(len(text), match.end() + 200)
            context = text[start:end].strip()
            contexts.append(context)
        
        return " ... ".join(contexts)
    
    def _find_related_citations(
        self, 
        matches: List[re.Match], 
        chunks: List[ProcessedChunk]
    ) -> List[str]:
        """Find citations related to issue mentions"""
        related_citations = []
        
        for match in matches:
            for chunk in chunks:
                # Check if match is in this chunk's text range
                if chunk.citations:
                    # Simple proximity check
                    chunk_start = match.start() - 1000
                    chunk_end = match.end() + 1000
                    
                    for citation in chunk.citations:
                        if citation.citation_text not in related_citations:
                            related_citations.append(citation.citation_text)
        
        return related_citations[:5]  # Limit to 5 most relevant
    
    def _consolidate_issues(self, issues: List[LegalIssue]) -> List[LegalIssue]:
        """Consolidate and deduplicate similar issues"""
        consolidated = []
        
        # Group by issue type
        by_type = defaultdict(list)
        for issue in issues:
            by_type[issue.issue_type].append(issue)
        
        # Consolidate within each type
        for issue_type, type_issues in by_type.items():
            if len(type_issues) == 1:
                consolidated.extend(type_issues)
            else:
                # Merge similar issues
                merged = LegalIssue(
                    issue_type=issue_type,
                    description=f"Multiple {issue_type} issues",
                    importance_score=max(i.importance_score for i in type_issues),
                    supporting_text=" ... ".join(i.supporting_text for i in type_issues),
                    related_citations=list(set(
                        citation for issue in type_issues 
                        for citation in issue.related_citations
                    ))
                )
                consolidated.append(merged)
        
        return consolidated


class PrecedentAnalyzer:
    """Analyzes precedent relationships between cases"""
    
    def __init__(self):
        # Precedent relationship indicators
        self.RELATIONSHIP_PATTERNS = {
            'follows': [
                r'(?:follows|following|in\s+accordance\s+with|consistent\s+with)',
                r'(?:as\s+held\s+in|as\s+established\s+in|pursuant\s+to)',
            ],
            'distinguishes': [
                r'(?:distinguish|distinguishable|different|unlike)',
                r'(?:not\s+applicable|inapplicable|distinguishable\s+from)',
            ],
            'overrules': [
                r'(?:overrule|overruled|supersede|superseded)',
                r'(?:no\s+longer\s+valid|explicitly\s+rejected)',
            ],
            'cites': [
                r'(?:see\s+also|see|citing|cited\s+in)',
                r'(?:reference|referring\s+to|discussed\s+in)',
            ]
        }
    
    def analyze_precedent_relationships(
        self, 
        document_id: str,
        text: str, 
        citations: List[LegalCitation],
        chunks: List[ProcessedChunk]
    ) -> List[PrecedentRelationship]:
        """Analyze precedent relationships in document"""
        relationships = []
        
        for citation in citations:
            # Find context around citation
            citation_contexts = self._find_citation_contexts(citation.citation_text, text)
            
            for context in citation_contexts:
                relationship_type = self._classify_relationship(context)
                if relationship_type:
                    confidence = self._calculate_relationship_confidence(context, relationship_type)
                    
                    relationship = PrecedentRelationship(
                        citing_document=document_id,
                        cited_document=citation.citation_text,
                        relationship_type=relationship_type,
                        context=context,
                        confidence=confidence
                    )
                    
                    relationships.append(relationship)
        
        return relationships
    
    def _find_citation_contexts(self, citation_text: str, text: str) -> List[str]:
        """Find contexts around citation mentions"""
        contexts = []
        
        # Find all mentions of the citation
        citation_pattern = re.escape(citation_text)
        matches = list(re.finditer(citation_pattern, text, re.IGNORECASE))
        
        for match in matches:
            start = max(0, match.start() - 300)
            end = min(len(text), match.end() + 300)
            context = text[start:end].strip()
            contexts.append(context)
        
        return contexts
    
    def _classify_relationship(self, context: str) -> Optional[str]:
        """Classify the type of precedent relationship"""
        context_lower = context.lower()
        
        for relationship_type, patterns in self.RELATIONSHIP_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, context_lower):
                    return relationship_type
        
        return 'cites'  # Default to general citation
    
    def _calculate_relationship_confidence(self, context: str, relationship_type: str) -> float:
        """Calculate confidence in relationship classification"""
        # Base confidence
        confidence = 0.5
        
        # Strong indicator words boost confidence
        strong_indicators = {
            'follows': ['explicitly follows', 'directly applies', 'binding precedent'],
            'distinguishes': ['clearly distinguishable', 'fundamentally different', 'not applicable'],
            'overrules': ['explicitly overrules', 'no longer valid', 'superseded'],
            'cites': ['see also', 'citing', 'reference']
        }
        
        context_lower = context.lower()
        if relationship_type in strong_indicators:
            for indicator in strong_indicators[relationship_type]:
                if indicator in context_lower:
                    confidence += 0.2
        
        return min(1.0, confidence)


class MetadataEnrichmentPipeline:
    """Main pipeline for enriching document metadata"""
    
    def __init__(self, config: EnrichmentConfig):
        self.config = config
        self.entity_extractor = LegalEntityExtractor()
        self.issue_extractor = LegalIssueExtractor()
        self.precedent_analyzer = PrecedentAnalyzer()
    
    def enrich_document_metadata(
        self,
        text: str,
        metadata: DocumentMetadata,
        chunks: List[ProcessedChunk]
    ) -> Dict[str, Any]:
        """
        Enrich document metadata with legal-specific insights
        
        Args:
            text: Full document text
            metadata: Existing document metadata
            chunks: Processed document chunks
            
        Returns:
            Enriched metadata dictionary
        """
        enriched = {
            'original_metadata': metadata,
            'enrichment_timestamp': datetime.now().isoformat(),
            'enrichment_config': self.config
        }
        
        logger.info(f"Enriching metadata for document {metadata.document_id}")
        
        # Extract legal entities
        if self.config.extract_parties:
            enriched['legal_entities'] = self.entity_extractor.extract_entities(text)
            logger.info(f"Extracted {len(enriched['legal_entities'])} legal entities")
        
        # Extract legal issues
        if self.config.extract_legal_issues:
            enriched['legal_issues'] = self.issue_extractor.extract_issues(text, chunks)
            logger.info(f"Identified {len(enriched['legal_issues'])} legal issues")
        
        # Analyze precedent relationships
        if self.config.analyze_precedent_relationships and metadata.citations:
            enriched['precedent_relationships'] = self.precedent_analyzer.analyze_precedent_relationships(
                metadata.document_id, text, metadata.citations, chunks
            )
            logger.info(f"Found {len(enriched['precedent_relationships'])} precedent relationships")
        
        # Generate summary statistics
        enriched['enrichment_stats'] = self._generate_enrichment_stats(enriched, chunks)
        
        return enriched
    
    def _generate_enrichment_stats(
        self, 
        enriched: Dict[str, Any], 
        chunks: List[ProcessedChunk]
    ) -> Dict[str, Any]:
        """Generate summary statistics about enrichment"""
        stats = {
            'total_chunks': len(chunks),
            'avg_chunk_tokens': sum(c.token_count for c in chunks) / len(chunks) if chunks else 0,
            'avg_citation_density': sum(c.citation_density for c in chunks) / len(chunks) if chunks else 0,
            'avg_legal_term_density': sum(c.legal_term_density for c in chunks) / len(chunks) if chunks else 0,
        }
        
        if 'legal_entities' in enriched:
            stats['entity_counts'] = Counter(e.entity_type for e in enriched['legal_entities'])
        
        if 'legal_issues' in enriched:
            stats['issue_counts'] = Counter(i.issue_type for i in enriched['legal_issues'])
            stats['avg_issue_importance'] = sum(i.importance_score for i in enriched['legal_issues']) / len(enriched['legal_issues']) if enriched['legal_issues'] else 0
        
        if 'precedent_relationships' in enriched:
            stats['relationship_counts'] = Counter(r.relationship_type for r in enriched['precedent_relationships'])
        
        return stats
