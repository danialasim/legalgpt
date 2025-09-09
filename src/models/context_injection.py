#!/usr/bin/env python3
"""
Context Injection Strategies for Legal RAG

Implements sophisticated context injection strategies for legal document retrieval,
optimizing how retrieved legal content is integrated with user queries for 
maximum relevance and coherence.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import re
from abc import ABC, abstractmethod

# Import our RAG components
from ..rag.context_optimizer import OptimizedContext, ContextSegment, ContextType
from ..rag.query_expansion import ExpandedQuery
from ..rag.query_processor import ProcessedQuery, QueryType

logger = logging.getLogger(__name__)

class InjectionStrategy(Enum):
    """Types of context injection strategies."""
    HIERARCHICAL = "hierarchical"
    THEMATIC = "thematic"
    CHRONOLOGICAL = "chronological"
    RELEVANCE_WEIGHTED = "relevance_weighted"
    CITATION_FOCUSED = "citation_focused"
    HYBRID = "hybrid"

class ContextPosition(Enum):
    """Positions for context injection."""
    BEFORE_QUERY = "before_query"
    AFTER_QUERY = "after_query"
    INTERLEAVED = "interleaved"
    STRUCTURED = "structured"

@dataclass
class InjectionRule:
    """Rule for context injection."""
    priority: int
    condition: str  # Condition for applying this rule
    template: str  # Template for injection
    max_segments: int = 10
    min_relevance: float = 0.1

@dataclass
class ContextBlock:
    """Block of context with metadata."""
    content: str
    block_type: str
    relevance_score: float
    citation_count: int
    legal_concepts: List[str]
    source_info: str

@dataclass
class InjectedContext:
    """Result of context injection."""
    injected_prompt: str
    context_blocks: List[ContextBlock]
    injection_strategy: InjectionStrategy
    total_context_tokens: int
    context_coverage_score: float
    metadata: Dict[str, Any]

class BaseContextInjector(ABC):
    """Base class for context injection strategies."""
    
    @abstractmethod
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        **kwargs
    ) -> InjectedContext:
        """Inject context using this strategy."""
        pass

class HierarchicalInjector(BaseContextInjector):
    """
    Hierarchical context injection based on legal document hierarchy.
    
    Organizes context by legal authority hierarchy:
    1. Constitutional provisions
    2. Statutes
    3. Regulations
    4. Case law (by court level)
    5. Secondary sources
    """
    
    def __init__(self):
        """Initialize hierarchical injector."""
        self.authority_hierarchy = {
            ContextType.CONSTITUTIONAL: 1,
            ContextType.STATUTORY_TEXT: 2,
            ContextType.LEGAL_DOCTRINE: 3,
            ContextType.CASE_HOLDING: 4,
            ContextType.PROCEDURAL_RULE: 5,
            ContextType.LEGAL_ANALYSIS: 6,
            ContextType.LEGAL_CITATION: 7,
            ContextType.FACTUAL_BACKGROUND: 8
        }
    
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        **kwargs
    ) -> InjectedContext:
        """Inject context hierarchically by legal authority."""
        
        # Group segments by authority level
        authority_groups = {}
        for segment in optimized_context.segments:
            level = self.authority_hierarchy.get(segment.segment_type, 9)
            if level not in authority_groups:
                authority_groups[level] = []
            authority_groups[level].append(segment)
        
        # Build context blocks in hierarchical order
        context_blocks = []
        injected_content = []
        
        injected_content.append(f"## Legal Analysis Request\n\n**Query:** {query}\n")
        
        for level in sorted(authority_groups.keys()):
            segments = authority_groups[level]
            if not segments:
                continue
            
            level_name = self._get_level_name(level)
            injected_content.append(f"\n### {level_name}\n")
            
            for i, segment in enumerate(segments):
                block_content = self._format_segment_hierarchical(segment, i + 1)
                injected_content.append(block_content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"{level_name}_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1 if segment.contains_citations else 0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        injected_content.append(f"\n### Analysis Required\n")
        injected_content.append(f"Based on the above legal authorities, please provide a comprehensive analysis of: {query}")
        
        injected_prompt = "\n".join(injected_content)
        
        return InjectedContext(
            injected_prompt=injected_prompt,
            context_blocks=context_blocks,
            injection_strategy=InjectionStrategy.HIERARCHICAL,
            total_context_tokens=sum(segment.token_count for segment in optimized_context.segments),
            context_coverage_score=optimized_context.coverage_score,
            metadata={
                "authority_levels": len(authority_groups),
                "segments_by_level": {str(k): len(v) for k, v in authority_groups.items()}
            }
        )
    
    def _get_level_name(self, level: int) -> str:
        """Get human-readable name for authority level."""
        level_names = {
            1: "Constitutional Authority",
            2: "Statutory Authority", 
            3: "Legal Doctrine",
            4: "Case Law",
            5: "Procedural Rules",
            6: "Legal Analysis",
            7: "Legal Citations",
            8: "Factual Background",
            9: "Other Authority"
        }
        return level_names.get(level, f"Authority Level {level}")
    
    def _format_segment_hierarchical(self, segment: ContextSegment, index: int) -> str:
        """Format segment for hierarchical display."""
        content = f"\n**{index}. {segment.segment_type.value.title()}**"
        if segment.source_document:
            content += f" (Source: {segment.source_document})"
        content += f"\n\n{segment.text}\n"
        
        if segment.legal_concepts:
            content += f"\n*Key Concepts: {', '.join(segment.legal_concepts)}*\n"
        
        return content

class ThematicInjector(BaseContextInjector):
    """
    Thematic context injection based on legal concepts and themes.
    
    Groups context by thematic legal concepts rather than source hierarchy.
    """
    
    def __init__(self):
        """Initialize thematic injector."""
        self.concept_themes = {
            "constitutional_rights": ["due_process", "equal_protection", "fundamental_rights"],
            "contract_law": ["formation", "breach", "remedies", "consideration"],
            "civil_procedure": ["summary_judgment", "discovery", "motion_practice"],
            "criminal_law": ["miranda_rights", "search_seizure", "constitutional_protections"],
            "tort_law": ["negligence", "liability", "damages"]
        }
    
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        **kwargs
    ) -> InjectedContext:
        """Inject context grouped by legal themes."""
        
        # Identify primary themes from query
        primary_themes = self._identify_themes(processed_query)
        
        # Group segments by themes
        theme_groups = {}
        for segment in optimized_context.segments:
            segment_themes = self._get_segment_themes(segment)
            for theme in segment_themes:
                if theme not in theme_groups:
                    theme_groups[theme] = []
                theme_groups[theme].append(segment)
        
        # Build thematic context
        context_blocks = []
        injected_content = []
        
        injected_content.append(f"## Thematic Legal Analysis\n\n**Query:** {query}")
        injected_content.append(f"**Primary Legal Themes:** {', '.join(primary_themes)}\n")
        
        # Prioritize themes based on query relevance
        sorted_themes = sorted(theme_groups.keys(), 
                             key=lambda t: len(theme_groups[t]) + (2 if t in primary_themes else 0),
                             reverse=True)
        
        for theme in sorted_themes:
            segments = theme_groups[theme]
            if not segments:
                continue
            
            injected_content.append(f"\n### {theme.replace('_', ' ').title()}\n")
            
            # Sort segments within theme by relevance
            segments.sort(key=lambda s: s.relevance_score, reverse=True)
            
            for i, segment in enumerate(segments[:3]):  # Limit to top 3 per theme
                block_content = self._format_segment_thematic(segment, theme, i + 1)
                injected_content.append(block_content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"{theme}_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1 if segment.contains_citations else 0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        injected_content.append(f"\n### Synthesis Required\n")
        injected_content.append(f"Please synthesize the above thematic analysis to address: {query}")
        
        injected_prompt = "\n".join(injected_content)
        
        return InjectedContext(
            injected_prompt=injected_prompt,
            context_blocks=context_blocks,
            injection_strategy=InjectionStrategy.THEMATIC,
            total_context_tokens=sum(segment.token_count for segment in optimized_context.segments),
            context_coverage_score=optimized_context.coverage_score,
            metadata={
                "themes_identified": len(theme_groups),
                "primary_themes": primary_themes,
                "segments_by_theme": {k: len(v) for k, v in theme_groups.items()}
            }
        )
    
    def _identify_themes(self, processed_query: ProcessedQuery) -> List[str]:
        """Identify primary legal themes from processed query."""
        themes = []
        query_type = processed_query.query_type.value
        
        # Map query types to themes
        type_to_theme = {
            "constitutional": "constitutional_rights",
            "contractual": "contract_law", 
            "procedural": "civil_procedure",
            "criminal": "criminal_law",
            "case_law": "tort_law"  # Default for case law
        }
        
        if query_type in type_to_theme:
            themes.append(type_to_theme[query_type])
        
        # Check for specific concepts in key terms
        for concept_theme, concepts in self.concept_themes.items():
            if any(concept in processed_query.key_terms for concept in concepts):
                if concept_theme not in themes:
                    themes.append(concept_theme)
        
        return themes or ["general_legal"]
    
    def _get_segment_themes(self, segment: ContextSegment) -> List[str]:
        """Get themes for a segment based on its content and concepts."""
        themes = []
        
        # Check segment concepts against theme concepts
        for theme, concepts in self.concept_themes.items():
            if any(concept in segment.legal_concepts for concept in concepts):
                themes.append(theme)
        
        # Default theme based on segment type
        if not themes:
            type_to_theme = {
                ContextType.CONSTITUTIONAL: "constitutional_rights",
                ContextType.STATUTORY_TEXT: "statutory_law",
                ContextType.CASE_HOLDING: "case_law",
                ContextType.PROCEDURAL_RULE: "civil_procedure"
            }
            default_theme = type_to_theme.get(segment.segment_type, "general_legal")
            themes.append(default_theme)
        
        return themes
    
    def _format_segment_thematic(self, segment: ContextSegment, theme: str, index: int) -> str:
        """Format segment for thematic display."""
        content = f"\n**{index}. {segment.segment_type.value.title()}**"
        content += f" (Relevance: {segment.relevance_score:.2f})\n\n{segment.text}\n"
        
        if segment.contains_citations:
            content += "\n*Contains legal citations*\n"
        
        return content

class RelevanceWeightedInjector(BaseContextInjector):
    """
    Relevance-weighted context injection.
    
    Injects context based purely on relevance scores with weighted importance.
    """
    
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        **kwargs
    ) -> InjectedContext:
        """Inject context weighted by relevance scores."""
        
        # Sort segments by relevance
        sorted_segments = sorted(optimized_context.segments, 
                               key=lambda s: s.relevance_score, 
                               reverse=True)
        
        context_blocks = []
        injected_content = []
        
        injected_content.append(f"## Relevance-Weighted Legal Analysis\n\n**Query:** {query}\n")
        injected_content.append("**Most Relevant Legal Authority:**\n")
        
        # High relevance tier (top 33%)
        high_relevance_count = max(1, len(sorted_segments) // 3)
        high_relevance = sorted_segments[:high_relevance_count]
        
        if high_relevance:
            injected_content.append("### Primary Authority (High Relevance)\n")
            for i, segment in enumerate(high_relevance):
                content = self._format_weighted_segment(segment, "primary", i + 1)
                injected_content.append(content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"primary_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1 if segment.contains_citations else 0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        # Medium relevance tier
        medium_start = high_relevance_count
        medium_end = medium_start + max(1, len(sorted_segments) // 3)
        medium_relevance = sorted_segments[medium_start:medium_end]
        
        if medium_relevance:
            injected_content.append("\n### Supporting Authority (Medium Relevance)\n")
            for i, segment in enumerate(medium_relevance):
                content = self._format_weighted_segment(segment, "supporting", i + 1)
                injected_content.append(content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"supporting_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1 if segment.contains_citations else 0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        # Contextual information (remaining segments)
        remaining = sorted_segments[medium_end:]
        if remaining:
            injected_content.append("\n### Additional Context\n")
            for i, segment in enumerate(remaining[:2]):  # Limit additional context
                content = self._format_weighted_segment(segment, "context", i + 1)
                injected_content.append(content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"context_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1 if segment.contains_citations else 0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        injected_content.append(f"\n### Analysis Request\n")
        injected_content.append(f"Using the above authority in order of relevance, please analyze: {query}")
        
        injected_prompt = "\n".join(injected_content)
        
        return InjectedContext(
            injected_prompt=injected_prompt,
            context_blocks=context_blocks,
            injection_strategy=InjectionStrategy.RELEVANCE_WEIGHTED,
            total_context_tokens=sum(segment.token_count for segment in optimized_context.segments),
            context_coverage_score=optimized_context.coverage_score,
            metadata={
                "high_relevance_segments": len(high_relevance),
                "medium_relevance_segments": len(medium_relevance),
                "context_segments": len(remaining),
                "avg_relevance": sum(s.relevance_score for s in sorted_segments) / len(sorted_segments)
            }
        )
    
    def _format_weighted_segment(self, segment: ContextSegment, tier: str, index: int) -> str:
        """Format segment with relevance weighting."""
        relevance_indicator = "🔥" if segment.relevance_score > 2.0 else "⭐" if segment.relevance_score > 1.0 else "📍"
        
        content = f"\n{relevance_indicator} **{tier.title()} {index}** "
        content += f"(Score: {segment.relevance_score:.2f}) - {segment.segment_type.value.title()}\n\n"
        content += f"{segment.text}\n"
        
        if segment.legal_concepts:
            content += f"\n*Legal Concepts: {', '.join(segment.legal_concepts)}*\n"
        
        return content

class CitationFocusedInjector(BaseContextInjector):
    """
    Citation-focused context injection.
    
    Prioritizes segments with legal citations and organizes by citation authority.
    """
    
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        **kwargs
    ) -> InjectedContext:
        """Inject context with citation focus."""
        
        # Separate segments with and without citations
        cited_segments = [s for s in optimized_context.segments if s.contains_citations]
        uncited_segments = [s for s in optimized_context.segments if not s.contains_citations]
        
        # Sort cited segments by relevance
        cited_segments.sort(key=lambda s: s.relevance_score, reverse=True)
        uncited_segments.sort(key=lambda s: s.relevance_score, reverse=True)
        
        context_blocks = []
        injected_content = []
        
        injected_content.append(f"## Citation-Based Legal Analysis\n\n**Query:** {query}\n")
        
        # Primary cited authority
        if cited_segments:
            injected_content.append("### Primary Cited Authority\n")
            for i, segment in enumerate(cited_segments):
                content = self._format_citation_segment(segment, i + 1)
                injected_content.append(content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"cited_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=1,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        # Supporting uncited authority
        if uncited_segments:
            injected_content.append("\n### Supporting Analysis\n")
            for i, segment in enumerate(uncited_segments[:3]):  # Limit supporting content
                content = self._format_uncited_segment(segment, i + 1)
                injected_content.append(content)
                
                context_blocks.append(ContextBlock(
                    content=segment.text,
                    block_type=f"supporting_{i+1}",
                    relevance_score=segment.relevance_score,
                    citation_count=0,
                    legal_concepts=segment.legal_concepts,
                    source_info=segment.source_document
                ))
        
        injected_content.append(f"\n### Citation-Based Analysis\n")
        injected_content.append(f"Based on the cited authorities above, please provide a comprehensive analysis of: {query}")
        
        injected_prompt = "\n".join(injected_content)
        
        return InjectedContext(
            injected_prompt=injected_prompt,
            context_blocks=context_blocks,
            injection_strategy=InjectionStrategy.CITATION_FOCUSED,
            total_context_tokens=sum(segment.token_count for segment in optimized_context.segments),
            context_coverage_score=optimized_context.coverage_score,
            metadata={
                "cited_segments": len(cited_segments),
                "uncited_segments": len(uncited_segments),
                "citation_density": len(cited_segments) / len(optimized_context.segments) if optimized_context.segments else 0
            }
        )
    
    def _format_citation_segment(self, segment: ContextSegment, index: int) -> str:
        """Format segment with citations."""
        content = f"\n📚 **Cited Authority {index}** - {segment.segment_type.value.title()}\n"
        content += f"*Relevance: {segment.relevance_score:.2f} | Source: {segment.source_document}*\n\n"
        content += f"{segment.text}\n"
        return content
    
    def _format_uncited_segment(self, segment: ContextSegment, index: int) -> str:
        """Format segment without citations."""
        content = f"\n📝 **Supporting Analysis {index}** - {segment.segment_type.value.title()}\n"
        content += f"*Relevance: {segment.relevance_score:.2f}*\n\n"
        content += f"{segment.text}\n"
        return content

class ContextInjectionManager:
    """
    Manager for context injection strategies.
    
    Coordinates different injection strategies and provides intelligent
    strategy selection based on query characteristics and context.
    """
    
    def __init__(self):
        """Initialize the context injection manager."""
        self.injectors = {
            InjectionStrategy.HIERARCHICAL: HierarchicalInjector(),
            InjectionStrategy.THEMATIC: ThematicInjector(),
            InjectionStrategy.RELEVANCE_WEIGHTED: RelevanceWeightedInjector(),
            InjectionStrategy.CITATION_FOCUSED: CitationFocusedInjector()
        }
        
        # Strategy selection rules based on query characteristics
        self.strategy_rules = [
            {
                "condition": lambda pq, oc: pq.query_type == QueryType.CONSTITUTIONAL,
                "strategy": InjectionStrategy.HIERARCHICAL,
                "priority": 10
            },
            {
                "condition": lambda pq, oc: oc.citation_density > 0.7,
                "strategy": InjectionStrategy.CITATION_FOCUSED,
                "priority": 9
            },
            {
                "condition": lambda pq, oc: len(set(s.segment_type for s in oc.segments)) > 3,
                "strategy": InjectionStrategy.THEMATIC,
                "priority": 8
            },
            {
                "condition": lambda pq, oc: oc.diversity_score > 0.5,
                "strategy": InjectionStrategy.RELEVANCE_WEIGHTED,
                "priority": 7
            }
        ]
    
    def inject_context(
        self,
        query: str,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext,
        strategy: Optional[InjectionStrategy] = None,
        **kwargs
    ) -> InjectedContext:
        """
        Inject context using specified or auto-selected strategy.
        
        Args:
            query: Original user query
            processed_query: Processed query with metadata
            optimized_context: Optimized context segments
            strategy: Specific strategy to use (auto-select if None)
            
        Returns:
            InjectedContext with formatted prompt and metadata
        """
        
        # Auto-select strategy if not specified
        if strategy is None:
            strategy = self._select_strategy(processed_query, optimized_context)
        
        # Get appropriate injector
        injector = self.injectors.get(strategy)
        if not injector:
            logger.warning(f"Unknown strategy {strategy}, using hierarchical")
            injector = self.injectors[InjectionStrategy.HIERARCHICAL]
        
        logger.info(f"🎯 Using injection strategy: {strategy.value}")
        
        # Perform injection
        result = injector.inject_context(query, processed_query, optimized_context, **kwargs)
        
        logger.info(f"📊 Injected context: {result.total_context_tokens} tokens, "
                   f"{len(result.context_blocks)} blocks, "
                   f"coverage: {result.context_coverage_score:.2f}")
        
        return result
    
    def _select_strategy(
        self,
        processed_query: ProcessedQuery,
        optimized_context: OptimizedContext
    ) -> InjectionStrategy:
        """Automatically select the best injection strategy."""
        
        # Apply strategy selection rules
        applicable_rules = []
        for rule in self.strategy_rules:
            try:
                if rule["condition"](processed_query, optimized_context):
                    applicable_rules.append(rule)
            except Exception as e:
                logger.warning(f"Strategy rule evaluation failed: {e}")
        
        if applicable_rules:
            # Select highest priority applicable rule
            best_rule = max(applicable_rules, key=lambda r: r["priority"])
            return best_rule["strategy"]
        
        # Default to hierarchical strategy
        return InjectionStrategy.HIERARCHICAL
    
    def get_available_strategies(self) -> List[InjectionStrategy]:
        """Get list of available injection strategies."""
        return list(self.injectors.keys())
    
    def add_custom_injector(self, strategy: InjectionStrategy, injector: BaseContextInjector):
        """Add a custom context injector."""
        self.injectors[strategy] = injector
    
    def get_strategy_info(self) -> Dict[str, str]:
        """Get information about available strategies."""
        return {
            "hierarchical": "Organizes context by legal authority hierarchy (constitutional, statutory, case law)",
            "thematic": "Groups context by legal themes and concepts",
            "relevance_weighted": "Orders context by relevance scores with tiered presentation",
            "citation_focused": "Prioritizes segments with legal citations",
            "hybrid": "Combines multiple strategies based on context characteristics"
        }

def test_context_injection():
    """Test the context injection system."""
    print("🚀 Testing Context Injection Strategies...")
    print("=" * 50)
    
    # Import required components for testing
    from ..rag.query_processor import LegalQueryProcessor, QueryType
    from ..rag.context_optimizer import ContextSegment, ContextType, OptimizedContext
    
    # Create test data
    processor = LegalQueryProcessor()
    manager = ContextInjectionManager()
    
    # Test query
    test_query = "constitutional due process analysis in administrative proceedings"
    processed_query = processor.process_query(test_query)
    
    # Create mock optimized context
    mock_segments = [
        ContextSegment(
            text="Due process requires notice and opportunity to be heard before government action.",
            segment_type=ContextType.LEGAL_DOCTRINE,
            relevance_score=2.5,
            token_count=15,
            source_document="constitutional_law.txt",
            position_in_document=1,
            contains_citations=True,
            legal_concepts=["due_process"],
            query_term_matches=3,
            expansion_term_matches=2
        ),
        ContextSegment(
            text="Administrative agencies must follow procedural requirements in adjudications.",
            segment_type=ContextType.PROCEDURAL_RULE,
            relevance_score=1.8,
            token_count=12,
            source_document="admin_law.txt",
            position_in_document=2,
            contains_citations=False,
            legal_concepts=["administrative_law"],
            query_term_matches=2,
            expansion_term_matches=1
        )
    ]
    
    mock_context = OptimizedContext(
        segments=mock_segments,
        total_tokens=27,
        total_relevance=4.3,
        coverage_score=0.85,
        diversity_score=0.5,
        citation_density=0.5,
        concept_coverage={"due_process", "administrative_law"},
        optimization_strategy="balanced",
        query_coverage=0.75
    )
    
    # Test different strategies
    strategies = [
        InjectionStrategy.HIERARCHICAL,
        InjectionStrategy.THEMATIC,
        InjectionStrategy.RELEVANCE_WEIGHTED,
        InjectionStrategy.CITATION_FOCUSED
    ]
    
    for strategy in strategies:
        print(f"\n🔍 Testing {strategy.value} strategy:")
        
        try:
            result = manager.inject_context(
                test_query,
                processed_query,
                mock_context,
                strategy=strategy
            )
            
            print(f"✅ Success: {len(result.context_blocks)} blocks, {result.total_context_tokens} tokens")
            print(f"📄 Prompt preview: {result.injected_prompt[:200]}...")
            print(f"📊 Metadata: {result.metadata}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Test auto-strategy selection
    print(f"\n🎯 Testing auto-strategy selection:")
    auto_result = manager.inject_context(test_query, processed_query, mock_context)
    print(f"✅ Auto-selected: {auto_result.injection_strategy.value}")
    
    print(f"\n📋 Available strategies: {manager.get_available_strategies()}")
    print(f"\n✅ Context injection test completed!")

if __name__ == "__main__":
    test_context_injection()
