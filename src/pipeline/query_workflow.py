#!/usr/bin/env python3
"""
Query Processing Workflow for Legal RAG System

Implements comprehensive query processing workflow:
- Query classification and routing
- Legal domain detection
- Query optimization and expansion
- Context-aware preprocessing
"""

import logging
import asyncio
import time
import re
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class QueryType(Enum):
    """Types of legal queries."""
    FACTUAL = "factual"                    # Factual legal questions
    PROCEDURAL = "procedural"              # Legal procedures and processes
    INTERPRETIVE = "interpretive"          # Legal interpretation questions
    COMPARATIVE = "comparative"            # Comparative legal analysis
    RESEARCH = "research"                  # Legal research queries
    TRANSACTIONAL = "transactional"       # Transactional legal matters
    LITIGATION = "litigation"             # Litigation-related queries
    COMPLIANCE = "compliance"             # Compliance and regulatory queries
    GENERAL = "general"                   # General legal questions

class QueryComplexity(Enum):
    """Query complexity levels."""
    SIMPLE = "simple"          # Single concept, straightforward
    MODERATE = "moderate"      # Multiple concepts, some complexity
    COMPLEX = "complex"        # Many concepts, high complexity
    EXPERT = "expert"          # Highly specialized, expert-level

class LegalDomain(Enum):
    """Legal practice areas."""
    CONSTITUTIONAL = "constitutional"
    CONTRACT = "contract"
    TORT = "tort"
    CRIMINAL = "criminal"
    EMPLOYMENT = "employment"
    CORPORATE = "corporate"
    FAMILY = "family"
    PROPERTY = "property"
    TAX = "tax"
    IMMIGRATION = "immigration"
    INTELLECTUAL_PROPERTY = "intellectual_property"
    ENVIRONMENTAL = "environmental"
    HEALTHCARE = "healthcare"
    BANKRUPTCY = "bankruptcy"
    GENERAL = "general"

class ProcessingStrategy(Enum):
    """Query processing strategies."""
    STANDARD = "standard"          # Standard processing
    ENHANCED = "enhanced"          # Enhanced with expansion
    RESEARCH = "research"          # Research-focused processing
    QUICK = "quick"               # Quick/simple processing
    COMPREHENSIVE = "comprehensive" # Comprehensive analysis

@dataclass
class QueryMetadata:
    """Metadata about the query."""
    length: int = 0
    word_count: int = 0
    sentence_count: int = 0
    question_marks: int = 0
    legal_terms_count: int = 0
    citation_patterns: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)

@dataclass
class ProcessedQuery:
    """Processed query with analysis and optimization."""
    original_query: str
    processed_query: str
    query_type: QueryType
    complexity: QueryComplexity
    domain: LegalDomain
    strategy: ProcessingStrategy
    
    # Analysis results
    metadata: QueryMetadata
    confidence: float = 0.0
    
    # Processing information
    processing_time: float = 0.0
    optimization_applied: List[str] = field(default_factory=list)
    expansion_terms: List[str] = field(default_factory=list)
    
    # Context and routing
    routing_tier: str = "tier1"
    context_requirements: Dict[str, Any] = field(default_factory=dict)
    
    timestamp: datetime = field(default_factory=datetime.now)

class QueryClassifier:
    """Classifies legal queries by type, complexity, and domain."""
    
    def __init__(self):
        """Initialize the query classifier."""
        self.legal_terms = {
            "constitutional": [
                "constitution", "amendment", "bill of rights", "due process", 
                "equal protection", "first amendment", "fourth amendment", 
                "supreme court", "constitutional", "federal", "state power"
            ],
            "contract": [
                "contract", "agreement", "breach", "consideration", "offer", 
                "acceptance", "damages", "specific performance", "warranty", 
                "liability", "terms", "conditions"
            ],
            "tort": [
                "negligence", "liability", "damages", "injury", "wrongful", 
                "defamation", "privacy", "intentional tort", "strict liability", 
                "personal injury", "malpractice"
            ],
            "criminal": [
                "criminal", "felony", "misdemeanor", "arrest", "prosecution", 
                "defendant", "guilty", "sentence", "probation", "parole", 
                "evidence", "search", "seizure"
            ],
            "employment": [
                "employment", "workplace", "discrimination", "harassment", 
                "wages", "hours", "termination", "benefits", "labor", 
                "union", "workers compensation", "title vii"
            ],
            "corporate": [
                "corporation", "business", "securities", "merger", "acquisition", 
                "board", "directors", "shareholders", "sec", "compliance", 
                "governance", "fiduciary"
            ],
            "family": [
                "divorce", "custody", "child support", "alimony", "marriage", 
                "adoption", "domestic", "family court", "parental rights", 
                "guardianship"
            ],
            "property": [
                "property", "real estate", "deed", "title", "mortgage", 
                "landlord", "tenant", "lease", "zoning", "easement", 
                "foreclosure"
            ],
            "tax": [
                "tax", "irs", "deduction", "exemption", "audit", "penalty", 
                "estate tax", "income tax", "corporate tax", "tax code"
            ],
            "immigration": [
                "immigration", "visa", "citizen", "deportation", "asylum", 
                "green card", "naturalization", "border", "ice", "dhs"
            ]
        }
        
        self.query_type_patterns = {
            QueryType.FACTUAL: [
                "what is", "what are", "define", "definition", "meaning of",
                "what does", "explain", "describe"
            ],
            QueryType.PROCEDURAL: [
                "how to", "what is the process", "procedure for", "steps to",
                "how do i", "what are the requirements", "filing"
            ],
            QueryType.INTERPRETIVE: [
                "interpret", "interpretation", "means", "court held",
                "ruling", "decision", "opinion", "analysis"
            ],
            QueryType.COMPARATIVE: [
                "compare", "difference between", "versus", "vs", "rather than",
                "instead of", "alternative", "option"
            ],
            QueryType.RESEARCH: [
                "research", "cases about", "law on", "precedent", "authority",
                "statute", "regulation", "rule"
            ],
            QueryType.COMPLIANCE: [
                "comply", "compliance", "requirement", "regulation", "must",
                "obligation", "duty", "standard"
            ]
        }
        
        self.complexity_indicators = {
            QueryComplexity.SIMPLE: {
                "max_words": 10,
                "max_concepts": 1,
                "indicators": ["what is", "define", "simple"]
            },
            QueryComplexity.MODERATE: {
                "max_words": 25,
                "max_concepts": 3,
                "indicators": ["how", "when", "where", "process"]
            },
            QueryComplexity.COMPLEX: {
                "max_words": 50,
                "max_concepts": 5,
                "indicators": ["analysis", "comparison", "multiple", "complex"]
            },
            QueryComplexity.EXPERT: {
                "max_words": float('inf'),
                "max_concepts": float('inf'),
                "indicators": ["constitutional analysis", "precedential", "appellate"]
            }
        }
    
    async def classify_query(self, query: str) -> Tuple[QueryType, QueryComplexity, LegalDomain]:
        """
        Classify a query by type, complexity, and domain.
        
        Args:
            query: The query to classify
            
        Returns:
            Tuple of (query_type, complexity, domain)
        """
        query_lower = query.lower()
        
        # Classify query type
        query_type = self._classify_type(query_lower)
        
        # Determine complexity
        complexity = self._determine_complexity(query, query_lower)
        
        # Identify domain
        domain = self._identify_domain(query_lower)
        
        return query_type, complexity, domain
    
    def _classify_type(self, query_lower: str) -> QueryType:
        """Classify the query type."""
        type_scores = {}
        
        for query_type, patterns in self.query_type_patterns.items():
            score = 0
            for pattern in patterns:
                if pattern in query_lower:
                    score += 1
            type_scores[query_type] = score
        
        # Return type with highest score, default to GENERAL
        if type_scores and max(type_scores.values()) > 0:
            return max(type_scores, key=type_scores.get)
        
        return QueryType.GENERAL
    
    def _determine_complexity(self, query: str, query_lower: str) -> QueryComplexity:
        """Determine query complexity."""
        word_count = len(query.split())
        concept_count = len([term for terms in self.legal_terms.values() for term in terms if term in query_lower])
        
        for complexity, criteria in self.complexity_indicators.items():
            if (word_count <= criteria["max_words"] and 
                concept_count <= criteria["max_concepts"]):
                # Check for specific indicators
                if any(indicator in query_lower for indicator in criteria["indicators"]):
                    return complexity
        
        # Default based on word count
        if word_count <= 10:
            return QueryComplexity.SIMPLE
        elif word_count <= 25:
            return QueryComplexity.MODERATE
        elif word_count <= 50:
            return QueryComplexity.COMPLEX
        else:
            return QueryComplexity.EXPERT
    
    def _identify_domain(self, query_lower: str) -> LegalDomain:
        """Identify the legal domain."""
        domain_scores = {}
        
        for domain_name, terms in self.legal_terms.items():
            score = sum(1 for term in terms if term in query_lower)
            if score > 0:
                domain_scores[domain_name] = score
        
        if domain_scores:
            best_domain = max(domain_scores, key=domain_scores.get)
            # Map to enum
            domain_mapping = {
                "constitutional": LegalDomain.CONSTITUTIONAL,
                "contract": LegalDomain.CONTRACT,
                "tort": LegalDomain.TORT,
                "criminal": LegalDomain.CRIMINAL,
                "employment": LegalDomain.EMPLOYMENT,
                "corporate": LegalDomain.CORPORATE,
                "family": LegalDomain.FAMILY,
                "property": LegalDomain.PROPERTY,
                "tax": LegalDomain.TAX,
                "immigration": LegalDomain.IMMIGRATION
            }
            return domain_mapping.get(best_domain, LegalDomain.GENERAL)
        
        return LegalDomain.GENERAL

class QueryOptimizer:
    """Optimizes queries for better retrieval and processing."""
    
    def __init__(self):
        """Initialize the query optimizer."""
        self.legal_synonyms = {
            "contract": ["agreement", "deal", "arrangement", "pact"],
            "lawsuit": ["litigation", "case", "suit", "action"],
            "damages": ["compensation", "remedy", "relief", "restitution"],
            "rights": ["entitlements", "privileges", "freedoms", "liberties"],
            "law": ["statute", "regulation", "rule", "code"],
            "court": ["tribunal", "judiciary", "bench", "forum"]
        }
        
        self.expansion_terms = {
            "constitutional": ["bill of rights", "due process", "equal protection"],
            "contract": ["offer", "acceptance", "consideration", "breach"],
            "tort": ["negligence", "liability", "damages", "duty"],
            "criminal": ["mens rea", "actus reus", "beyond reasonable doubt"],
            "employment": ["discrimination", "harassment", "wrongful termination"]
        }
        
        self.stop_words = {
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "can", "about", "of", "in", "on",
            "at", "to", "for", "with", "by"
        }
    
    async def optimize_query(
        self,
        query: str,
        domain: LegalDomain,
        strategy: ProcessingStrategy = ProcessingStrategy.STANDARD
    ) -> Tuple[str, List[str], List[str]]:
        """
        Optimize a query for better retrieval.
        
        Args:
            query: Original query
            domain: Legal domain
            strategy: Processing strategy
            
        Returns:
            Tuple of (optimized_query, optimization_applied, expansion_terms)
        """
        optimized_query = query.strip()
        optimizations = []
        expansion_terms = []
        
        # Apply strategy-specific optimizations
        if strategy == ProcessingStrategy.ENHANCED:
            optimized_query, opt, exp = await self._apply_enhanced_optimization(optimized_query, domain)
            optimizations.extend(opt)
            expansion_terms.extend(exp)
        
        elif strategy == ProcessingStrategy.RESEARCH:
            optimized_query, opt, exp = await self._apply_research_optimization(optimized_query, domain)
            optimizations.extend(opt)
            expansion_terms.extend(exp)
        
        elif strategy == ProcessingStrategy.COMPREHENSIVE:
            optimized_query, opt, exp = await self._apply_comprehensive_optimization(optimized_query, domain)
            optimizations.extend(opt)
            expansion_terms.extend(exp)
        
        # Apply standard optimizations
        optimized_query, std_opt = await self._apply_standard_optimization(optimized_query)
        optimizations.extend(std_opt)
        
        return optimized_query, optimizations, expansion_terms
    
    async def _apply_standard_optimization(self, query: str) -> Tuple[str, List[str]]:
        """Apply standard query optimizations."""
        optimizations = []
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query.strip())
        optimizations.append("whitespace_normalization")
        
        # Expand common legal abbreviations
        abbreviations = {
            "w/": "with",
            "w/o": "without",
            "vs": "versus",
            "v.": "versus",
            "&": "and",
            "etc.": "et cetera"
        }
        
        for abbr, expansion in abbreviations.items():
            if abbr in query:
                query = query.replace(abbr, expansion)
                optimizations.append(f"abbreviation_expansion_{abbr}")
        
        # Correct common legal term variations
        corrections = {
            "judgement": "judgment",
            "licence": "license",
            "defence": "defense"
        }
        
        for incorrect, correct in corrections.items():
            if incorrect in query.lower():
                query = re.sub(re.escape(incorrect), correct, query, flags=re.IGNORECASE)
                optimizations.append(f"spelling_correction_{incorrect}")
        
        return query, optimizations
    
    async def _apply_enhanced_optimization(self, query: str, domain: LegalDomain) -> Tuple[str, List[str], List[str]]:
        """Apply enhanced optimizations with domain-specific expansion."""
        optimizations = []
        expansion_terms = []
        
        domain_key = domain.value
        if domain_key in self.expansion_terms:
            # Add relevant domain terms
            relevant_terms = self.expansion_terms[domain_key]
            expansion_terms.extend(relevant_terms)
            
            # Selectively add terms that relate to the query
            query_words = set(query.lower().split())
            for term in relevant_terms:
                if any(word in query_words for word in term.split()):
                    query += f" {term}"
                    optimizations.append(f"domain_expansion_{term}")
        
        return query, optimizations, expansion_terms
    
    async def _apply_research_optimization(self, query: str, domain: LegalDomain) -> Tuple[str, List[str], List[str]]:
        """Apply research-focused optimizations."""
        optimizations = []
        expansion_terms = []
        
        # Add research-specific terms
        research_terms = ["case law", "precedent", "statute", "regulation", "authority"]
        query_lower = query.lower()
        
        for term in research_terms:
            if term not in query_lower:
                expansion_terms.append(term)
        
        # Add citation-related terms
        if "cite" not in query_lower and "citation" not in query_lower:
            expansion_terms.append("citation")
        
        optimizations.append("research_term_expansion")
        return query, optimizations, expansion_terms
    
    async def _apply_comprehensive_optimization(self, query: str, domain: LegalDomain) -> Tuple[str, List[str], List[str]]:
        """Apply comprehensive optimizations with full expansion."""
        optimizations = []
        expansion_terms = []
        
        # Apply enhanced optimization first
        query, enh_opt, enh_exp = await self._apply_enhanced_optimization(query, domain)
        optimizations.extend(enh_opt)
        expansion_terms.extend(enh_exp)
        
        # Apply research optimization
        query, res_opt, res_exp = await self._apply_research_optimization(query, domain)
        optimizations.extend(res_opt)
        expansion_terms.extend(res_exp)
        
        # Add synonyms for key terms
        query_words = query.lower().split()
        for word in query_words:
            if word in self.legal_synonyms:
                synonyms = self.legal_synonyms[word]
                expansion_terms.extend(synonyms[:2])  # Add top 2 synonyms
                optimizations.append(f"synonym_expansion_{word}")
        
        return query, optimizations, expansion_terms

class QueryRouter:
    """Routes queries to appropriate processing tiers and strategies."""
    
    def __init__(self):
        """Initialize the query router."""
        self.tier_criteria = {
            "tier1": {
                "complexity": [QueryComplexity.SIMPLE, QueryComplexity.MODERATE],
                "types": [QueryType.FACTUAL, QueryType.PROCEDURAL, QueryType.GENERAL],
                "max_processing_time": 5.0
            },
            "tier2": {
                "complexity": [QueryComplexity.COMPLEX, QueryComplexity.EXPERT],
                "types": [QueryType.INTERPRETIVE, QueryType.COMPARATIVE, QueryType.RESEARCH, QueryType.LITIGATION],
                "max_processing_time": 15.0
            },
            "tier3": {
                "complexity": [QueryComplexity.EXPERT],
                "types": [QueryType.RESEARCH, QueryType.LITIGATION, QueryType.COMPLIANCE],
                "max_processing_time": 30.0
            }
        }
        
        self.strategy_mapping = {
            (QueryType.FACTUAL, QueryComplexity.SIMPLE): ProcessingStrategy.QUICK,
            (QueryType.PROCEDURAL, QueryComplexity.SIMPLE): ProcessingStrategy.STANDARD,
            (QueryType.RESEARCH, QueryComplexity.COMPLEX): ProcessingStrategy.RESEARCH,
            (QueryType.INTERPRETIVE, QueryComplexity.EXPERT): ProcessingStrategy.COMPREHENSIVE,
            (QueryType.COMPARATIVE, QueryComplexity.COMPLEX): ProcessingStrategy.ENHANCED
        }
    
    async def route_query(
        self,
        query_type: QueryType,
        complexity: QueryComplexity,
        domain: LegalDomain
    ) -> Tuple[str, ProcessingStrategy]:
        """
        Route query to appropriate tier and strategy.
        
        Args:
            query_type: Type of query
            complexity: Query complexity
            domain: Legal domain
            
        Returns:
            Tuple of (tier, processing_strategy)
        """
        # Determine tier
        tier = "tier1"  # Default
        
        for tier_name, criteria in self.tier_criteria.items():
            if (complexity in criteria["complexity"] and 
                query_type in criteria["types"]):
                tier = tier_name
                break
        
        # Determine strategy
        strategy_key = (query_type, complexity)
        strategy = self.strategy_mapping.get(strategy_key, ProcessingStrategy.STANDARD)
        
        # Adjust for domain-specific requirements
        if domain in [LegalDomain.CONSTITUTIONAL, LegalDomain.CORPORATE]:
            if complexity in [QueryComplexity.COMPLEX, QueryComplexity.EXPERT]:
                strategy = ProcessingStrategy.COMPREHENSIVE
                tier = "tier2" if tier == "tier1" else tier
        
        return tier, strategy

class QueryWorkflowProcessor:
    """
    Main query processing workflow orchestrator.
    
    Integrates classification, optimization, and routing for complete
    query preprocessing before retrieval and generation.
    """
    
    def __init__(self):
        """Initialize the workflow processor."""
        self.classifier = QueryClassifier()
        self.optimizer = QueryOptimizer()
        self.router = QueryRouter()
        
        # Processing statistics
        self.processing_stats = {
            "total_queries": 0,
            "processing_times": [],
            "domain_distribution": {},
            "complexity_distribution": {},
            "type_distribution": {}
        }
    
    async def process_query(self, query: str) -> ProcessedQuery:
        """
        Process a query through the complete workflow.
        
        Args:
            query: The query to process
            
        Returns:
            ProcessedQuery with complete analysis and optimization
        """
        start_time = time.time()
        
        # Step 1: Basic validation
        if not query or len(query.strip()) < 3:
            raise ValueError("Query too short or empty")
        
        # Step 2: Analyze metadata
        metadata = await self._analyze_metadata(query)
        
        # Step 3: Classify query
        query_type, complexity, domain = await self.classifier.classify_query(query)
        
        # Step 4: Route query
        tier, strategy = await self.router.route_query(query_type, complexity, domain)
        
        # Step 5: Optimize query
        optimized_query, optimizations, expansion_terms = await self.optimizer.optimize_query(
            query, domain, strategy
        )
        
        # Step 6: Calculate confidence
        confidence = await self._calculate_confidence(query, metadata, query_type, complexity)
        
        # Step 7: Determine context requirements
        context_requirements = await self._determine_context_requirements(
            query_type, complexity, domain, strategy
        )
        
        processing_time = time.time() - start_time
        
        # Create processed query
        processed_query = ProcessedQuery(
            original_query=query,
            processed_query=optimized_query,
            query_type=query_type,
            complexity=complexity,
            domain=domain,
            strategy=strategy,
            metadata=metadata,
            confidence=confidence,
            processing_time=processing_time,
            optimization_applied=optimizations,
            expansion_terms=expansion_terms,
            routing_tier=tier,
            context_requirements=context_requirements
        )
        
        # Update statistics
        await self._update_stats(processed_query)
        
        logger.info(
            f"Query processed: {query_type.value}/{complexity.value}/{domain.value} "
            f"-> {tier}/{strategy.value} ({processing_time:.3f}s)"
        )
        
        return processed_query
    
    async def _analyze_metadata(self, query: str) -> QueryMetadata:
        """Analyze query metadata."""
        # Basic text metrics
        length = len(query)
        words = query.split()
        word_count = len(words)
        sentence_count = query.count('.') + query.count('?') + query.count('!')
        question_marks = query.count('?')
        
        # Legal terms count
        query_lower = query.lower()
        legal_terms_count = 0
        for terms_list in self.classifier.legal_terms.values():
            legal_terms_count += sum(1 for term in terms_list if term in query_lower)
        
        # Citation patterns
        citation_patterns = []
        citation_regex = [
            r'\d+\s+[A-Z][a-z]+\s+\d+',  # Basic case citation
            r'\d+\s+U\.?S\.?\s+\d+',     # U.S. Supreme Court
            r'\d+\s+F\.\d*d?\s+\d+',     # Federal courts
            r'\d+\s+USC\s+\d+',          # U.S. Code
        ]
        
        for pattern in citation_regex:
            matches = re.findall(pattern, query)
            citation_patterns.extend(matches)
        
        # Extract entities (simple approach)
        entities = []
        # Look for capitalized words that might be entities
        entity_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        potential_entities = re.findall(entity_pattern, query)
        entities.extend(potential_entities[:5])  # Limit to 5
        
        # Extract keywords (remove stop words)
        keywords = [
            word.lower() for word in words 
            if word.lower() not in self.optimizer.stop_words and len(word) > 3
        ][:10]  # Limit to 10
        
        return QueryMetadata(
            length=length,
            word_count=word_count,
            sentence_count=max(sentence_count, 1),
            question_marks=question_marks,
            legal_terms_count=legal_terms_count,
            citation_patterns=citation_patterns,
            entities=entities,
            keywords=keywords
        )
    
    async def _calculate_confidence(
        self,
        query: str,
        metadata: QueryMetadata,
        query_type: QueryType,
        complexity: QueryComplexity
    ) -> float:
        """Calculate confidence in query processing."""
        confidence_factors = []
        
        # Length factor
        if 10 <= metadata.word_count <= 50:
            confidence_factors.append(0.9)
        elif 5 <= metadata.word_count <= 100:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        # Legal terms factor
        if metadata.legal_terms_count > 0:
            confidence_factors.append(min(0.9, 0.5 + metadata.legal_terms_count * 0.1))
        else:
            confidence_factors.append(0.6)
        
        # Query type factor
        type_confidence = {
            QueryType.FACTUAL: 0.9,
            QueryType.PROCEDURAL: 0.8,
            QueryType.INTERPRETIVE: 0.7,
            QueryType.RESEARCH: 0.8,
            QueryType.GENERAL: 0.6
        }
        confidence_factors.append(type_confidence.get(query_type, 0.6))
        
        # Complexity factor
        complexity_confidence = {
            QueryComplexity.SIMPLE: 0.9,
            QueryComplexity.MODERATE: 0.8,
            QueryComplexity.COMPLEX: 0.7,
            QueryComplexity.EXPERT: 0.6
        }
        confidence_factors.append(complexity_confidence.get(complexity, 0.6))
        
        # Calculate weighted average
        return sum(confidence_factors) / len(confidence_factors)
    
    async def _determine_context_requirements(
        self,
        query_type: QueryType,
        complexity: QueryComplexity,
        domain: LegalDomain,
        strategy: ProcessingStrategy
    ) -> Dict[str, Any]:
        """Determine context requirements for the query."""
        requirements = {
            "min_documents": 3,
            "max_documents": 10,
            "relevance_threshold": 0.7,
            "include_citations": True,
            "context_window": 1000,
            "domain_filter": True
        }
        
        # Adjust based on complexity
        if complexity == QueryComplexity.EXPERT:
            requirements.update({
                "min_documents": 5,
                "max_documents": 15,
                "relevance_threshold": 0.6,
                "context_window": 1500
            })
        elif complexity == QueryComplexity.SIMPLE:
            requirements.update({
                "min_documents": 2,
                "max_documents": 5,
                "relevance_threshold": 0.8,
                "context_window": 500
            })
        
        # Adjust based on query type
        if query_type == QueryType.RESEARCH:
            requirements.update({
                "max_documents": 20,
                "include_citations": True,
                "context_window": 2000
            })
        elif query_type == QueryType.FACTUAL:
            requirements.update({
                "max_documents": 5,
                "relevance_threshold": 0.8
            })
        
        # Adjust based on strategy
        if strategy == ProcessingStrategy.COMPREHENSIVE:
            requirements.update({
                "max_documents": 25,
                "context_window": 2500
            })
        elif strategy == ProcessingStrategy.QUICK:
            requirements.update({
                "max_documents": 3,
                "context_window": 300
            })
        
        return requirements
    
    async def _update_stats(self, processed_query: ProcessedQuery):
        """Update processing statistics."""
        self.processing_stats["total_queries"] += 1
        self.processing_stats["processing_times"].append(processed_query.processing_time)
        
        # Update distributions
        domain = processed_query.domain.value
        self.processing_stats["domain_distribution"][domain] = (
            self.processing_stats["domain_distribution"].get(domain, 0) + 1
        )
        
        complexity = processed_query.complexity.value
        self.processing_stats["complexity_distribution"][complexity] = (
            self.processing_stats["complexity_distribution"].get(complexity, 0) + 1
        )
        
        query_type = processed_query.query_type.value
        self.processing_stats["type_distribution"][query_type] = (
            self.processing_stats["type_distribution"].get(query_type, 0) + 1
        )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        stats = self.processing_stats.copy()
        
        if stats["processing_times"]:
            stats["avg_processing_time"] = sum(stats["processing_times"]) / len(stats["processing_times"])
            stats["max_processing_time"] = max(stats["processing_times"])
            stats["min_processing_time"] = min(stats["processing_times"])
        
        return stats

# Testing and demonstration
async def test_query_workflow():
    """Test the query processing workflow."""
    print("\n🎯 QUERY PROCESSING WORKFLOW TEST")
    print("=" * 50)
    
    processor = QueryWorkflowProcessor()
    
    test_queries = [
        "What are the constitutional rights under the Fourth Amendment?",
        "How do I file for divorce in California?",
        "Contract breach remedies and damages calculation methods",
        "Supreme Court precedent on employment discrimination",
        "Define negligence in tort law",
        "Corporate merger approval process and SEC requirements"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🔍 Test {i}: Processing query")
        print(f"Query: {query}")
        
        try:
            processed = await processor.process_query(query)
            
            print(f"\n📊 Analysis Results:")
            print(f"   Type: {processed.query_type.value}")
            print(f"   Complexity: {processed.complexity.value}")
            print(f"   Domain: {processed.domain.value}")
            print(f"   Strategy: {processed.strategy.value}")
            print(f"   Tier: {processed.routing_tier}")
            print(f"   Confidence: {processed.confidence:.2f}")
            print(f"   Processing time: {processed.processing_time:.3f}s")
            
            print(f"\n🔧 Optimizations:")
            print(f"   Applied: {processed.optimization_applied}")
            print(f"   Expansion terms: {processed.expansion_terms}")
            print(f"   Optimized query: {processed.processed_query}")
            
            print(f"\n📋 Metadata:")
            print(f"   Words: {processed.metadata.word_count}")
            print(f"   Legal terms: {processed.metadata.legal_terms_count}")
            print(f"   Keywords: {processed.metadata.keywords[:5]}")
            
        except Exception as e:
            print(f"❌ Error processing query: {e}")
    
    print(f"\n📈 Processing Statistics:")
    stats = processor.get_processing_stats()
    print(f"   Total queries: {stats['total_queries']}")
    print(f"   Avg processing time: {stats.get('avg_processing_time', 0):.3f}s")
    print(f"   Domain distribution: {stats['domain_distribution']}")
    print(f"   Complexity distribution: {stats['complexity_distribution']}")
    
    print("\n✅ Query workflow testing completed!")

if __name__ == "__main__":
    asyncio.run(test_query_workflow())
