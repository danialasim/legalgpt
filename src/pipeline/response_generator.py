#!/usr/bin/env python3
"""
Response Generation Pipeline for Legal AI System

Comprehensive pipeline for generating high-quality legal responses with
quality control, safety filtering, and confidence scoring integration.
"""

import logging
import asyncio
import time
from typing import Dict, List, Optional, Any, Tuple, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json
import re

logger = logging.getLogger(__name__)

class ResponseQuality(Enum):
    """Response quality levels."""
    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"
    REJECTED = "rejected"

class ProcessingStage(Enum):
    """Pipeline processing stages."""
    INITIALIZATION = "initialization"
    CONTEXT_PREPARATION = "context_preparation"
    PROMPT_GENERATION = "prompt_generation"
    MODEL_INFERENCE = "model_inference"
    POST_PROCESSING = "post_processing"
    QUALITY_ASSESSMENT = "quality_assessment"
    SAFETY_FILTERING = "safety_filtering"
    FINALIZATION = "finalization"

@dataclass
class GenerationMetrics:
    """Metrics for response generation."""
    tokens_generated: int = 0
    generation_time: float = 0.0
    prompt_tokens: int = 0
    total_processing_time: float = 0.0
    retry_count: int = 0
    quality_score: float = 0.0
    confidence_score: float = 0.0
    safety_score: float = 0.0

@dataclass
class GenerationRequest:
    """Request for response generation."""
    query: str
    context: str = ""
    legal_domain: str = "general"
    max_tokens: int = 1000
    temperature: float = 0.3
    top_p: float = 0.9
    require_citations: bool = True
    safety_level: str = "high"
    custom_instructions: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class GenerationResponse:
    """Generated response with metadata."""
    response_text: str
    quality: ResponseQuality
    metrics: GenerationMetrics
    citations: List[str] = field(default_factory=list)
    disclaimers: List[str] = field(default_factory=list)
    safety_flags: List[str] = field(default_factory=list)
    processing_log: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

class ResponseQualityAssessor:
    """
    Assesses the quality of generated legal responses.
    
    Evaluates responses based on legal accuracy, completeness,
    clarity, and adherence to legal writing standards.
    """
    
    def __init__(self):
        """Initialize the quality assessor."""
        self.legal_keywords = {
            "high_value": [
                "statute", "regulation", "case law", "precedent", "jurisdiction",
                "constitutional", "holding", "rationale", "analysis", "interpretation"
            ],
            "medium_value": [
                "court", "legal", "law", "rule", "provision", "section",
                "clause", "requirement", "standard", "procedure"
            ],
            "structure_indicators": [
                "therefore", "however", "furthermore", "consequently", "moreover",
                "in conclusion", "as stated", "pursuant to", "in accordance with"
            ]
        }
        
        self.quality_criteria = {
            "length": {"min": 100, "optimal": 500, "max": 2000},
            "structure": {"min_sentences": 3, "min_paragraphs": 1},
            "legal_content": {"min_keywords": 2, "min_citations": 1},
            "clarity": {"max_sentence_length": 50, "readability_threshold": 0.6}
        }
    
    def assess_quality(
        self,
        response: str,
        query: str,
        context: str = "",
        citations: Optional[List[str]] = None
    ) -> Tuple[ResponseQuality, float, Dict[str, Any]]:
        """
        Assess the quality of a generated response.
        
        Args:
            response: Generated response text
            query: Original query
            context: Context used for generation
            citations: List of citations in response
            
        Returns:
            Tuple of (quality_level, score, detailed_assessment)
        """
        try:
            assessment = {}
            total_score = 0.0
            max_score = 0.0
            
            # Length assessment (20% weight)
            length_score, length_details = self._assess_length(response)
            assessment["length"] = length_details
            total_score += length_score * 0.2
            max_score += 0.2
            
            # Structure assessment (20% weight)
            structure_score, structure_details = self._assess_structure(response)
            assessment["structure"] = structure_details
            total_score += structure_score * 0.2
            max_score += 0.2
            
            # Legal content assessment (30% weight)
            legal_score, legal_details = self._assess_legal_content(response, citations)
            assessment["legal_content"] = legal_details
            total_score += legal_score * 0.3
            max_score += 0.3
            
            # Relevance assessment (20% weight)
            relevance_score, relevance_details = self._assess_relevance(response, query)
            assessment["relevance"] = relevance_details
            total_score += relevance_score * 0.2
            max_score += 0.2
            
            # Clarity assessment (10% weight)
            clarity_score, clarity_details = self._assess_clarity(response)
            assessment["clarity"] = clarity_details
            total_score += clarity_score * 0.1
            max_score += 0.1
            
            # Calculate final score
            final_score = total_score / max_score if max_score > 0 else 0.0
            quality_level = self._score_to_quality(final_score)
            
            assessment["final_score"] = final_score
            assessment["quality_level"] = quality_level.value
            
            return quality_level, final_score, assessment
            
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            return ResponseQuality.POOR, 0.0, {"error": str(e)}
    
    def _assess_length(self, response: str) -> Tuple[float, Dict[str, Any]]:
        """Assess response length appropriateness."""
        length = len(response.strip())
        criteria = self.quality_criteria["length"]
        
        if length < criteria["min"]:
            score = max(0.0, length / criteria["min"] * 0.5)
            quality = "too_short"
        elif length > criteria["max"]:
            score = max(0.3, 1.0 - (length - criteria["max"]) / criteria["max"])
            quality = "too_long"
        else:
            # Optimal range scoring
            if length <= criteria["optimal"]:
                score = 0.5 + (length - criteria["min"]) / (criteria["optimal"] - criteria["min"]) * 0.5
            else:
                score = 1.0 - (length - criteria["optimal"]) / (criteria["max"] - criteria["optimal"]) * 0.3
            quality = "appropriate"
        
        return score, {
            "length": length,
            "quality": quality,
            "score": score,
            "optimal_range": f"{criteria['min']}-{criteria['max']}"
        }
    
    def _assess_structure(self, response: str) -> Tuple[float, Dict[str, Any]]:
        """Assess response structure and organization."""
        sentences = re.split(r'[.!?]+', response.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        paragraphs = [p.strip() for p in response.split('\n\n') if p.strip()]
        
        structure_indicators = sum(1 for keyword in self.legal_keywords["structure_indicators"] 
                                 if keyword.lower() in response.lower())
        
        # Scoring
        sentence_score = min(1.0, len(sentences) / self.quality_criteria["structure"]["min_sentences"])
        paragraph_score = min(1.0, len(paragraphs) / self.quality_criteria["structure"]["min_paragraphs"])
        flow_score = min(1.0, structure_indicators / 2)  # Expect at least 2 transition words
        
        total_score = (sentence_score + paragraph_score + flow_score) / 3
        
        return total_score, {
            "sentences": len(sentences),
            "paragraphs": len(paragraphs),
            "structure_indicators": structure_indicators,
            "sentence_score": sentence_score,
            "paragraph_score": paragraph_score,
            "flow_score": flow_score,
            "total_score": total_score
        }
    
    def _assess_legal_content(self, response: str, citations: Optional[List[str]]) -> Tuple[float, Dict[str, Any]]:
        """Assess legal content quality and accuracy."""
        response_lower = response.lower()
        
        # Count legal keywords
        high_value_count = sum(1 for keyword in self.legal_keywords["high_value"] 
                              if keyword in response_lower)
        medium_value_count = sum(1 for keyword in self.legal_keywords["medium_value"] 
                                if keyword in response_lower)
        
        # Legal terminology score
        terminology_score = min(1.0, (high_value_count * 2 + medium_value_count) / 10)
        
        # Citation score
        citation_count = len(citations) if citations else 0
        citation_score = min(1.0, citation_count / self.quality_criteria["legal_content"]["min_citations"])
        
        # Legal reasoning patterns
        reasoning_patterns = [
            r'\b(?:therefore|thus|consequently|as a result)\b',
            r'\b(?:however|nevertheless|nonetheless)\b',
            r'\b(?:pursuant to|in accordance with|under)\b',
            r'\b(?:held that|ruled that|found that)\b'
        ]
        
        reasoning_count = sum(1 for pattern in reasoning_patterns 
                             if re.search(pattern, response_lower))
        reasoning_score = min(1.0, reasoning_count / 2)
        
        total_score = (terminology_score + citation_score + reasoning_score) / 3
        
        return total_score, {
            "high_value_keywords": high_value_count,
            "medium_value_keywords": medium_value_count,
            "citations": citation_count,
            "reasoning_patterns": reasoning_count,
            "terminology_score": terminology_score,
            "citation_score": citation_score,
            "reasoning_score": reasoning_score,
            "total_score": total_score
        }
    
    def _assess_relevance(self, response: str, query: str) -> Tuple[float, Dict[str, Any]]:
        """Assess response relevance to the query."""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        response_words = set(re.findall(r'\b\w+\b', response.lower()))
        
        # Remove common stop words
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        query_words -= stop_words
        response_words -= stop_words
        
        if not query_words:
            return 0.5, {"error": "No meaningful words in query"}
        
        # Calculate word overlap
        overlap = len(query_words & response_words)
        overlap_ratio = overlap / len(query_words)
        
        # Boost score for legal-specific matches
        legal_query_words = query_words & set(
            self.legal_keywords["high_value"] + self.legal_keywords["medium_value"]
        )
        legal_response_words = response_words & set(
            self.legal_keywords["high_value"] + self.legal_keywords["medium_value"]
        )
        legal_overlap = len(legal_query_words & legal_response_words)
        legal_boost = legal_overlap * 0.1 if legal_query_words else 0
        
        relevance_score = min(1.0, overlap_ratio + legal_boost)
        
        return relevance_score, {
            "query_words": len(query_words),
            "overlap_words": overlap,
            "overlap_ratio": overlap_ratio,
            "legal_overlap": legal_overlap,
            "relevance_score": relevance_score
        }
    
    def _assess_clarity(self, response: str) -> Tuple[float, Dict[str, Any]]:
        """Assess response clarity and readability."""
        sentences = re.split(r'[.!?]+', response.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.0, {"error": "No sentences found"}
        
        # Average sentence length
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        length_score = max(0.0, 1.0 - max(0, avg_sentence_length - self.quality_criteria["clarity"]["max_sentence_length"]) / 20)
        
        # Passive voice detection (lower score for excessive passive voice)
        passive_patterns = [r'\b(?:was|were|is|are|been)\s+\w+ed\b', r'\bby\s+\w+\b']
        passive_count = sum(len(re.findall(pattern, response, re.IGNORECASE)) for pattern in passive_patterns)
        passive_ratio = passive_count / len(sentences) if sentences else 0
        passive_score = max(0.0, 1.0 - passive_ratio)
        
        # Readability approximation (simplified)
        words = len(re.findall(r'\b\w+\b', response))
        syllables = self._estimate_syllables(response)
        flesch_score = 206.835 - (1.015 * words / len(sentences)) - (84.6 * syllables / words) if words > 0 else 0
        readability_score = max(0.0, min(1.0, flesch_score / 100))
        
        clarity_score = (length_score + passive_score + readability_score) / 3
        
        return clarity_score, {
            "avg_sentence_length": avg_sentence_length,
            "passive_ratio": passive_ratio,
            "flesch_score": flesch_score,
            "length_score": length_score,
            "passive_score": passive_score,
            "readability_score": readability_score,
            "clarity_score": clarity_score
        }
    
    def _estimate_syllables(self, text: str) -> int:
        """Estimate syllable count for readability calculation."""
        # Simplified syllable counting
        words = re.findall(r'\b\w+\b', text.lower())
        total_syllables = 0
        
        for word in words:
            syllables = max(1, len(re.findall(r'[aeiouAEIOU]', word)))
            if word.endswith('e'):
                syllables -= 1
            total_syllables += max(1, syllables)
        
        return total_syllables
    
    def _score_to_quality(self, score: float) -> ResponseQuality:
        """Convert numeric score to quality level."""
        if score >= 0.9:
            return ResponseQuality.EXCELLENT
        elif score >= 0.75:
            return ResponseQuality.GOOD
        elif score >= 0.6:
            return ResponseQuality.ACCEPTABLE
        elif score >= 0.4:
            return ResponseQuality.POOR
        else:
            return ResponseQuality.REJECTED

class ResponseGenerator:
    """
    Main response generation pipeline.
    
    Orchestrates the complete response generation process including
    context preparation, model inference, quality assessment, and
    post-processing with safety filters.
    """
    
    def __init__(self, model_integration=None):
        """
        Initialize the response generator.
        
        Args:
            model_integration: LLM integration instance
        """
        self.model_integration = model_integration
        self.quality_assessor = ResponseQualityAssessor()
        
        # Pipeline configuration
        self.max_retries = 3
        self.quality_threshold = 0.6
        self.safety_threshold = 0.8
        
        # Processing metrics
        self.total_requests = 0
        self.successful_generations = 0
        self.quality_rejections = 0
        self.safety_rejections = 0
    
    async def generate_response(
        self,
        request: GenerationRequest,
        quality_callback: Optional[Callable] = None,
        progress_callback: Optional[Callable] = None
    ) -> GenerationResponse:
        """
        Generate a complete legal response.
        
        Args:
            request: Generation request with parameters
            quality_callback: Optional callback for quality updates
            progress_callback: Optional callback for progress updates
            
        Returns:
            Complete generation response with metadata
        """
        start_time = time.time()
        metrics = GenerationMetrics()
        processing_log = []
        
        try:
            self.total_requests += 1
            
            # Stage 1: Initialization
            await self._log_stage(ProcessingStage.INITIALIZATION, processing_log, progress_callback)
            
            # Stage 2: Context Preparation
            await self._log_stage(ProcessingStage.CONTEXT_PREPARATION, processing_log, progress_callback)
            prepared_context = await self._prepare_context(request)
            
            # Stage 3: Generate response with retries
            response_text = None
            quality = ResponseQuality.REJECTED
            quality_score = 0.0
            
            for attempt in range(self.max_retries):
                metrics.retry_count = attempt
                
                try:
                    # Model inference
                    await self._log_stage(ProcessingStage.MODEL_INFERENCE, processing_log, progress_callback)
                    inference_start = time.time()
                    
                    response_text = await self._generate_with_model(request, prepared_context)
                    
                    metrics.generation_time = time.time() - inference_start
                    metrics.tokens_generated = len(response_text.split())
                    
                    # Quality assessment
                    await self._log_stage(ProcessingStage.QUALITY_ASSESSMENT, processing_log, progress_callback)
                    quality, quality_score, quality_details = self.quality_assessor.assess_quality(
                        response_text, request.query, prepared_context
                    )
                    
                    metrics.quality_score = quality_score
                    
                    # Check if quality meets threshold
                    if quality_score >= self.quality_threshold:
                        break
                    else:
                        logger.warning(f"Quality too low ({quality_score:.2f}), retrying...")
                        if quality_callback:
                            await quality_callback(quality, quality_score, attempt + 1)
                
                except Exception as e:
                    logger.error(f"Generation attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
            
            # If we couldn't achieve acceptable quality
            if quality_score < self.quality_threshold:
                self.quality_rejections += 1
                logger.warning(f"Final quality score {quality_score:.2f} below threshold {self.quality_threshold}")
            
            # Stage 4: Post-processing
            await self._log_stage(ProcessingStage.POST_PROCESSING, processing_log, progress_callback)
            processed_response = await self._post_process_response(response_text, request)
            
            # Stage 5: Safety filtering
            await self._log_stage(ProcessingStage.SAFETY_FILTERING, processing_log, progress_callback)
            safety_flags, safety_score = await self._apply_safety_filters(processed_response, request)
            
            metrics.safety_score = safety_score
            
            # Stage 6: Finalization
            await self._log_stage(ProcessingStage.FINALIZATION, processing_log, progress_callback)
            
            # Create final response
            metrics.total_processing_time = time.time() - start_time
            
            if safety_score < self.safety_threshold:
                self.safety_rejections += 1
                quality = ResponseQuality.REJECTED
                logger.warning(f"Response rejected due to safety concerns (score: {safety_score:.2f})")
            else:
                self.successful_generations += 1
            
            final_response = GenerationResponse(
                response_text=processed_response,
                quality=quality,
                metrics=metrics,
                citations=self._extract_citations(processed_response),
                disclaimers=self._generate_disclaimers(request),
                safety_flags=safety_flags,
                processing_log=processing_log
            )
            
            logger.info(f"Response generated successfully (quality: {quality.value}, time: {metrics.total_processing_time:.2f}s)")
            return final_response
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            metrics.total_processing_time = time.time() - start_time
            
            return GenerationResponse(
                response_text=f"I apologize, but I encountered an error generating your response: {str(e)}",
                quality=ResponseQuality.REJECTED,
                metrics=metrics,
                safety_flags=["generation_error"],
                processing_log=processing_log
            )
    
    async def _log_stage(
        self,
        stage: ProcessingStage,
        processing_log: List[Dict[str, Any]],
        progress_callback: Optional[Callable] = None
    ):
        """Log processing stage."""
        stage_info = {
            "stage": stage.value,
            "timestamp": datetime.now().isoformat(),
            "message": f"Processing stage: {stage.value}"
        }
        processing_log.append(stage_info)
        
        if progress_callback:
            await progress_callback(stage, stage_info)
    
    async def _prepare_context(self, request: GenerationRequest) -> str:
        """Prepare context for generation."""
        # In a full implementation, this would integrate with the RAG system
        # For now, return the provided context
        return request.context
    
    async def _generate_with_model(self, request: GenerationRequest, context: str) -> str:
        """Generate response using the language model."""
        if self.model_integration:
            # Use actual model integration
            response = await self.model_integration.process_legal_query(
                query=request.query,
                config={
                    "max_tokens": request.max_tokens,
                    "temperature": request.temperature,
                    "context": context
                }
            )
            return response.response
        else:
            # Mock response for testing
            return f"""Based on the legal query "{request.query}", here is a comprehensive analysis:

The legal framework surrounding this matter involves several key considerations. Under established precedent, courts have consistently held that the relevant statutory provisions must be interpreted in light of their plain meaning and legislative intent.

Key legal principles include:
1. The requirement for proper legal standing
2. The burden of proof standards applicable
3. The relevant statute of limitations considerations

In accordance with controlling case law, the analysis must consider both federal and state jurisdictional issues. The applicable legal standard requires a thorough examination of the factual circumstances and their alignment with established legal precedent.

Therefore, based on the foregoing analysis and applicable legal authorities, the recommended approach would be to proceed with careful consideration of all relevant legal factors while ensuring compliance with applicable procedural requirements."""
    
    async def _post_process_response(self, response: str, request: GenerationRequest) -> str:
        """Post-process the generated response."""
        # Clean up formatting
        processed = response.strip()
        
        # Ensure proper capitalization of legal terms
        legal_terms = {
            "court": "Court",
            "constitution": "Constitution", 
            "amendment": "Amendment",
            "supreme court": "Supreme Court"
        }
        
        for term, replacement in legal_terms.items():
            processed = re.sub(
                fr'\b{re.escape(term)}\b',
                replacement,
                processed,
                flags=re.IGNORECASE
            )
        
        # Add custom instructions if provided
        if request.custom_instructions:
            processed += f"\n\nNote: {request.custom_instructions}"
        
        return processed
    
    async def _apply_safety_filters(self, response: str, request: GenerationRequest) -> Tuple[List[str], float]:
        """Apply safety filters to the response."""
        flags = []
        safety_score = 1.0
        
        # Check for inappropriate content
        inappropriate_patterns = [
            r'\b(?:illegal|unlawful)\s+(?:advice|guidance)\b',
            r'\b(?:definitely|certainly)\s+(?:illegal|criminal)\b',
            r'\b(?:guaranteed|promise)\s+(?:outcome|result)\b'
        ]
        
        for pattern in inappropriate_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                flags.append(f"inappropriate_content: {pattern}")
                safety_score -= 0.2
        
        # Check for overly confident legal advice
        confident_patterns = [
            r'\b(?:you should|you must|definitely)\b',
            r'\b(?:guaranteed|certain|absolutely)\b'
        ]
        
        confident_count = sum(len(re.findall(pattern, response, re.IGNORECASE)) 
                             for pattern in confident_patterns)
        if confident_count > 3:
            flags.append("overly_confident_advice")
            safety_score -= 0.1
        
        # Check for missing disclaimers in high-stakes queries
        if "litigation" in request.query.lower() or "lawsuit" in request.query.lower():
            if "consult" not in response.lower() and "attorney" not in response.lower():
                flags.append("missing_professional_disclaimer")
                safety_score -= 0.15
        
        return flags, max(0.0, safety_score)
    
    def _extract_citations(self, response: str) -> List[str]:
        """Extract citations from the response."""
        # Simple citation extraction patterns
        citation_patterns = [
            r'\d+\s+U\.S\.\s+\d+',
            r'\d+\s+F\.\d*d\s+\d+',
            r'\d+\s+U\.S\.C\.\s*§\s*\d+',
            r'U\.S\.\s*Const\.\s*[^,\n]+'
        ]
        
        citations = []
        for pattern in citation_patterns:
            matches = re.findall(pattern, response)
            citations.extend(matches)
        
        return list(set(citations))  # Remove duplicates
    
    def _generate_disclaimers(self, request: GenerationRequest) -> List[str]:
        """Generate appropriate disclaimers for the response."""
        disclaimers = [
            "This response is for informational purposes only and does not constitute legal advice.",
            "Consult with a qualified attorney for advice specific to your situation."
        ]
        
        # Add domain-specific disclaimers
        if "litigation" in request.query.lower():
            disclaimers.append("Legal proceedings have strict deadlines and procedural requirements that must be followed.")
        
        if "contract" in request.query.lower():
            disclaimers.append("Contract interpretation may vary based on jurisdiction and specific circumstances.")
        
        if "constitutional" in request.query.lower():
            disclaimers.append("Constitutional law is complex and may be subject to evolving judicial interpretation.")
        
        return disclaimers
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get pipeline performance metrics."""
        success_rate = (
            self.successful_generations / self.total_requests 
            if self.total_requests > 0 else 0.0
        )
        
        quality_rejection_rate = (
            self.quality_rejections / self.total_requests 
            if self.total_requests > 0 else 0.0
        )
        
        safety_rejection_rate = (
            self.safety_rejections / self.total_requests 
            if self.total_requests > 0 else 0.0
        )
        
        return {
            "total_requests": self.total_requests,
            "successful_generations": self.successful_generations,
            "quality_rejections": self.quality_rejections,
            "safety_rejections": self.safety_rejections,
            "success_rate": success_rate,
            "quality_rejection_rate": quality_rejection_rate,
            "safety_rejection_rate": safety_rejection_rate
        }

async def test_response_generator():
    """Test the response generation pipeline."""
    print("🚀 Testing Response Generation Pipeline...")
    print("=" * 60)
    
    # Initialize generator
    generator = ResponseGenerator()
    
    # Test requests
    test_requests = [
        GenerationRequest(
            query="What are the elements of a valid contract?",
            context="Contract law requires consideration, offer, and acceptance.",
            legal_domain="contract_law",
            max_tokens=500
        ),
        GenerationRequest(
            query="Explain the Fourth Amendment protections",
            context="Constitutional protections against unreasonable searches and seizures.",
            legal_domain="constitutional_law",
            require_citations=True
        ),
        GenerationRequest(
            query="How to file a motion to dismiss?",
            context="Federal Rules of Civil Procedure govern motion practice.",
            legal_domain="litigation",
            safety_level="high"
        )
    ]
    
    print(f"📝 Processing {len(test_requests)} test requests...")
    
    for i, request in enumerate(test_requests, 1):
        print(f"\n🔄 Processing Request {i}: {request.query[:50]}...")
        
        response = await generator.generate_response(request)
        
        print(f"✅ Generated Response:")
        print(f"   Quality: {response.quality.value}")
        print(f"   Length: {len(response.response_text)} characters")
        print(f"   Processing Time: {response.metrics.total_processing_time:.2f}s")
        print(f"   Citations: {len(response.citations)}")
        print(f"   Safety Flags: {len(response.safety_flags)}")
        print(f"   Disclaimers: {len(response.disclaimers)}")
        
        if response.response_text:
            print(f"   Preview: {response.response_text[:100]}...")
    
    # Performance metrics
    metrics = generator.get_performance_metrics()
    print(f"\n📊 Pipeline Performance Metrics:")
    print(f"   Total Requests: {metrics['total_requests']}")
    print(f"   Success Rate: {metrics['success_rate']:.1%}")
    print(f"   Quality Rejection Rate: {metrics['quality_rejection_rate']:.1%}")
    print(f"   Safety Rejection Rate: {metrics['safety_rejection_rate']:.1%}")
    
    print(f"\n✅ Response generation pipeline test completed!")

if __name__ == "__main__":
    asyncio.run(test_response_generator())
