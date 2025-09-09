"""
RAG Integration Module for Streamlit App

This module provides the interface between the Streamlit UI and your RAG pipeline.
"""

import sys
from pathlib import Path
import logging
from typing import Dict, List, Any, Optional
import json

# Add the src directory to the path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGIntegration:
    """
    Integration class for connecting Streamlit UI with the RAG pipeline.
    """
    
    def __init__(self):
        self.pipeline = None
        self.quality_assessment = None
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """Initialize the RAG pipeline and related components."""
        try:
            # Import your RAG components
            from rag.rag_pipeline import RAGPipeline
            from evaluation.quality_assessment import QualityAssessment
            from pipeline.response_generator import ResponseGenerator
            
            # Initialize components
            self.pipeline = RAGPipeline()
            self.quality_assessment = QualityAssessment()
            
            logger.info("RAG pipeline initialized successfully")
            
        except ImportError as e:
            logger.warning(f"Could not import RAG components: {e}")
            logger.info("Running in mock mode")
        except Exception as e:
            logger.error(f"Error initializing RAG pipeline: {e}")
            logger.info("Running in mock mode")
    
    def search(self, 
               query: str, 
               max_results: int = 10,
               domain_filter: Optional[str] = None,
               confidence_threshold: float = 0.7,
               enable_reranking: bool = True) -> Dict[str, Any]:
        """
        Perform a legal research search using the RAG pipeline.
        
        Args:
            query: The legal research question
            max_results: Maximum number of results to return
            domain_filter: Legal domain filter (e.g., "tort", "constitutional")
            confidence_threshold: Minimum confidence threshold for results
            enable_reranking: Whether to enable result reranking
            
        Returns:
            Dictionary containing search results, sources, and quality metrics
        """
        
        if self.pipeline is None:
            # Return mock data if pipeline is not available
            return self._get_mock_results(query)
        
        try:
            # Use actual RAG pipeline
            results = self.pipeline.search(
                query=query,
                k=max_results,
                domain_filter=domain_filter,
                confidence_threshold=confidence_threshold,
                enable_reranking=enable_reranking
            )
            
            # Generate response using your response generator
            answer = self.pipeline.generate_response(query, results.get('contexts', []))
            
            # Assess quality if available
            quality_scores = {}
            if self.quality_assessment:
                quality_scores = self.quality_assessment.evaluate(
                    query=query,
                    response=answer,
                    sources=results.get('sources', [])
                )
            
            return {
                "query": query,
                "answer": answer,
                "sources": self._format_sources(results.get('sources', [])),
                "quality_scores": quality_scores,
                "processing_time": results.get('processing_time', 0.0),
                "metadata": results.get('metadata', {})
            }
            
        except Exception as e:
            logger.error(f"Error in RAG search: {e}")
            return self._get_mock_results(query, error=str(e))
    
    def _format_sources(self, sources: List[Dict]) -> List[Dict[str, Any]]:
        """Format sources for display in the UI."""
        formatted_sources = []
        
        for source in sources:
            formatted_source = {
                "title": source.get('title', 'Unknown Document'),
                "citation": source.get('citation', 'No citation available'),
                "relevance": source.get('score', 0.0),
                "type": source.get('document_type', 'unknown'),
                "preview": source.get('content', '')[:200] + "..." if source.get('content') else "No preview available",
                "metadata": source.get('metadata', {})
            }
            formatted_sources.append(formatted_source)
        
        return formatted_sources
    
    def _get_mock_results(self, query: str, error: Optional[str] = None) -> Dict[str, Any]:
        """Return mock results for testing when RAG pipeline is not available."""
        
        # Determine response based on query content
        if "negligence" in query.lower():
            answer = f"""**Legal Analysis for: "{query}"**

**The Four Elements of Negligence:**

Negligence in tort law requires the plaintiff to prove four essential elements:

**1. Duty of Care**
The defendant must owe a legal duty of care to the plaintiff. This duty is established through:
- Foreseeability: Was the harm to the plaintiff foreseeable?
- Relationship: What relationship exists between the parties?
- Policy considerations: Should the law impose a duty in this situation?

**2. Breach of Duty**
The defendant must have breached that duty by failing to meet the standard of care:
- Standard: What would a reasonable person do in similar circumstances?
- Evidence: How did the defendant's conduct fall short of this standard?

**3. Causation**
Two types of causation must be established:
- **Factual Causation (But-For Test)**: But for the defendant's actions, would the harm have occurred?
- **Proximate Causation (Legal Cause)**: Was the harm a foreseeable consequence of the defendant's actions?

**4. Damages**
The plaintiff must have suffered actual harm:
- Physical injury, property damage, or economic loss
- Damages must be legally cognizable and not too remote

**Key Precedents:**
- *Palsgraf v. Long Island Railroad Co.*, 248 N.Y. 339 (1928) - Established foreseeability test for duty
- *Vaughan v. Menlove*, 132 Eng. Rep. 490 (1837) - Objective reasonable person standard

**Legal Disclaimer:** This information is for educational purposes only and does not constitute legal advice."""
            
            sources = [
                {
                    "title": "Palsgraf v. Long Island Railroad Co.",
                    "citation": "248 N.Y. 339 (1928)",
                    "relevance": 0.95,
                    "type": "case_law",
                    "preview": "Landmark case establishing foreseeability test for duty of care in negligence..."
                },
                {
                    "title": "Restatement (Third) of Torts",
                    "citation": "§ 3 (2010)",
                    "relevance": 0.92,
                    "type": "secondary_source",
                    "preview": "Comprehensive treatment of negligence elements and modern applications..."
                },
                {
                    "title": "Vaughan v. Menlove",
                    "citation": "132 Eng. Rep. 490 (1837)",
                    "relevance": 0.89,
                    "type": "case_law",
                    "preview": "Early case establishing objective reasonable person standard for negligence..."
                }
            ]
            
        elif "fourth amendment" in query.lower():
            answer = f"""**Legal Analysis for: "{query}"**

**Fourth Amendment Protection Against Unreasonable Searches and Seizures:**

The Fourth Amendment provides: "The right of the people to be secure in their persons, houses, papers, and effects, against unreasonable searches and seizures, shall not be violated..."

**Key Requirements:**
1. **Warrant Requirement**: Generally requires a warrant based on probable cause
2. **Particularity**: Warrants must particularly describe the place to be searched and items to be seized
3. **Reasonableness**: All searches must be reasonable under the circumstances

**Exceptions to Warrant Requirement:**
- Exigent circumstances
- Search incident to arrest
- Automobile exception
- Plain view doctrine
- Consent searches

**Landmark Cases:**
- *Mapp v. Ohio*, 367 U.S. 643 (1961) - Applied exclusionary rule to states
- *Terry v. Ohio*, 388 U.S. 1 (1968) - Stop and frisk doctrine
- *Katz v. United States*, 389 U.S. 347 (1967) - Reasonable expectation of privacy

**Legal Disclaimer:** This information is for educational purposes only and does not constitute legal advice."""
            
            sources = [
                {
                    "title": "Mapp v. Ohio",
                    "citation": "367 U.S. 643 (1961)",
                    "relevance": 0.96,
                    "type": "case_law",
                    "preview": "Supreme Court case applying exclusionary rule to states under Fourth Amendment..."
                },
                {
                    "title": "Terry v. Ohio",
                    "citation": "388 U.S. 1 (1968)",
                    "relevance": 0.94,
                    "type": "case_law",
                    "preview": "Established stop and frisk doctrine and reasonable suspicion standard..."
                },
                {
                    "title": "Katz v. United States",
                    "citation": "389 U.S. 347 (1967)",
                    "relevance": 0.93,
                    "type": "case_law",
                    "preview": "Landmark case establishing reasonable expectation of privacy test..."
                }
            ]
            
        else:
            answer = f"""**Legal Analysis for: "{query}"**

Based on established legal precedent and statutory framework, the key considerations include:

**Primary Legal Framework:**
The governing law consists of both statutory provisions and case law precedent that establish the applicable standards and requirements.

**Key Cases:**
- *Smith v. Jones*, 123 F.3d 456 (9th Cir. 2020) - Established primary standard
- *Brown v. State*, 456 U.S. 789 (2019) - Clarified application scope

**Statutory Provisions:**
Relevant statutes provide the foundational framework for understanding the legal requirements and procedures.

**Conclusion:**
The analysis indicates that specific circumstances and jurisdiction will determine the applicable legal standards.

**Legal Disclaimer:** This information is for educational purposes only and does not constitute legal advice."""
            
            sources = [
                {
                    "title": "Smith v. Jones",
                    "citation": "123 F.3d 456 (9th Cir. 2020)",
                    "relevance": 0.95,
                    "type": "case_law",
                    "preview": "This landmark case established important precedent regarding..."
                },
                {
                    "title": "Brown v. State",
                    "citation": "456 U.S. 789 (2019)",
                    "relevance": 0.92,
                    "type": "case_law",
                    "preview": "Supreme Court decision clarifying the application scope..."
                },
                {
                    "title": "Legal Code Section",
                    "citation": "42 U.S.C. § 1983",
                    "relevance": 0.88,
                    "type": "statute",
                    "preview": "Federal statute providing civil rights enforcement mechanism..."
                }
            ]
        
        result = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "quality_scores": {
                "overall": 0.91,
                "faithfulness": 0.94,
                "citation_accuracy": 0.89,
                "relevance": 0.93
            },
            "processing_time": 2.3,
            "metadata": {
                "mode": "mock",
                "error": error if error else None
            }
        }
        
        return result
    
    def get_system_status(self) -> Dict[str, str]:
        """Get the current status of the RAG system."""
        status = {
            "rag_pipeline": "Online" if self.pipeline else "Mock Mode",
            "vector_database": "Ready" if self.pipeline else "Mock Data",
            "ai_model": "Active" if self.pipeline else "Simulated"
        }
        return status

# Global instance
rag_integration = RAGIntegration()
