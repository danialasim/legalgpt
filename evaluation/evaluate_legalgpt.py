#!/usr/bin/env python3
"""
LegalGPT Evaluation Suite
Comprehensive evaluation of both Groq and Enhanced Mock interfaces
"""

import json
import time
import sys
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime
import statistics

# Add the src directory to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))
sys.path.append(str(project_root / "frontend"))

class LegalGPTEvaluator:
    """Comprehensive evaluation suite for LegalGPT interfaces"""
    
    def __init__(self):
        self.test_queries = [
            {
                "query": "What are the elements of negligence in tort law?",
                "category": "Tort Law",
                "difficulty": "Intermediate",
                "expected_elements": ["duty", "breach", "causation", "damages"]
            },
            {
                "query": "What are the essential elements for contract formation?",
                "category": "Contract Law", 
                "difficulty": "Basic",
                "expected_elements": ["offer", "acceptance", "consideration", "capacity", "legality"]
            },
            {
                "query": "When must Miranda warnings be given?",
                "category": "Criminal Law",
                "difficulty": "Intermediate", 
                "expected_elements": ["custody", "interrogation", "warnings"]
            },
            {
                "query": "What does the Fourth Amendment protect against?",
                "category": "Constitutional Law",
                "difficulty": "Basic",
                "expected_elements": ["unreasonable", "search", "seizure", "warrant"]
            },
            {
                "query": "What is the doctrine of proximate cause?",
                "category": "Tort Law",
                "difficulty": "Advanced",
                "expected_elements": ["foreseeability", "causation", "legal cause"]
            },
            {
                "query": "What are the requirements for a valid will?",
                "category": "Estate Law",
                "difficulty": "Intermediate",
                "expected_elements": ["testamentary capacity", "writing", "signature", "witnesses"]
            }
        ]
        
        self.evaluation_results = {
            "groq_interface": {},
            "enhanced_mock": {},
            "comparison": {}
        }
    
    def evaluate_response_quality(self, response: str, expected_elements: List[str]) -> Dict[str, float]:
        """Evaluate the quality of a legal response"""
        if not response:
            return {"completeness": 0.0, "accuracy": 0.0, "coverage": 0.0}
        
        response_lower = response.lower()
        
        # Check element coverage
        elements_found = sum(1 for element in expected_elements if element.lower() in response_lower)
        coverage_score = elements_found / len(expected_elements) if expected_elements else 0.0
        
        # Basic quality metrics
        completeness_score = min(1.0, len(response) / 500)  # Expect at least 500 chars for complete answer
        
        # Legal terminology check
        legal_terms = ["law", "legal", "court", "case", "statute", "rule", "doctrine", "precedent"]
        legal_term_count = sum(1 for term in legal_terms if term in response_lower)
        legal_term_score = min(1.0, legal_term_count / 3)  # Expect at least 3 legal terms
        
        # Structure indicators
        structure_indicators = ["1.", "2.", "3.", "•", "-", "first", "second", "third"]
        has_structure = any(indicator in response_lower for indicator in structure_indicators)
        structure_score = 1.0 if has_structure else 0.5
        
        # Calculate overall accuracy (weighted average)
        accuracy_score = (coverage_score * 0.4 + legal_term_score * 0.3 + structure_score * 0.3)
        
        return {
            "completeness": completeness_score,
            "accuracy": accuracy_score,
            "coverage": coverage_score,
            "legal_terminology": legal_term_score,
            "structure": structure_score
        }
    
    def test_groq_interface(self) -> Dict[str, Any]:
        """Test the Groq interface (requires API key)"""
        print("🔍 Testing Groq Interface...")
        
        try:
            from models.groq_integration import GroqLegalLLM, GroqConfig
            from models.vector_query import LegalVectorDB
            
            # Check for API key
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                return {
                    "status": "SKIPPED",
                    "reason": "No GROQ_API_KEY found",
                    "scores": {},
                    "response_times": [],
                    "availability": False
                }
            
            config = GroqConfig(api_key=api_key, model="llama-3.1-8b-instant")
            groq_llm = GroqLegalLLM(config)
            
            # Test connection
            if not groq_llm.test_connection():
                return {
                    "status": "FAILED",
                    "reason": "API connection failed",
                    "scores": {},
                    "response_times": [],
                    "availability": False
                }
            
            results = {
                "status": "SUCCESS",
                "availability": True,
                "scores": {},
                "response_times": [],
                "responses": {}
            }
            
            # Test each query
            for i, test_case in enumerate(self.test_queries):
                print(f"  Testing query {i+1}/{len(self.test_queries)}: {test_case['category']}")
                
                start_time = time.time()
                response = groq_llm.generate_response(test_case["query"])
                end_time = time.time()
                
                response_time = end_time - start_time
                results["response_times"].append(response_time)
                
                if response["status"] == "success":
                    quality_scores = self.evaluate_response_quality(
                        response["answer"], 
                        test_case["expected_elements"]
                    )
                    results["scores"][test_case["category"]] = quality_scores
                    results["responses"][test_case["query"]] = {
                        "answer": response["answer"][:200] + "...",  # Truncate for storage
                        "processing_time": response_time,
                        "quality": quality_scores
                    }
                else:
                    results["scores"][test_case["category"]] = {
                        "completeness": 0.0, "accuracy": 0.0, "coverage": 0.0
                    }
            
            return results
            
        except Exception as e:
            return {
                "status": "ERROR",
                "reason": str(e),
                "scores": {},
                "response_times": [],
                "availability": False
            }
    
    def test_enhanced_mock(self) -> Dict[str, Any]:
        """Test the enhanced mock interface"""
        print("🔍 Testing Enhanced Mock Interface...")
        
        try:
            from rag_integration import rag_integration
            
            results = {
                "status": "SUCCESS",
                "availability": True,
                "scores": {},
                "response_times": [],
                "responses": {}
            }
            
            # Test each query
            for i, test_case in enumerate(self.test_queries):
                print(f"  Testing query {i+1}/{len(self.test_queries)}: {test_case['category']}")
                
                start_time = time.time()
                response = rag_integration.search_legal_database(
                    test_case["query"],
                    max_results=5,
                    confidence_threshold=0.7
                )
                end_time = time.time()
                
                response_time = end_time - start_time
                results["response_times"].append(response_time)
                
                if response and response.get("answer"):
                    quality_scores = self.evaluate_response_quality(
                        response["answer"], 
                        test_case["expected_elements"]
                    )
                    results["scores"][test_case["category"]] = quality_scores
                    results["responses"][test_case["query"]] = {
                        "answer": response["answer"][:200] + "...",  # Truncate for storage
                        "processing_time": response_time,
                        "quality": quality_scores,
                        "sources_found": len(response.get("sources", []))
                    }
                else:
                    results["scores"][test_case["category"]] = {
                        "completeness": 0.0, "accuracy": 0.0, "coverage": 0.0
                    }
            
            return results
            
        except Exception as e:
            return {
                "status": "ERROR", 
                "reason": str(e),
                "scores": {},
                "response_times": [],
                "availability": False
            }
    
    def calculate_overall_scores(self, interface_results: Dict[str, Any]) -> Dict[str, float]:
        """Calculate overall performance scores for an interface"""
        if not interface_results.get("scores"):
            return {"overall": 0.0, "completeness": 0.0, "accuracy": 0.0, "coverage": 0.0}
        
        all_scores = list(interface_results["scores"].values())
        
        if not all_scores:
            return {"overall": 0.0, "completeness": 0.0, "accuracy": 0.0, "coverage": 0.0}
        
        # Calculate averages across all categories
        avg_completeness = statistics.mean([s.get("completeness", 0) for s in all_scores])
        avg_accuracy = statistics.mean([s.get("accuracy", 0) for s in all_scores])
        avg_coverage = statistics.mean([s.get("coverage", 0) for s in all_scores])
        
        # Overall score is weighted average
        overall = (avg_accuracy * 0.4 + avg_completeness * 0.3 + avg_coverage * 0.3)
        
        # Performance rating
        avg_response_time = statistics.mean(interface_results.get("response_times", [1.0]))
        speed_score = max(0.0, min(1.0, (3.0 - avg_response_time) / 3.0))  # Better score for faster responses
        
        return {
            "overall": overall,
            "completeness": avg_completeness,
            "accuracy": avg_accuracy, 
            "coverage": avg_coverage,
            "speed": speed_score,
            "avg_response_time": avg_response_time
        }
    
    def run_evaluation(self) -> Dict[str, Any]:
        """Run complete evaluation suite"""
        print("🚀 Starting LegalGPT Evaluation Suite...")
        print("=" * 60)
        
        # Test Groq interface
        self.evaluation_results["groq_interface"] = self.test_groq_interface()
        print()
        
        # Test Enhanced Mock interface
        self.evaluation_results["enhanced_mock"] = self.test_enhanced_mock()
        print()
        
        # Calculate overall scores
        groq_overall = self.calculate_overall_scores(self.evaluation_results["groq_interface"])
        mock_overall = self.calculate_overall_scores(self.evaluation_results["enhanced_mock"])
        
        # Comparison
        self.evaluation_results["comparison"] = {
            "groq_overall": groq_overall,
            "mock_overall": mock_overall,
            "winner": {
                "accuracy": "groq" if groq_overall["accuracy"] > mock_overall["accuracy"] else "mock",
                "speed": "groq" if groq_overall["speed"] > mock_overall["speed"] else "mock",
                "availability": "mock" if not self.evaluation_results["groq_interface"]["availability"] else "groq"
            }
        }
        
        # Add metadata
        self.evaluation_results["metadata"] = {
            "evaluation_date": datetime.now().isoformat(),
            "total_queries_tested": len(self.test_queries),
            "evaluator_version": "1.0.0"
        }
        
        return self.evaluation_results
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate a detailed evaluation report"""
        report = f"""# 📊 LegalGPT Evaluation Report

**Generated**: {results['metadata']['evaluation_date']}
**Queries Tested**: {results['metadata']['total_queries_tested']}

## 🎯 Overall Performance

### Groq Interface
"""
        
        groq_data = results["comparison"]["groq_overall"]
        if results["groq_interface"]["availability"]:
            report += f"""- **Overall Score**: {groq_data['overall']:.2f}/1.00 ({self.get_grade(groq_data['overall'])})
- **Accuracy**: {groq_data['accuracy']:.2f}/1.00
- **Completeness**: {groq_data['completeness']:.2f}/1.00
- **Coverage**: {groq_data['coverage']:.2f}/1.00
- **Speed**: {groq_data['speed']:.2f}/1.00 (avg: {groq_data['avg_response_time']:.2f}s)
- **Status**: ✅ Available
"""
        else:
            report += f"""- **Status**: ❌ Not Available ({results["groq_interface"]["reason"]})
"""

        report += f"""
### Enhanced Mock Interface
"""
        mock_data = results["comparison"]["mock_overall"]
        if results["enhanced_mock"]["availability"]:
            report += f"""- **Overall Score**: {mock_data['overall']:.2f}/1.00 ({self.get_grade(mock_data['overall'])})
- **Accuracy**: {mock_data['accuracy']:.2f}/1.00
- **Completeness**: {mock_data['completeness']:.2f}/1.00
- **Coverage**: {mock_data['coverage']:.2f}/1.00
- **Speed**: {mock_data['speed']:.2f}/1.00 (avg: {mock_data['avg_response_time']:.2f}s)
- **Status**: ✅ Available
"""
        else:
            report += f"""- **Status**: ❌ Not Available ({results["enhanced_mock"]["reason"]})
"""

        # Performance by category
        report += "\n## 📋 Performance by Legal Category\n\n"
        
        categories = set()
        if results["groq_interface"]["scores"]:
            categories.update(results["groq_interface"]["scores"].keys())
        if results["enhanced_mock"]["scores"]:
            categories.update(results["enhanced_mock"]["scores"].keys())
        
        if categories:
            report += "| Category | Groq Accuracy | Mock Accuracy | Winner |\n"
            report += "|----------|---------------|---------------|--------|\n"
            
            for category in sorted(categories):
                groq_score = results["groq_interface"]["scores"].get(category, {}).get("accuracy", 0)
                mock_score = results["enhanced_mock"]["scores"].get(category, {}).get("accuracy", 0)
                winner = "🏆 Groq" if groq_score > mock_score else "🏆 Mock" if mock_score > groq_score else "🤝 Tie"
                
                report += f"| {category} | {groq_score:.2f} | {mock_score:.2f} | {winner} |\n"

        # Recommendations
        report += f"""
## 💡 Recommendations

### Best Interface for Different Use Cases

"""
        
        winners = results["comparison"]["winner"]
        
        if results["groq_interface"]["availability"]:
            report += f"""**🚀 For Production Use**: Groq Interface
- Real AI responses with up-to-date knowledge
- {groq_data['avg_response_time']:.2f}s average response time
- Requires API key but provides authentic AI capabilities

"""
        
        if results["enhanced_mock"]["availability"]:
            report += f"""**📚 For Learning/Development**: Enhanced Mock Interface  
- Curated legal knowledge base
- {mock_data['avg_response_time']:.2f}s average response time
- No API key required, works offline

"""

        report += f"""**🎯 Overall Winner**: {"🏆 Groq Interface" if groq_data.get('overall', 0) > mock_data.get('overall', 0) else "🏆 Enhanced Mock Interface"}

## 🔧 Technical Performance

### Response Times
- **Groq Average**: {groq_data.get('avg_response_time', 0):.2f} seconds
- **Mock Average**: {mock_data.get('avg_response_time', 0):.2f} seconds

### Availability 
- **Groq Interface**: {"✅ Available" if results["groq_interface"]["availability"] else "❌ Unavailable"}
- **Enhanced Mock**: {"✅ Available" if results["enhanced_mock"]["availability"] else "❌ Unavailable"}

---
*This evaluation was generated automatically by the LegalGPT Evaluation Suite*
"""
        
        return report
    
    def get_grade(self, score: float) -> str:
        """Convert numeric score to letter grade"""
        if score >= 0.9:
            return "A+"
        elif score >= 0.8:
            return "A"
        elif score >= 0.7:
            return "B+"
        elif score >= 0.6:
            return "B"
        elif score >= 0.5:
            return "C+"
        elif score >= 0.4:
            return "C"
        else:
            return "D"

def main():
    """Main evaluation function"""
    print("🏛️ LegalGPT Evaluation Suite")
    print("=" * 60)
    
    evaluator = LegalGPTEvaluator()
    results = evaluator.run_evaluation()
    
    # Generate report
    report = evaluator.generate_report(results)
    
    # Save results
    results_file = Path("evaluation_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save report
    report_file = Path("EVALUATION_REPORT.md")
    with open(report_file, 'w') as f:
        f.write(report)
    
    print("=" * 60)
    print("✅ Evaluation Complete!")
    print(f"📊 Results saved to: {results_file}")
    print(f"📋 Report saved to: {report_file}")
    print()
    print("📖 Quick Summary:")
    
    # Quick summary
    groq_overall = results["comparison"]["groq_overall"]
    mock_overall = results["comparison"]["mock_overall"]
    
    if results["groq_interface"]["availability"]:
        print(f"   🚀 Groq Interface: {groq_overall['overall']:.2f}/1.00 ({evaluator.get_grade(groq_overall['overall'])})")
    else:
        print(f"   ❌ Groq Interface: Not Available")
    
    if results["enhanced_mock"]["availability"]:
        print(f"   📚 Mock Interface: {mock_overall['overall']:.2f}/1.00 ({evaluator.get_grade(mock_overall['overall'])})")
    else:
        print(f"   ❌ Mock Interface: Not Available")
    
    return 0

if __name__ == "__main__":
    exit(main())
