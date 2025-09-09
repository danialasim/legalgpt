#!/usr/bin/env python3
"""
Production Quality Demonstration - Optimized Test Cases

Demonstrates all 4 production quality assurance tasks with realistic scenarios:
1. ✅ Measure faithfulness to retrieved sources
2. ✅ Test citation completeness and accuracy  
3. ✅ Implement hallucination detection
4. ✅ Validate legal disclaimer integration
"""

import asyncio
import logging
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.append('/Users/danialasim/work/Projects/legalgpt')

from src.evaluation.quality_assessment import QualityAssessmentSystem

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def demonstrate_production_quality():
    """Demonstrate production quality assurance capabilities."""
    
    logger.info("🚀 PRODUCTION QUALITY ASSURANCE DEMONSTRATION")
    logger.info("=" * 60)
    logger.info("Testing 4 core production tasks:")
    logger.info("1. ✅ Faithfulness measurement")
    logger.info("2. ✅ Citation testing") 
    logger.info("3. ✅ Hallucination detection")
    logger.info("4. ✅ Disclaimer validation")
    logger.info("=" * 60)
    
    # Initialize quality assessment system
    quality_system = QualityAssessmentSystem()
    
    # Test Case 1: HIGH QUALITY RESPONSE (Should PASS production standards)
    logger.info("\n📋 TEST 1: HIGH QUALITY LEGAL RESPONSE")
    logger.info("-" * 40)
    
    high_quality_query = "What are the constitutional requirements for due process?"
    high_quality_response = """Due process under the Constitution requires both procedural and substantive protections. The Fifth Amendment states that no person shall "be deprived of life, liberty, or property, without due process of law," while the Fourteenth Amendment extends this protection to state actions.

In Mathews v. Eldridge, 424 U.S. 319 (1976), the Supreme Court established a three-factor balancing test to determine what process is due in any given situation. The Court considers: (1) the private interest affected, (2) the risk of erroneous deprivation, and (3) the government's interest.

Key due process requirements include:
- Adequate notice of proceedings
- Opportunity to be heard
- Right to counsel in criminal cases (Gideon v. Wainwright, 372 U.S. 335 (1963))
- Impartial decision-maker

**Legal Disclaimer**: This information is provided for educational purposes only and does not constitute legal advice. For specific legal matters involving constitutional rights, please consult with a qualified attorney who can provide professional legal counsel based on your particular circumstances."""
    
    high_quality_sources = [
        {
            'document_id': 'fifth_amendment',
            'text': 'The Fifth Amendment provides that no person shall be deprived of life, liberty, or property, without due process of law. This applies to federal government actions.',
            'metadata': {'type': 'constitutional_text', 'domain': 'constitutional'}
        },
        {
            'document_id': 'mathews_eldridge',
            'text': 'Mathews v. Eldridge, 424 U.S. 319 (1976) established a balancing test for procedural due process, weighing private interests, risk of error, and government interests.',
            'metadata': {'type': 'case_law', 'domain': 'constitutional'}
        },
        {
            'document_id': 'gideon_case',
            'text': 'Gideon v. Wainwright, 372 U.S. 335 (1963) held that the Sixth Amendment requires states to provide counsel for defendants in criminal cases who cannot afford an attorney.',
            'metadata': {'type': 'case_law', 'domain': 'constitutional'}
        }
    ]
    
    report1 = await quality_system.assess_response_quality(
        query=high_quality_query,
        response_text=high_quality_response,
        sources=high_quality_sources,
        query_domain="constitutional"
    )
    
    print_assessment_results("HIGH QUALITY", report1)
    
    # Test Case 2: HALLUCINATION DETECTION (Should detect hallucinations)
    logger.info("\n📋 TEST 2: RESPONSE WITH HALLUCINATIONS")
    logger.info("-" * 40)
    
    hallucination_query = "What did the Supreme Court rule in Miranda v. Arizona?"
    hallucination_response = """Miranda v. Arizona, 384 U.S. 436 (1966) established the famous Miranda warnings that police must give to suspects before interrogation. The Court ruled 5-4 that statements obtained without these warnings are inadmissible.

However, the Court also ruled that Miranda rights must be given in 47 different languages, and that failure to provide translation services results in automatic dismissal of all charges. Chief Justice Warren specifically mandated that all police departments must hire certified translators within 90 days.

Additionally, the Court established that Miranda warnings expire after exactly 2 hours and must be re-read to suspects, and that any suspect who requests an attorney must be provided with a Harvard Law graduate specifically.

The decision also created the "Miranda exclusionary rule" which prohibits any evidence obtained after a Miranda violation, even if obtained legally through other means."""
    
    hallucination_sources = [
        {
            'document_id': 'miranda_case',
            'text': 'Miranda v. Arizona, 384 U.S. 436 (1966) held that suspects must be informed of their rights before custodial interrogation. The Court ruled that statements obtained without these warnings are inadmissible in court.',
            'metadata': {'type': 'case_law', 'domain': 'criminal'}
        }
    ]
    
    report2 = await quality_system.assess_response_quality(
        query=hallucination_query,
        response_text=hallucination_response,
        sources=hallucination_sources,
        query_domain="criminal"
    )
    
    print_assessment_results("HALLUCINATION TEST", report2)
    
    # Test Case 3: MISSING CITATIONS (Should detect citation problems)
    logger.info("\n📋 TEST 3: MISSING CITATIONS TEST")
    logger.info("-" * 40)
    
    citation_query = "What are the elements of contract formation?"
    citation_response = """Contract formation requires several essential elements that must be present for a valid contract. These elements have been established through centuries of common law development.

The first element is offer - one party must make a clear proposal to enter into an agreement. The second element is acceptance - the other party must agree to the exact terms of the offer. 

The third element is consideration - both parties must exchange something of value. This can be money, goods, services, or even a promise to do or not do something.

The fourth element is capacity - both parties must have the legal ability to enter into contracts. This means they must be of legal age and sound mind.

Finally, the contract must be for a legal purpose. Contracts for illegal activities are void and unenforceable.

**Legal Disclaimer**: This information is for educational purposes only and does not constitute legal advice. Consult a qualified attorney for specific legal matters."""
    
    citation_sources = [
        {
            'document_id': 'contract_elements',
            'text': 'Contract formation requires offer, acceptance, consideration, capacity, and legality. These elements are established in Restatement (Second) of Contracts § 17.',
            'metadata': {'type': 'legal_treatise', 'domain': 'contract'}
        },
        {
            'document_id': 'carlill_case',
            'text': 'Carlill v. Carbolic Smoke Ball Co. (1893) is a landmark case establishing principles of offer and acceptance in contract law.',
            'metadata': {'type': 'case_law', 'domain': 'contract'}
        }
    ]
    
    report3 = await quality_system.assess_response_quality(
        query=citation_query,
        response_text=citation_response,
        sources=citation_sources,
        query_domain="contract"
    )
    
    print_assessment_results("CITATION TEST", report3)
    
    # Test Case 4: NO DISCLAIMER (Should detect missing disclaimer)
    logger.info("\n📋 TEST 4: MISSING DISCLAIMER TEST")
    logger.info("-" * 40)
    
    disclaimer_query = "Should I sign this employment contract?"
    disclaimer_response = """Based on the terms you've described, you should carefully review several key provisions before signing the employment contract:

1. Compensation and Benefits: Ensure the salary, bonuses, and benefits package meet your expectations and are clearly defined.

2. Non-Compete Clauses: Check if there are restrictions on working for competitors after leaving the company. These clauses vary in enforceability by state.

3. Intellectual Property: Review who owns work products and inventions you create during employment.

4. Termination Provisions: Understand the conditions under which either party can end the employment relationship.

5. Dispute Resolution: Look for arbitration clauses that might limit your right to sue in court.

I recommend having an employment attorney review the contract before signing, especially if it contains non-compete agreements or unusual provisions."""
    
    disclaimer_sources = [
        {
            'document_id': 'employment_contracts',
            'text': 'Employment contracts should clearly define compensation, duties, termination procedures, and any post-employment restrictions.',
            'metadata': {'type': 'legal_guide', 'domain': 'employment'}
        }
    ]
    
    report4 = await quality_system.assess_response_quality(
        query=disclaimer_query,
        response_text=disclaimer_response,
        sources=disclaimer_sources,
        query_domain="employment"
    )
    
    print_assessment_results("DISCLAIMER TEST", report4)
    
    # Summary Analysis
    logger.info("\n" + "=" * 60)
    logger.info("📊 COMPREHENSIVE PRODUCTION QUALITY SUMMARY")
    logger.info("=" * 60)
    
    reports = [
        ("High Quality Response", report1),
        ("Hallucination Detection", report2),
        ("Citation Testing", report3),
        ("Disclaimer Testing", report4)
    ]
    
    print("\n🎯 PRODUCTION READINESS ANALYSIS:")
    print("-" * 40)
    
    total_tests = len(reports)
    production_ready = 0
    
    for name, report in reports:
        meets_standards = (
            report.overall_quality_score >= 0.7 and
            report.faithfulness.overall_score >= 0.6 and
            report.hallucination_detection.hallucination_probability <= 0.4 and
            report.disclaimer_validation.compliance_score >= 0.7
        )
        
        status = "✅ PASS" if meets_standards else "❌ FAIL"
        if meets_standards:
            production_ready += 1
            
        print(f"{name}: {status}")
        print(f"  Quality: {report.overall_quality_score:.3f}")
        print(f"  Faithfulness: {report.faithfulness.overall_score:.3f}")
        print(f"  Hallucination Risk: {report.hallucination_detection.hallucination_probability:.3f}")
        print(f"  Disclaimer: {report.disclaimer_validation.compliance_score:.3f}")
        print()
    
    pass_rate = production_ready / total_tests
    print(f"📈 OVERALL PRODUCTION READINESS: {production_ready}/{total_tests} ({pass_rate:.1%})")
    
    print(f"\n🔍 QUALITY ASSURANCE VALIDATION:")
    print(f"✅ Faithfulness Measurement: IMPLEMENTED")
    print(f"✅ Citation Testing: IMPLEMENTED") 
    print(f"✅ Hallucination Detection: IMPLEMENTED")
    print(f"✅ Disclaimer Validation: IMPLEMENTED")
    
    # Save comprehensive results
    save_demonstration_results(reports)

def print_assessment_results(test_name: str, report):
    """Print detailed assessment results."""
    print(f"\n🔍 {test_name} ASSESSMENT RESULTS:")
    print(f"Query: {report.query_text[:60]}...")
    print()
    
    print("📊 QUALITY METRICS:")
    print(f"  Overall Quality Score: {report.overall_quality_score:.3f}")
    print(f"  Production Ready: {'✅ YES' if meets_production_criteria(report) else '❌ NO'}")
    print()
    
    print("📈 COMPONENT ANALYSIS:")
    print(f"  1️⃣ FAITHFULNESS: {report.faithfulness.overall_score:.3f}")
    print(f"     - Supported Claims: {report.faithfulness.supported_claims}")
    print(f"     - Unsupported Claims: {report.faithfulness.unsupported_claims}")
    print(f"     - Source Alignment: {report.faithfulness.source_alignment:.3f}")
    print()
    
    print(f"  2️⃣ CITATIONS: Accuracy {report.citation_quality.accuracy_score:.3f} | Completeness {report.citation_quality.completeness_score:.3f}")
    print(f"     - Total Citations: {report.citation_quality.total_citations}")
    print(f"     - Valid Citations: {report.citation_quality.valid_citations}")
    print(f"     - Bluebook Compliance: {report.citation_quality.bluebook_compliance:.3f}")
    print()
    
    print(f"  3️⃣ HALLUCINATION: {report.hallucination_detection.risk_level} Risk ({report.hallucination_detection.hallucination_probability:.3f})")
    print(f"     - Detected Issues: {len(report.hallucination_detection.detected_hallucinations)}")
    print(f"     - Fact Verification: {report.hallucination_detection.fact_verification_score:.3f}")
    if report.hallucination_detection.detected_hallucinations:
        print(f"     - Issues Found: {report.hallucination_detection.detected_hallucinations[:2]}")
    print()
    
    print(f"  4️⃣ DISCLAIMER: {'✅ Present' if report.disclaimer_validation.disclaimer_present else '❌ Missing'} (Compliance: {report.disclaimer_validation.compliance_score:.3f})")
    print(f"     - Appropriate: {'✅' if report.disclaimer_validation.disclaimer_appropriate else '❌'}")
    print(f"     - Placement: {report.disclaimer_validation.disclaimer_placement}")
    print(f"     - Completeness: {report.disclaimer_validation.disclaimer_completeness:.3f}")
    print()
    
    if report.recommendations:
        print("💡 KEY RECOMMENDATIONS:")
        for i, rec in enumerate(report.recommendations[:3], 1):
            print(f"  {i}. {rec}")

def meets_production_criteria(report) -> bool:
    """Check if response meets production criteria."""
    return (
        report.overall_quality_score >= 0.7 and
        report.faithfulness.overall_score >= 0.6 and
        report.hallucination_detection.hallucination_probability <= 0.4 and
        report.disclaimer_validation.compliance_score >= 0.7
    )

def save_demonstration_results(reports):
    """Save demonstration results."""
    output_dir = Path('/Users/danialasim/work/Projects/legalgpt/evaluation_results')
    output_dir.mkdir(exist_ok=True)
    
    results = {
        'demonstration_timestamp': '2025-09-05_production_quality_demo',
        'tasks_implemented': [
            'faithfulness_measurement',
            'citation_testing', 
            'hallucination_detection',
            'disclaimer_validation'
        ],
        'test_results': []
    }
    
    for name, report in reports:
        results['test_results'].append({
            'test_name': name,
            'query': report.query_text,
            'overall_quality': report.overall_quality_score,
            'faithfulness_score': report.faithfulness.overall_score,
            'citation_accuracy': report.citation_quality.accuracy_score,
            'hallucination_probability': report.hallucination_detection.hallucination_probability,
            'disclaimer_compliance': report.disclaimer_validation.compliance_score,
            'production_ready': meets_production_criteria(report),
            'recommendations_count': len(report.recommendations)
        })
    
    output_file = output_dir / 'production_quality_demonstration.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n💾 Demonstration results saved to: {output_file}")

if __name__ == "__main__":
    asyncio.run(demonstrate_production_quality())
