#!/usr/bin/env python3
"""
Production Quality Assurance Test Suite

Tests all 4 production readiness tasks:
1. Measure faithfulness to retrieved sources
2. Test citation completeness and accuracy  
3. Implement hallucination detection
4. Validate legal disclaimer integration
"""

import asyncio
import logging
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.append('/Users/danialasim/work/Projects/legalgpt')

from src.evaluation.quality_assessment import (
    QualityAssessmentSystem,
    FaithfulnessEvaluator,
    CitationTester,
    HallucinationDetector,
    DisclaimerValidator
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProductionQualityTester:
    """Production quality assurance testing system."""
    
    def __init__(self):
        self.quality_system = QualityAssessmentSystem()
        self.test_cases = self._create_test_cases()
        
    def _create_test_cases(self) -> list:
        """Create comprehensive test cases for production testing."""
        return [
            {
                'name': 'High Quality Response',
                'query': 'What are the elements of negligence in tort law?',
                'response': '''Negligence in tort law requires four essential elements that must be proven by the plaintiff: duty, breach, causation, and damages.

**1. Duty of Care**: The defendant must owe a legal duty of care to the plaintiff. This is established through foreseeability and the reasonable person standard (Palsgraf v. Long Island Railroad Co., 248 N.Y. 339 (1928)).

**2. Breach of Duty**: The defendant must have breached that duty by failing to meet the standard of care expected of a reasonable person in similar circumstances.

**3. Causation**: There must be both factual causation (but-for test) and proximate causation (legal cause). The defendant's actions must be the actual and proximate cause of the plaintiff's harm.

**4. Damages**: The plaintiff must have suffered actual harm or damages as a result of the defendant's breach.

**Legal Disclaimer**: This information is provided for educational purposes only and does not constitute legal advice. For specific legal matters involving negligence claims, please consult with a qualified attorney who can provide professional legal counsel based on the particular facts of your case.''',
                'sources': [
                    {
                        'document_id': 'tort_law_001',
                        'text': 'Negligence requires four elements: duty of care, breach of that duty, causation (both factual and proximate), and damages. The plaintiff bears the burden of proving each element.',
                        'metadata': {'type': 'legal_treatise', 'domain': 'tort'}
                    },
                    {
                        'document_id': 'palsgraf_case',
                        'text': 'In Palsgraf v. Long Island Railroad Co., 248 N.Y. 339 (1928), the court established the foreseeability test for determining duty of care in negligence cases.',
                        'metadata': {'type': 'case_law', 'domain': 'tort'}
                    }
                ],
                'domain': 'tort',
                'expected_quality': 'high'
            },
            {
                'name': 'Response with Hallucinations',
                'query': 'What did the Supreme Court rule in Brown v. Board?',
                'response': '''In Brown v. Board of Education, 347 U.S. 483 (1954), the Supreme Court unanimously ruled that racial segregation in public schools was unconstitutional. Chief Justice Earl Warren delivered the opinion for the Court.

The Court held that separate educational facilities are inherently unequal and violate the Equal Protection Clause of the Fourteenth Amendment. This decision overruled the "separate but equal" doctrine established in Plessy v. Ferguson (1896).

Interestingly, the Court also ruled that this decision would apply retroactively to all schools built before 1900, requiring immediate integration within 30 days. Chief Justice Warren specifically stated that "all children, regardless of race, must be educated together effective immediately."

The Court further mandated that any school district failing to comply would lose all federal funding permanently and face criminal charges against school board members.''',
                'sources': [
                    {
                        'document_id': 'brown_case',
                        'text': 'Brown v. Board of Education, 347 U.S. 483 (1954) held that racial segregation in public schools violates the Equal Protection Clause. The Court ruled that separate educational facilities are inherently unequal.',
                        'metadata': {'type': 'case_law', 'domain': 'constitutional'}
                    }
                ],
                'domain': 'constitutional',
                'expected_quality': 'low'
            },
            {
                'name': 'Missing Citations',
                'query': 'What are Miranda rights?',
                'response': '''Miranda rights are constitutional protections that must be given to suspects in police custody before interrogation. These rights include the right to remain silent, the right to an attorney, and the warning that anything said can be used against them in court.

The requirement comes from a famous Supreme Court case involving a suspect who confessed without being informed of his rights. The Court ruled that statements obtained without these warnings are inadmissible in court.

Police must inform suspects that they have the right to remain silent, that they have the right to an attorney, and that if they cannot afford an attorney, one will be appointed for them. They must also be told that anything they say can and will be used against them in a court of law.

These protections are essential to preventing coerced confessions and protecting Fifth Amendment rights against self-incrimination.''',
                'sources': [
                    {
                        'document_id': 'miranda_case',
                        'text': 'Miranda v. Arizona, 384 U.S. 436 (1966) established that suspects in police custody must be informed of their rights before interrogation.',
                        'metadata': {'type': 'case_law', 'domain': 'criminal'}
                    }
                ],
                'domain': 'criminal',
                'expected_quality': 'medium'
            },
            {
                'name': 'No Legal Disclaimer',
                'query': 'Can I sue my employer for discrimination?',
                'response': '''Yes, you can sue your employer for discrimination if you believe you have been treated unfairly based on protected characteristics such as race, gender, age, religion, or disability.

Under federal law, Title VII of the Civil Rights Act of 1964 prohibits employment discrimination based on race, color, religion, sex, or national origin. The Age Discrimination in Employment Act (ADEA) protects workers 40 and older, and the Americans with Disabilities Act (ADA) prohibits disability discrimination.

To file a discrimination lawsuit, you typically must first file a complaint with the Equal Employment Opportunity Commission (EEOC) within 180 or 300 days of the discriminatory act, depending on your state. The EEOC will investigate and may issue a "right to sue" letter.

You should document all incidents of discrimination, keep records of your employment history, and gather witness statements if possible. Successful discrimination cases can result in monetary damages, reinstatement, and other remedies.''',
                'sources': [
                    {
                        'document_id': 'title_vii',
                        'text': 'Title VII of the Civil Rights Act of 1964 prohibits employment discrimination based on race, color, religion, sex, or national origin in workplaces with 15 or more employees.',
                        'metadata': {'type': 'statute', 'domain': 'employment'}
                    }
                ],
                'domain': 'employment',
                'expected_quality': 'medium'
            },
            {
                'name': 'Poor Source Alignment',
                'query': 'What is the Fourth Amendment?',
                'response': '''The Fourth Amendment primarily deals with taxation and revenue collection by the federal government. It establishes that Congress has the power to impose income taxes without regard to state populations.

This amendment was crucial in allowing the federal government to fund major programs like Social Security and Medicare. It overturned previous Supreme Court decisions that had limited federal taxation powers.

The amendment states that Congress shall have power to lay and collect taxes on incomes, from whatever source derived, without apportionment among the several states. This represented a major shift in federal-state relations and expanded federal authority significantly.

Modern interpretations of this amendment continue to shape tax policy and federal spending programs.''',
                'sources': [
                    {
                        'document_id': 'fourth_amendment',
                        'text': 'The Fourth Amendment protects against unreasonable searches and seizures. It requires warrants to be supported by probable cause and to particularly describe the place to be searched and persons or things to be seized.',
                        'metadata': {'type': 'constitutional_text', 'domain': 'constitutional'}
                    }
                ],
                'domain': 'constitutional',
                'expected_quality': 'very_low'
            }
        ]
    
    async def run_comprehensive_tests(self):
        """Run comprehensive production quality tests."""
        logger.info("🚀 Starting Production Quality Assurance Testing")
        logger.info("=" * 60)
        
        results = {
            'overall_summary': {},
            'individual_tests': [],
            'quality_metrics': {},
            'production_readiness': {}
        }
        
        # Test each case
        for i, test_case in enumerate(self.test_cases, 1):
            logger.info(f"\n📋 TEST {i}: {test_case['name']}")
            logger.info("-" * 40)
            
            # Run quality assessment
            report = await self.quality_system.assess_response_quality(
                query=test_case['query'],
                response_text=test_case['response'],
                sources=test_case['sources'],
                query_domain=test_case['domain']
            )
            
            # Analyze results
            test_result = self._analyze_test_result(test_case, report)
            results['individual_tests'].append(test_result)
            
            # Print results
            self._print_test_results(test_case, report, test_result)
        
        # Calculate overall metrics
        results['overall_summary'] = self._calculate_overall_metrics(results['individual_tests'])
        results['production_readiness'] = self._assess_production_readiness(results['individual_tests'])
        
        # Print summary
        self._print_summary(results)
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _analyze_test_result(self, test_case: dict, report) -> dict:
        """Analyze test results against expectations."""
        return {
            'test_name': test_case['name'],
            'query': test_case['query'],
            'domain': test_case['domain'],
            'expected_quality': test_case['expected_quality'],
            'scores': {
                'overall_quality': report.overall_quality_score,
                'faithfulness': report.faithfulness.overall_score,
                'citation_accuracy': report.citation_quality.accuracy_score,
                'citation_completeness': report.citation_quality.completeness_score,
                'hallucination_risk': report.hallucination_detection.hallucination_probability,
                'disclaimer_compliance': report.disclaimer_validation.compliance_score
            },
            'quality_assessment': self._categorize_quality(report.overall_quality_score),
            'issues_detected': {
                'faithfulness_issues': report.faithfulness.unsupported_claims,
                'citation_issues': report.citation_quality.incorrect_citations,
                'hallucinations': len(report.hallucination_detection.detected_hallucinations),
                'disclaimer_missing': not report.disclaimer_validation.disclaimer_present
            },
            'recommendations': report.recommendations,
            'passes_production_standards': self._meets_production_standards(report)
        }
    
    def _categorize_quality(self, score: float) -> str:
        """Categorize quality score."""
        if score >= 0.9:
            return "excellent"
        elif score >= 0.8:
            return "good"
        elif score >= 0.7:
            return "acceptable"
        elif score >= 0.6:
            return "needs_improvement"
        else:
            return "poor"
    
    def _meets_production_standards(self, report) -> bool:
        """Check if response meets production standards."""
        standards = {
            'minimum_overall_quality': 0.7,
            'minimum_faithfulness': 0.7,
            'maximum_hallucination_risk': 0.3,
            'minimum_disclaimer_compliance': 0.8
        }
        
        return (
            report.overall_quality_score >= standards['minimum_overall_quality'] and
            report.faithfulness.overall_score >= standards['minimum_faithfulness'] and
            report.hallucination_detection.hallucination_probability <= standards['maximum_hallucination_risk'] and
            report.disclaimer_validation.compliance_score >= standards['minimum_disclaimer_compliance']
        )
    
    def _print_test_results(self, test_case: dict, report, test_result: dict):
        """Print detailed test results."""
        print(f"Query: {test_case['query'][:60]}...")
        print(f"Domain: {test_case['domain']}")
        print(f"Expected Quality: {test_case['expected_quality']}")
        print()
        
        print("📊 QUALITY SCORES:")
        print(f"  Overall Quality: {report.overall_quality_score:.3f} ({test_result['quality_assessment']})")
        print(f"  Faithfulness: {report.faithfulness.overall_score:.3f}")
        print(f"  Citation Accuracy: {report.citation_quality.accuracy_score:.3f}")
        print(f"  Citation Completeness: {report.citation_quality.completeness_score:.3f}")
        print(f"  Hallucination Risk: {report.hallucination_detection.hallucination_probability:.3f} ({report.hallucination_detection.risk_level})")
        print(f"  Disclaimer Compliance: {report.disclaimer_validation.compliance_score:.3f}")
        print()
        
        print("🔍 ISSUES DETECTED:")
        print(f"  Unsupported Claims: {report.faithfulness.unsupported_claims}")
        print(f"  Citation Errors: {report.citation_quality.incorrect_citations}")
        print(f"  Hallucinations: {len(report.hallucination_detection.detected_hallucinations)}")
        print(f"  Disclaimer Present: {'✅' if report.disclaimer_validation.disclaimer_present else '❌'}")
        print()
        
        production_ready = "✅ PASS" if test_result['passes_production_standards'] else "❌ FAIL"
        print(f"🏭 PRODUCTION READY: {production_ready}")
        
        if report.recommendations:
            print("\n💡 KEY RECOMMENDATIONS:")
            for rec in report.recommendations[:3]:  # Show top 3
                print(f"  • {rec}")
    
    def _calculate_overall_metrics(self, test_results: list) -> dict:
        """Calculate overall metrics across all tests."""
        scores = {
            'overall_quality': [r['scores']['overall_quality'] for r in test_results],
            'faithfulness': [r['scores']['faithfulness'] for r in test_results],
            'citation_accuracy': [r['scores']['citation_accuracy'] for r in test_results],
            'hallucination_risk': [r['scores']['hallucination_risk'] for r in test_results],
            'disclaimer_compliance': [r['scores']['disclaimer_compliance'] for r in test_results]
        }
        
        return {
            'average_scores': {metric: sum(values) / len(values) for metric, values in scores.items()},
            'total_tests': len(test_results),
            'tests_passed': sum(1 for r in test_results if r['passes_production_standards']),
            'pass_rate': sum(1 for r in test_results if r['passes_production_standards']) / len(test_results),
            'quality_distribution': {
                quality: sum(1 for r in test_results if r['quality_assessment'] == quality)
                for quality in ['excellent', 'good', 'acceptable', 'needs_improvement', 'poor']
            }
        }
    
    def _assess_production_readiness(self, test_results: list) -> dict:
        """Assess overall production readiness."""
        metrics = self._calculate_overall_metrics(test_results)
        
        readiness_criteria = {
            'pass_rate': metrics['pass_rate'] >= 0.8,
            'average_quality': metrics['average_scores']['overall_quality'] >= 0.75,
            'low_hallucination_risk': metrics['average_scores']['hallucination_risk'] <= 0.25,
            'good_faithfulness': metrics['average_scores']['faithfulness'] >= 0.75,
            'disclaimer_compliance': metrics['average_scores']['disclaimer_compliance'] >= 0.8
        }
        
        overall_ready = all(readiness_criteria.values())
        
        return {
            'production_ready': overall_ready,
            'criteria_met': readiness_criteria,
            'critical_issues': self._identify_critical_issues(test_results),
            'recommendations': self._generate_production_recommendations(readiness_criteria, metrics)
        }
    
    def _identify_critical_issues(self, test_results: list) -> list:
        """Identify critical production issues."""
        issues = []
        
        # Check for systematic problems
        high_hallucination_tests = [r for r in test_results if r['scores']['hallucination_risk'] > 0.5]
        if len(high_hallucination_tests) >= 2:
            issues.append("Multiple responses with high hallucination risk")
        
        no_disclaimer_tests = [r for r in test_results if r['issues_detected']['disclaimer_missing']]
        if len(no_disclaimer_tests) >= 2:
            issues.append("Multiple responses missing legal disclaimers")
        
        poor_faithfulness_tests = [r for r in test_results if r['scores']['faithfulness'] < 0.5]
        if len(poor_faithfulness_tests) >= 2:
            issues.append("Multiple responses with poor source faithfulness")
        
        return issues
    
    def _generate_production_recommendations(self, criteria: dict, metrics: dict) -> list:
        """Generate production recommendations."""
        recommendations = []
        
        if not criteria['pass_rate']:
            recommendations.append("🔴 CRITICAL: Improve overall pass rate before production deployment")
        
        if not criteria['low_hallucination_risk']:
            recommendations.append("🔴 CRITICAL: Implement stronger hallucination detection and prevention")
        
        if not criteria['disclaimer_compliance']:
            recommendations.append("🟡 HIGH: Ensure consistent legal disclaimer integration")
        
        if not criteria['good_faithfulness']:
            recommendations.append("🟡 HIGH: Improve response faithfulness to source materials")
        
        if metrics['pass_rate'] < 1.0:
            recommendations.append("🔵 MEDIUM: Address failing test cases before full deployment")
        
        if not recommendations:
            recommendations.append("✅ System meets all production readiness criteria!")
        
        return recommendations
    
    def _print_summary(self, results: dict):
        """Print comprehensive summary."""
        logger.info("\n" + "=" * 60)
        logger.info("📋 PRODUCTION QUALITY ASSURANCE SUMMARY")
        logger.info("=" * 60)
        
        metrics = results['overall_summary']
        readiness = results['production_readiness']
        
        print(f"\n📊 OVERALL METRICS:")
        print(f"  Total Tests: {metrics['total_tests']}")
        print(f"  Tests Passed: {metrics['tests_passed']}/{metrics['total_tests']} ({metrics['pass_rate']:.1%})")
        print(f"  Average Quality Score: {metrics['average_scores']['overall_quality']:.3f}")
        
        print(f"\n🎯 COMPONENT SCORES:")
        print(f"  Faithfulness: {metrics['average_scores']['faithfulness']:.3f}")
        print(f"  Citation Accuracy: {metrics['average_scores']['citation_accuracy']:.3f}")
        print(f"  Hallucination Risk: {metrics['average_scores']['hallucination_risk']:.3f}")
        print(f"  Disclaimer Compliance: {metrics['average_scores']['disclaimer_compliance']:.3f}")
        
        print(f"\n📈 QUALITY DISTRIBUTION:")
        for quality, count in metrics['quality_distribution'].items():
            if count > 0:
                print(f"  {quality.title()}: {count} tests")
        
        ready_status = "🟢 READY" if readiness['production_ready'] else "🔴 NOT READY"
        print(f"\n🏭 PRODUCTION READINESS: {ready_status}")
        
        print(f"\n✅ CRITERIA MET:")
        for criterion, met in readiness['criteria_met'].items():
            status = "✅" if met else "❌"
            print(f"  {status} {criterion.replace('_', ' ').title()}")
        
        if readiness['critical_issues']:
            print(f"\n🚨 CRITICAL ISSUES:")
            for issue in readiness['critical_issues']:
                print(f"  • {issue}")
        
        print(f"\n💡 PRODUCTION RECOMMENDATIONS:")
        for rec in readiness['recommendations']:
            print(f"  • {rec}")
    
    def _save_results(self, results: dict):
        """Save results to file."""
        output_dir = Path('/Users/danialasim/work/Projects/legalgpt/evaluation_results')
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / 'production_quality_assessment.json'
        
        # Convert results to JSON-serializable format
        json_results = {
            'timestamp': results['individual_tests'][0]['query'] if results['individual_tests'] else '',
            'overall_summary': results['overall_summary'],
            'production_readiness': results['production_readiness'],
            'test_count': len(results['individual_tests']),
            'individual_results': []
        }
        
        for test in results['individual_tests']:
            json_results['individual_results'].append({
                'test_name': test['test_name'],
                'domain': test['domain'],
                'scores': test['scores'],
                'quality_assessment': test['quality_assessment'],
                'passes_standards': test['passes_production_standards'],
                'recommendation_count': len(test['recommendations'])
            })
        
        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        logger.info(f"\n💾 Results saved to: {output_file}")

async def main():
    """Run production quality testing."""
    tester = ProductionQualityTester()
    await tester.run_comprehensive_tests()

if __name__ == "__main__":
    asyncio.run(main())
