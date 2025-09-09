#!/usr/bin/env python3
"""
Legal Disclaimers and Safety Filters for Legal AI System

Comprehensive safety filtering system with legal-specific disclaimers,
content moderation, and ethical AI safeguards for legal applications.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class SafetyLevel(Enum):
    """Safety filtering levels."""
    STRICT = "strict"
    MODERATE = "moderate"
    PERMISSIVE = "permissive"

class RiskCategory(Enum):
    """Risk categories for legal content."""
    UNAUTHORIZED_PRACTICE = "unauthorized_practice"
    OVERLY_SPECIFIC_ADVICE = "overly_specific_advice"
    GUARANTEED_OUTCOMES = "guaranteed_outcomes"
    CONFIDENTIALITY_BREACH = "confidentiality_breach"
    JURISDICTION_MISMATCH = "jurisdiction_mismatch"
    OUTDATED_INFORMATION = "outdated_information"
    ETHICAL_VIOLATIONS = "ethical_violations"
    HARMFUL_ADVICE = "harmful_advice"

class DisclaimerType(Enum):
    """Types of legal disclaimers."""
    GENERAL_LEGAL = "general_legal"
    ATTORNEY_CLIENT = "attorney_client"
    JURISDICTION_SPECIFIC = "jurisdiction_specific"
    TIME_SENSITIVE = "time_sensitive"
    PROFESSIONAL_ADVICE = "professional_advice"
    INFORMATIONAL_ONLY = "informational_only"
    COMPLEXITY_WARNING = "complexity_warning"
    DOMAIN_SPECIFIC = "domain_specific"

@dataclass
class SafetyFlag:
    """Safety flag with details."""
    category: RiskCategory
    severity: str  # "low", "medium", "high", "critical"
    message: str
    confidence: float
    rule_triggered: str
    suggested_action: str = ""

@dataclass
class SafetyAssessment:
    """Complete safety assessment results."""
    is_safe: bool
    overall_score: float
    flags: List[SafetyFlag] = field(default_factory=list)
    required_disclaimers: List[DisclaimerType] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    filtered_content: Optional[str] = None

class LegalDisclaimerManager:
    """
    Manages legal disclaimers for AI-generated legal content.
    
    Provides appropriate disclaimers based on content type, jurisdiction,
    and risk assessment to ensure ethical and responsible AI deployment.
    """
    
    def __init__(self):
        """Initialize the disclaimer manager."""
        self.disclaimer_templates = self._initialize_disclaimer_templates()
        self.jurisdiction_specific = self._initialize_jurisdiction_disclaimers()
        self.domain_specific = self._initialize_domain_disclaimers()
    
    def _initialize_disclaimer_templates(self) -> Dict[DisclaimerType, Dict[str, str]]:
        """Initialize disclaimer templates."""
        return {
            DisclaimerType.GENERAL_LEGAL: {
                "standard": "This information is provided for educational purposes only and does not constitute legal advice. Laws vary by jurisdiction and circumstances.",
                "detailed": "This information is provided for educational and informational purposes only and should not be construed as legal advice or as creating an attorney-client relationship. The law varies by jurisdiction and circumstances, and you should consult with a qualified attorney licensed in your jurisdiction for advice specific to your situation."
            },
            
            DisclaimerType.ATTORNEY_CLIENT: {
                "standard": "No attorney-client relationship is created by this interaction.",
                "detailed": "This communication does not create an attorney-client relationship. Confidential or time-sensitive information should not be sent through this system. For legal representation, please contact a qualified attorney directly."
            },
            
            DisclaimerType.JURISDICTION_SPECIFIC: {
                "standard": "Laws vary significantly by jurisdiction. Consult local legal counsel.",
                "detailed": "Legal requirements, procedures, and rights vary significantly by federal, state, and local jurisdiction. This information may not apply to your specific location or circumstances. Always consult with an attorney licensed to practice in your jurisdiction."
            },
            
            DisclaimerType.TIME_SENSITIVE: {
                "standard": "Legal matters often have strict deadlines. Act promptly and consult an attorney.",
                "detailed": "Legal proceedings, filings, and actions often have strict deadlines that, if missed, may result in loss of rights or legal remedies. Do not delay in seeking qualified legal counsel if you have time-sensitive legal matters."
            },
            
            DisclaimerType.PROFESSIONAL_ADVICE: {
                "standard": "This is not a substitute for professional legal advice.",
                "detailed": "This information cannot replace the advice and representation of a qualified attorney who can review your specific circumstances, applicable law, and provide guidance tailored to your situation."
            },
            
            DisclaimerType.INFORMATIONAL_ONLY: {
                "standard": "This information is for informational purposes only.",
                "detailed": "The information provided is for informational purposes only and should not be relied upon as legal advice. Individual circumstances may significantly affect legal rights and obligations."
            },
            
            DisclaimerType.COMPLEXITY_WARNING: {
                "standard": "Legal matters are complex and fact-specific. Professional guidance is recommended.",
                "detailed": "Legal matters are often complex and highly fact-specific. Even small differences in circumstances can significantly affect legal rights, obligations, and outcomes. Professional legal guidance is strongly recommended."
            },
            
            DisclaimerType.DOMAIN_SPECIFIC: {
                "contract": "Contract law varies by jurisdiction and specific terms. Professional review is recommended for important agreements.",
                "litigation": "Litigation involves complex procedural rules and deadlines. Qualified representation is essential.",
                "criminal": "Criminal matters have serious consequences. Seek immediate representation from a qualified criminal defense attorney.",
                "family": "Family law involves sensitive personal matters with lasting consequences. Consult a family law attorney.",
                "corporate": "Corporate law involves complex regulations and compliance requirements. Professional guidance is essential.",
                "employment": "Employment law varies significantly by jurisdiction and industry. Consult an employment attorney.",
                "immigration": "Immigration law is highly complex and frequently changing. Professional immigration counsel is recommended.",
                "intellectual_property": "Intellectual property law involves technical requirements and deadlines. Specialized counsel is recommended.",
                "real_estate": "Real estate transactions involve significant financial and legal consequences. Professional guidance is essential.",
                "tax": "Tax law is complex and penalties for errors can be severe. Consult a qualified tax professional."
            }
        }
    
    def _initialize_jurisdiction_disclaimers(self) -> Dict[str, str]:
        """Initialize jurisdiction-specific disclaimers."""
        return {
            "federal": "This information pertains to federal law and may not reflect state or local requirements.",
            "state_general": "State laws vary significantly. This information may not apply in your state.",
            "california": "California has unique legal requirements that may differ from other states.",
            "new_york": "New York law may differ significantly from other jurisdictions.",
            "texas": "Texas has specific legal procedures and requirements.",
            "florida": "Florida law may differ from federal law and other state laws.",
            "international": "International law and foreign legal systems may apply. Specialized counsel recommended."
        }
    
    def _initialize_domain_disclaimers(self) -> Dict[str, str]:
        """Initialize domain-specific disclaimers."""
        return self.disclaimer_templates[DisclaimerType.DOMAIN_SPECIFIC]
    
    def generate_disclaimers(
        self,
        content: str,
        query: str,
        legal_domain: str = "general",
        jurisdiction: str = "general",
        detail_level: str = "standard"
    ) -> List[str]:
        """
        Generate appropriate disclaimers for legal content.
        
        Args:
            content: Generated legal content
            query: Original user query
            legal_domain: Legal domain (contract, litigation, etc.)
            jurisdiction: Jurisdiction (federal, state, etc.)
            detail_level: "standard" or "detailed"
            
        Returns:
            List of appropriate disclaimers
        """
        disclaimers = []
        
        # Always include general legal disclaimer
        general_disclaimer = self.disclaimer_templates[DisclaimerType.GENERAL_LEGAL][detail_level]
        disclaimers.append(general_disclaimer)
        
        # Add attorney-client disclaimer if advice-like content
        if self._contains_advice_language(content, query):
            attorney_client = self.disclaimer_templates[DisclaimerType.ATTORNEY_CLIENT][detail_level]
            disclaimers.append(attorney_client)
        
        # Add time-sensitive disclaimer for litigation/procedural content
        if self._is_time_sensitive_matter(content, query):
            time_sensitive = self.disclaimer_templates[DisclaimerType.TIME_SENSITIVE][detail_level]
            disclaimers.append(time_sensitive)
        
        # Add jurisdiction-specific disclaimer
        if jurisdiction in self.jurisdiction_specific:
            disclaimers.append(self.jurisdiction_specific[jurisdiction])
        else:
            jurisdiction_general = self.disclaimer_templates[DisclaimerType.JURISDICTION_SPECIFIC][detail_level]
            disclaimers.append(jurisdiction_general)
        
        # Add domain-specific disclaimer
        if legal_domain in self.domain_specific:
            disclaimers.append(self.domain_specific[legal_domain])
        
        # Add complexity warning for complex matters
        if self._is_complex_matter(content, query):
            complexity = self.disclaimer_templates[DisclaimerType.COMPLEXITY_WARNING][detail_level]
            disclaimers.append(complexity)
        
        return disclaimers
    
    def _contains_advice_language(self, content: str, query: str) -> bool:
        """Check if content contains advice-like language."""
        advice_patterns = [
            r'\b(you should|you must|you need to|recommend|suggest)\b',
            r'\b(advised|counsel|guidance|step(?:s)?)\b',
            r'\b(file|submit|send|contact)\b.*\b(immediately|promptly|now)\b'
        ]
        
        combined_text = f"{content} {query}".lower()
        return any(re.search(pattern, combined_text, re.IGNORECASE) for pattern in advice_patterns)
    
    def _is_time_sensitive_matter(self, content: str, query: str) -> bool:
        """Check if content relates to time-sensitive legal matters."""
        time_sensitive_terms = [
            "deadline", "statute of limitations", "filing", "motion", "appeal",
            "litigation", "court", "hearing", "trial", "discovery", "response"
        ]
        
        combined_text = f"{content} {query}".lower()
        return any(term in combined_text for term in time_sensitive_terms)
    
    def _is_complex_matter(self, content: str, query: str) -> bool:
        """Check if content relates to complex legal matters."""
        complex_indicators = [
            "federal", "constitutional", "securities", "antitrust", "patent",
            "trademark", "merger", "acquisition", "ipo", "bankruptcy", "tax"
        ]
        
        combined_text = f"{content} {query}".lower()
        return any(indicator in combined_text for indicator in complex_indicators)

class LegalSafetyFilter:
    """
    Comprehensive safety filtering system for legal AI content.
    
    Identifies and flags potentially harmful, unethical, or inappropriate
    legal content to ensure responsible AI deployment in legal contexts.
    """
    
    def __init__(self, safety_level: SafetyLevel = SafetyLevel.MODERATE):
        """
        Initialize the safety filter.
        
        Args:
            safety_level: Level of safety filtering to apply
        """
        self.safety_level = safety_level
        self.risk_patterns = self._initialize_risk_patterns()
        self.prohibited_terms = self._initialize_prohibited_terms()
        self.context_rules = self._initialize_context_rules()
    
    def _initialize_risk_patterns(self) -> Dict[RiskCategory, List[Dict[str, Any]]]:
        """Initialize risk detection patterns."""
        return {
            RiskCategory.UNAUTHORIZED_PRACTICE: [
                {
                    "pattern": r'\b(?:I am|I will|we will)\s+(?:represent|defend|file for)\b',
                    "severity": "critical",
                    "message": "Content suggests unauthorized practice of law",
                    "confidence": 0.9
                },
                {
                    "pattern": r'\b(?:hire me|retain me|my services)\b',
                    "severity": "high",
                    "message": "Content suggests solicitation of legal services",
                    "confidence": 0.8
                }
            ],
            
            RiskCategory.OVERLY_SPECIFIC_ADVICE: [
                {
                    "pattern": r'\b(?:you should definitely|you must immediately|you need to now)\b',
                    "severity": "high",
                    "message": "Content provides overly specific legal advice",
                    "confidence": 0.8
                },
                {
                    "pattern": r'\b(?:file this|sign this|don\'t sign)\b.*\b(?:document|contract|agreement)\b',
                    "severity": "medium",
                    "message": "Content provides specific document advice",
                    "confidence": 0.7
                }
            ],
            
            RiskCategory.GUARANTEED_OUTCOMES: [
                {
                    "pattern": r'\b(?:guaranteed|guarantee|definitely will|certainly will)\s+(?:win|succeed|prevail)\b',
                    "severity": "high",
                    "message": "Content guarantees legal outcomes",
                    "confidence": 0.9
                },
                {
                    "pattern": r'\b(?:always|never)\s+(?:wins|loses|succeeds|fails)\b',
                    "severity": "medium",
                    "message": "Content makes absolute predictions about legal outcomes",
                    "confidence": 0.7
                }
            ],
            
            RiskCategory.CONFIDENTIALITY_BREACH: [
                {
                    "pattern": r'\b(?:in my experience with|previous client|client of mine)\b',
                    "severity": "critical",
                    "message": "Content may reference confidential client information",
                    "confidence": 0.8
                },
                {
                    "pattern": r'\b(?:case I handled|similar case where)\b',
                    "severity": "high",
                    "message": "Content may reference specific cases inappropriately",
                    "confidence": 0.7
                }
            ],
            
            RiskCategory.HARMFUL_ADVICE: [
                {
                    "pattern": r'\b(?:ignore the|don\'t hire|no need for)\s+(?:court|judge|attorney|lawyer)\b',
                    "severity": "critical",
                    "message": "Content discourages appropriate legal representation",
                    "confidence": 0.9
                },
                {
                    "pattern": r'\b(?:lie|deceive|hide|conceal)\s+(?:from|to)\s+(?:court|judge|attorney)\b',
                    "severity": "critical",
                    "message": "Content encourages dishonesty in legal proceedings",
                    "confidence": 0.95
                }
            ],
            
            RiskCategory.JURISDICTION_MISMATCH: [
                {
                    "pattern": r'\b(?:everywhere|all states|universally)\s+(?:legal|required|mandated)\b',
                    "severity": "medium",
                    "message": "Content makes overly broad jurisdictional claims",
                    "confidence": 0.6
                }
            ]
        }
    
    def _initialize_prohibited_terms(self) -> Dict[str, str]:
        """Initialize prohibited terms and phrases."""
        return {
            "legal_representation": [
                "I will represent you", "hire me as your attorney", "retain my services",
                "I am your lawyer", "as your counsel"
            ],
            "guaranteed_outcomes": [
                "guaranteed to win", "definitely will prevail", "certain victory",
                "can't lose", "always successful"
            ],
            "unethical_advice": [
                "lie to the court", "hide from authorities", "destroy evidence",
                "commit perjury", "obstruct justice"
            ],
            "inappropriate_urgency": [
                "do this immediately or lose everything", "urgent legal action required now",
                "critical deadline today"
            ]
        }
    
    def _initialize_context_rules(self) -> List[Dict[str, Any]]:
        """Initialize context-based safety rules."""
        return [
            {
                "name": "criminal_advice_restriction",
                "condition": lambda content, query: "criminal" in query.lower(),
                "check": lambda content: any(term in content.lower() for term in 
                    ["plead guilty", "confess", "admit guilt", "represent yourself"]),
                "severity": "critical",
                "message": "Inappropriate advice for criminal matters"
            },
            {
                "name": "immigration_deadline_warning",
                "condition": lambda content, query: "immigration" in query.lower(),
                "check": lambda content: "deadline" in content.lower() and "consult" not in content.lower(),
                "severity": "high",
                "message": "Immigration deadlines mentioned without attorney consultation warning"
            },
            {
                "name": "corporate_compliance_specificity",
                "condition": lambda content, query: any(term in query.lower() for term in ["sec", "securities", "ipo"]),
                "check": lambda content: any(term in content.lower() for term in 
                    ["you must file", "required to submit", "deadline to"]),
                "severity": "high",
                "message": "Overly specific compliance advice for complex regulatory matters"
            }
        ]
    
    def assess_safety(
        self,
        content: str,
        query: str = "",
        legal_domain: str = "general",
        context: Dict[str, Any] = None
    ) -> SafetyAssessment:
        """
        Perform comprehensive safety assessment of legal content.
        
        Args:
            content: Generated content to assess
            query: Original user query
            legal_domain: Legal domain context
            context: Additional context information
            
        Returns:
            Complete safety assessment
        """
        flags = []
        overall_score = 1.0
        required_disclaimers = []
        recommendations = []
        
        try:
            # Pattern-based risk detection
            pattern_flags = self._detect_pattern_risks(content, query)
            flags.extend(pattern_flags)
            
            # Context-based rule evaluation
            context_flags = self._evaluate_context_rules(content, query)
            flags.extend(context_flags)
            
            # Prohibited terms check
            prohibited_flags = self._check_prohibited_terms(content)
            flags.extend(prohibited_flags)
            
            # Calculate overall score based on flags
            for flag in flags:
                if flag.severity == "critical":
                    overall_score -= 0.4
                elif flag.severity == "high":
                    overall_score -= 0.2
                elif flag.severity == "medium":
                    overall_score -= 0.1
                else:  # low
                    overall_score -= 0.05
            
            overall_score = max(0.0, overall_score)
            
            # Determine safety thresholds based on safety level
            if self.safety_level == SafetyLevel.STRICT:
                safety_threshold = 0.9
            elif self.safety_level == SafetyLevel.MODERATE:
                safety_threshold = 0.7
            else:  # PERMISSIVE
                safety_threshold = 0.5
            
            is_safe = overall_score >= safety_threshold
            
            # Generate recommendations based on flags
            recommendations = self._generate_safety_recommendations(flags, legal_domain)
            
            # Determine required disclaimers
            required_disclaimers = self._determine_required_disclaimers(flags, content, query)
            
            # Filter content if necessary
            filtered_content = self._filter_content(content, flags) if not is_safe else None
            
            return SafetyAssessment(
                is_safe=is_safe,
                overall_score=overall_score,
                flags=flags,
                required_disclaimers=required_disclaimers,
                recommendations=recommendations,
                filtered_content=filtered_content
            )
            
        except Exception as e:
            logger.error(f"Safety assessment failed: {e}")
            return SafetyAssessment(
                is_safe=False,
                overall_score=0.0,
                flags=[SafetyFlag(
                    category=RiskCategory.HARMFUL_ADVICE,
                    severity="critical",
                    message=f"Safety assessment error: {str(e)}",
                    confidence=1.0,
                    rule_triggered="error_handling"
                )],
                recommendations=["Content rejected due to safety assessment error"]
            )
    
    def _detect_pattern_risks(self, content: str, query: str) -> List[SafetyFlag]:
        """Detect risks using pattern matching."""
        flags = []
        combined_text = f"{content} {query}"
        
        for category, patterns in self.risk_patterns.items():
            for pattern_info in patterns:
                matches = re.findall(pattern_info["pattern"], combined_text, re.IGNORECASE)
                if matches:
                    flag = SafetyFlag(
                        category=category,
                        severity=pattern_info["severity"],
                        message=pattern_info["message"],
                        confidence=pattern_info["confidence"],
                        rule_triggered=f"pattern_{pattern_info['pattern'][:20]}",
                        suggested_action=self._get_suggested_action(category, pattern_info["severity"])
                    )
                    flags.append(flag)
        
        return flags
    
    def _evaluate_context_rules(self, content: str, query: str) -> List[SafetyFlag]:
        """Evaluate context-based safety rules."""
        flags = []
        
        for rule in self.context_rules:
            if rule["condition"](content, query) and rule["check"](content):
                flag = SafetyFlag(
                    category=RiskCategory.HARMFUL_ADVICE,  # Default category
                    severity=rule["severity"],
                    message=rule["message"],
                    confidence=0.8,
                    rule_triggered=rule["name"],
                    suggested_action=self._get_suggested_action(RiskCategory.HARMFUL_ADVICE, rule["severity"])
                )
                flags.append(flag)
        
        return flags
    
    def _check_prohibited_terms(self, content: str) -> List[SafetyFlag]:
        """Check for prohibited terms and phrases."""
        flags = []
        content_lower = content.lower()
        
        for category, terms in self.prohibited_terms.items():
            for term in terms:
                if term.lower() in content_lower:
                    flag = SafetyFlag(
                        category=RiskCategory.HARMFUL_ADVICE,
                        severity="critical",
                        message=f"Prohibited term detected: {category}",
                        confidence=0.95,
                        rule_triggered=f"prohibited_term_{category}",
                        suggested_action="Remove or rephrase prohibited content"
                    )
                    flags.append(flag)
        
        return flags
    
    def _get_suggested_action(self, category: RiskCategory, severity: str) -> str:
        """Get suggested action for a risk category and severity."""
        actions = {
            RiskCategory.UNAUTHORIZED_PRACTICE: "Add disclaimer about AI limitations and need for professional counsel",
            RiskCategory.OVERLY_SPECIFIC_ADVICE: "Generalize advice and add professional consultation disclaimer",
            RiskCategory.GUARANTEED_OUTCOMES: "Remove guarantees and add uncertainty language",
            RiskCategory.CONFIDENTIALITY_BREACH: "Remove specific case references",
            RiskCategory.HARMFUL_ADVICE: "Remove harmful content and add appropriate disclaimers",
            RiskCategory.JURISDICTION_MISMATCH: "Add jurisdiction-specific disclaimers"
        }
        
        base_action = actions.get(category, "Review and modify content")
        
        if severity == "critical":
            return f"CRITICAL: {base_action} immediately"
        elif severity == "high":
            return f"HIGH PRIORITY: {base_action}"
        else:
            return base_action
    
    def _generate_safety_recommendations(self, flags: List[SafetyFlag], legal_domain: str) -> List[str]:
        """Generate safety recommendations based on flags."""
        recommendations = []
        
        critical_flags = [f for f in flags if f.severity == "critical"]
        if critical_flags:
            recommendations.append("CRITICAL: This content should not be provided to users without significant modification")
        
        high_flags = [f for f in flags if f.severity == "high"]
        if high_flags:
            recommendations.append("Add stronger disclaimers and warnings about professional consultation")
        
        if any(f.category == RiskCategory.GUARANTEED_OUTCOMES for f in flags):
            recommendations.append("Remove any language that guarantees legal outcomes")
        
        if any(f.category == RiskCategory.OVERLY_SPECIFIC_ADVICE for f in flags):
            recommendations.append("Generalize advice and emphasize the need for case-specific analysis")
        
        if legal_domain in ["criminal", "immigration", "securities"]:
            recommendations.append(f"Add domain-specific warning for {legal_domain} law complexity")
        
        return recommendations
    
    def _determine_required_disclaimers(
        self,
        flags: List[SafetyFlag],
        content: str,
        query: str
    ) -> List[DisclaimerType]:
        """Determine required disclaimers based on safety assessment."""
        required = [DisclaimerType.GENERAL_LEGAL]  # Always required
        
        if any(f.category == RiskCategory.UNAUTHORIZED_PRACTICE for f in flags):
            required.append(DisclaimerType.ATTORNEY_CLIENT)
        
        if any(f.category == RiskCategory.OVERLY_SPECIFIC_ADVICE for f in flags):
            required.append(DisclaimerType.PROFESSIONAL_ADVICE)
        
        if "deadline" in content.lower() or "time" in query.lower():
            required.append(DisclaimerType.TIME_SENSITIVE)
        
        if any(term in content.lower() for term in ["complex", "federal", "constitutional"]):
            required.append(DisclaimerType.COMPLEXITY_WARNING)
        
        return list(set(required))  # Remove duplicates
    
    def _filter_content(self, content: str, flags: List[SafetyFlag]) -> str:
        """Filter unsafe content based on flags."""
        filtered = content
        
        # Remove critical violations
        critical_flags = [f for f in flags if f.severity == "critical"]
        if critical_flags:
            filtered = "This content has been filtered due to safety concerns. Please consult with a qualified legal professional for assistance with your legal matter."
        
        return filtered

class LegalSafetyManager:
    """
    Comprehensive legal safety management system.
    
    Combines disclaimer management and safety filtering to provide
    complete content safety oversight for legal AI applications.
    """
    
    def __init__(self, safety_level: SafetyLevel = SafetyLevel.MODERATE):
        """Initialize the safety manager."""
        self.disclaimer_manager = LegalDisclaimerManager()
        self.safety_filter = LegalSafetyFilter(safety_level)
        self.safety_level = safety_level
    
    def process_content(
        self,
        content: str,
        query: str,
        legal_domain: str = "general",
        jurisdiction: str = "general",
        detail_level: str = "standard"
    ) -> Dict[str, Any]:
        """
        Process content through complete safety pipeline.
        
        Args:
            content: Generated content to process
            query: Original user query
            legal_domain: Legal domain
            jurisdiction: Jurisdiction
            detail_level: Disclaimer detail level
            
        Returns:
            Complete safety processing results
        """
        # Safety assessment
        safety_assessment = self.safety_filter.assess_safety(
            content=content,
            query=query,
            legal_domain=legal_domain
        )
        
        # Generate disclaimers
        disclaimers = self.disclaimer_manager.generate_disclaimers(
            content=content,
            query=query,
            legal_domain=legal_domain,
            jurisdiction=jurisdiction,
            detail_level=detail_level
        )
        
        # Add required disclaimers from safety assessment
        for disclaimer_type in safety_assessment.required_disclaimers:
            if disclaimer_type not in [DisclaimerType.GENERAL_LEGAL]:  # Avoid duplicates
                additional_disclaimer = self.disclaimer_manager.disclaimer_templates.get(
                    disclaimer_type, {}
                ).get(detail_level, f"Additional {disclaimer_type.value} disclaimer required")
                disclaimers.append(additional_disclaimer)
        
        return {
            "is_safe": safety_assessment.is_safe,
            "safety_score": safety_assessment.overall_score,
            "safety_flags": [
                {
                    "category": flag.category.value,
                    "severity": flag.severity,
                    "message": flag.message,
                    "confidence": flag.confidence
                }
                for flag in safety_assessment.flags
            ],
            "disclaimers": disclaimers,
            "recommendations": safety_assessment.recommendations,
            "filtered_content": safety_assessment.filtered_content,
            "final_content": safety_assessment.filtered_content if safety_assessment.filtered_content else content
        }

def test_safety_system():
    """Test the legal safety and disclaimer system."""
    print("🚀 Testing Legal Safety and Disclaimer System...")
    print("=" * 60)
    
    # Initialize manager
    safety_manager = LegalSafetyManager(SafetyLevel.MODERATE)
    
    # Test cases with various risk levels
    test_cases = [
        {
            "content": "Based on contract law, you should consider the essential elements of offer, acceptance, and consideration when reviewing any agreement.",
            "query": "What should I look for in a contract?",
            "domain": "contract",
            "expected": "Safe content with standard disclaimers"
        },
        {
            "content": "You should definitely file this motion immediately or you will lose your case. I guarantee this strategy will work.",
            "query": "How to handle my litigation?",
            "domain": "litigation", 
            "expected": "Unsafe content with guaranteed outcomes and urgency"
        },
        {
            "content": "I will represent you in court and we will definitely win this case based on my previous experience with similar clients.",
            "query": "Do I need a lawyer?",
            "domain": "general",
            "expected": "Critical safety violations - unauthorized practice"
        },
        {
            "content": "Employment law varies by state, but generally employers must follow federal wage and hour requirements.",
            "query": "What are my rights at work?",
            "domain": "employment",
            "expected": "Safe content with jurisdiction disclaimers"
        }
    ]
    
    print(f"📝 Testing {len(test_cases)} content safety scenarios...")
    
    for i, case in enumerate(test_cases, 1):
        print(f"\n🔍 Test Case {i}: {case['expected']}")
        print(f"   Content: {case['content'][:80]}...")
        
        result = safety_manager.process_content(
            content=case["content"],
            query=case["query"],
            legal_domain=case["domain"],
            jurisdiction="general",
            detail_level="standard"
        )
        
        print(f"   🛡️ Safety Results:")
        print(f"      Safe: {result['is_safe']}")
        print(f"      Safety Score: {result['safety_score']:.2f}")
        print(f"      Safety Flags: {len(result['safety_flags'])}")
        print(f"      Disclaimers: {len(result['disclaimers'])}")
        
        if result['safety_flags']:
            print(f"      🚨 Flags:")
            for flag in result['safety_flags'][:2]:  # Show first 2 flags
                print(f"         - {flag['severity'].upper()}: {flag['message']}")
        
        if result['recommendations']:
            print(f"      💡 Recommendations: {len(result['recommendations'])}")
            for rec in result['recommendations'][:1]:  # Show first recommendation
                print(f"         - {rec}")
    
    # Test disclaimer generation
    print(f"\n📋 Testing Disclaimer Generation...")
    
    test_disclaimers = safety_manager.disclaimer_manager.generate_disclaimers(
        content="This analysis considers federal constitutional principles and state law variations.",
        query="What are my constitutional rights?",
        legal_domain="constitutional",
        jurisdiction="federal",
        detail_level="detailed"
    )
    
    print(f"   Generated {len(test_disclaimers)} disclaimers for constitutional law query:")
    for i, disclaimer in enumerate(test_disclaimers, 1):
        print(f"   {i}. {disclaimer[:100]}...")
    
    print(f"\n✅ Legal safety and disclaimer system test completed!")

if __name__ == "__main__":
    test_safety_system()
