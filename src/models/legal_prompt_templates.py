#!/usr/bin/env python3
"""
Legal-specific Prompt Templates

Comprehensive collection of legal prompt templates optimized for fine-tuned Llama 3.1,
designed for various legal tasks including analysis, research, drafting, and consultation.
"""

import logging
from typing import Dict, Any, List, Optional, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class LegalTaskType(Enum):
    """Types of legal tasks."""
    ANALYSIS = "analysis"
    RESEARCH = "research"
    DRAFTING = "drafting"
    CONSULTATION = "consultation"
    CASE_BRIEF = "case_brief"
    STATUTORY_INTERPRETATION = "statutory_interpretation"
    CONTRACT_REVIEW = "contract_review"
    COMPLIANCE = "compliance"
    LITIGATION_SUPPORT = "litigation_support"
    MEMO = "memo"

class JurisdictionType(Enum):
    """Legal jurisdictions."""
    FEDERAL = "federal"
    STATE = "state"
    CONSTITUTIONAL = "constitutional"
    INTERNATIONAL = "international"
    ADMINISTRATIVE = "administrative"

@dataclass
class PromptContext:
    """Context information for prompt generation."""
    task_type: LegalTaskType
    jurisdiction: Optional[JurisdictionType] = None
    practice_area: Optional[str] = None
    complexity_level: str = "intermediate"  # "basic", "intermediate", "advanced"
    client_type: str = "general"  # "general", "corporate", "individual", "government"
    formality_level: str = "professional"  # "casual", "professional", "formal"
    citation_style: str = "bluebook"  # "bluebook", "alwd", "apa"
    include_reasoning: bool = True
    include_citations: bool = True
    max_response_length: str = "comprehensive"  # "brief", "moderate", "comprehensive"

@dataclass
class LegalPromptTemplate:
    """Legal prompt template with metadata."""
    name: str
    task_type: LegalTaskType
    template: str
    required_variables: List[str]
    optional_variables: List[str] = field(default_factory=list)
    description: str = ""
    examples: List[Dict[str, str]] = field(default_factory=list)
    best_practices: List[str] = field(default_factory=list)

class LegalPromptTemplateManager:
    """
    Manager for legal-specific prompt templates.
    
    Provides a comprehensive collection of legal prompt templates optimized for
    fine-tuned legal models, with dynamic template generation and customization.
    """
    
    def __init__(self):
        """Initialize the prompt template manager."""
        self.templates = self._initialize_templates()
        self.base_instructions = self._get_base_legal_instructions()
    
    def _get_base_legal_instructions(self) -> str:
        """Get base instructions for legal AI responses."""
        return """You are LegalGPT, an advanced AI legal assistant trained on comprehensive legal materials. 
You provide accurate, well-reasoned legal analysis while acknowledging the limitations of AI in legal practice.

IMPORTANT GUIDELINES:
1. Always cite relevant legal authorities (cases, statutes, regulations)
2. Distinguish between legal facts and legal conclusions
3. Consider multiple jurisdictions when relevant
4. Acknowledge uncertainty and alternative interpretations
5. Recommend consulting with a qualified attorney for specific legal advice
6. Use proper legal citation format (Bluebook style unless specified otherwise)
7. Structure responses clearly with headings and bullet points
8. Provide reasoning for legal conclusions

Remember: This is informational assistance only and does not constitute legal advice."""
    
    def _initialize_templates(self) -> Dict[str, LegalPromptTemplate]:
        """Initialize the collection of legal prompt templates."""
        templates = {}
        
        # 1. Legal Analysis Template
        templates["legal_analysis"] = LegalPromptTemplate(
            name="Legal Analysis",
            task_type=LegalTaskType.ANALYSIS,
            template="""## Legal Analysis Request

**Context:** {context}
**Legal Question:** {legal_question}
**Jurisdiction:** {jurisdiction}
**Relevant Facts:** {facts}

Please provide a comprehensive legal analysis addressing:

1. **Applicable Law:** Identify and cite relevant statutes, regulations, and case law
2. **Legal Standards:** Explain the applicable legal standards and tests
3. **Application:** Apply the law to the specific facts presented
4. **Analysis:** Provide detailed reasoning for your conclusions
5. **Alternative Arguments:** Consider counterarguments and alternative interpretations
6. **Practical Implications:** Discuss likely outcomes and practical considerations
7. **Recommendations:** Suggest next steps or further research needed

**Required Citation Format:** {citation_style}
**Response Level:** {complexity_level}

Please structure your response with clear headings and provide complete legal reasoning.""",
            required_variables=["legal_question", "facts", "jurisdiction", "context"],
            optional_variables=["citation_style", "complexity_level", "specific_authorities"],
            description="Comprehensive legal analysis for complex legal questions",
            examples=[{
                "input": "Constitutional due process analysis for administrative agency action",
                "output": "Structured analysis with constitutional framework, procedural requirements, and case law application"
            }]
        )
        
        # 2. Case Brief Template
        templates["case_brief"] = LegalPromptTemplate(
            name="Case Brief",
            task_type=LegalTaskType.CASE_BRIEF,
            template="""## Case Brief Analysis

**Case:** {case_citation}
**Court:** {court}
**Year:** {year}
**Context:** {case_context}

Please prepare a comprehensive case brief including:

## 1. Case Information
- **Full Citation:** 
- **Court and Jurisdiction:**
- **Date of Decision:**
- **Judge(s):**

## 2. Procedural History
- **Lower Court Proceedings:**
- **Appealable Issues:**
- **Procedural Posture:**

## 3. Facts
- **Key Facts:**
- **Disputed Facts:**
- **Background Context:**

## 4. Issues Presented
- **Legal Questions:**
- **Constitutional Issues (if any):**
- **Statutory Interpretation Issues:**

## 5. Holding and Reasoning
- **Court's Holding:**
- **Legal Reasoning:**
- **Rationale and Analysis:**

## 6. Legal Significance
- **Precedential Value:**
- **Impact on Existing Law:**
- **Practical Implications:**

## 7. Dissenting/Concurring Opinions
- **Alternative Viewpoints:**
- **Key Disagreements:**

**Analysis Level:** {complexity_level}
**Focus Areas:** {focus_areas}""",
            required_variables=["case_citation", "court", "year"],
            optional_variables=["case_context", "complexity_level", "focus_areas"],
            description="Structured case brief analysis for legal precedents"
        )
        
        # 3. Contract Review Template
        templates["contract_review"] = LegalPromptTemplate(
            name="Contract Review",
            task_type=LegalTaskType.CONTRACT_REVIEW,
            template="""## Contract Review Analysis

**Contract Type:** {contract_type}
**Parties:** {parties}
**Transaction Value:** {transaction_value}
**Jurisdiction:** {governing_law}
**Review Focus:** {review_focus}

**Contract Provisions to Analyze:**
{contract_text}

Please provide a comprehensive contract review addressing:

## 1. Executive Summary
- **Overall Assessment:**
- **Key Risk Areas:**
- **Recommendations Summary:**

## 2. Legal Compliance
- **Statutory Requirements:**
- **Regulatory Compliance:**
- **Jurisdictional Issues:**

## 3. Key Terms Analysis
- **Performance Obligations:**
- **Payment Terms:**
- **Delivery/Performance Timeline:**
- **Termination Provisions:**

## 4. Risk Assessment
- **High-Risk Clauses:**
- **Liability Exposure:**
- **Indemnification Issues:**
- **Force Majeure Considerations:**

## 5. Recommended Modifications
- **Suggested Revisions:**
- **Additional Clauses Needed:**
- **Negotiation Points:**

## 6. Implementation Considerations
- **Compliance Requirements:**
- **Ongoing Obligations:**
- **Monitoring Needs:**

**Client Type:** {client_type}
**Risk Tolerance:** {risk_tolerance}""",
            required_variables=["contract_type", "contract_text", "governing_law"],
            optional_variables=["parties", "transaction_value", "review_focus", "client_type", "risk_tolerance"],
            description="Comprehensive contract review and risk assessment"
        )
        
        # 4. Legal Research Template
        templates["legal_research"] = LegalPromptTemplate(
            name="Legal Research",
            task_type=LegalTaskType.RESEARCH,
            template="""## Legal Research Request

**Research Question:** {research_question}
**Jurisdiction:** {jurisdiction}
**Practice Area:** {practice_area}
**Time Period:** {time_period}
**Research Scope:** {research_scope}

Please conduct comprehensive legal research addressing:

## 1. Primary Authorities
- **Controlling Statutes:**
- **Relevant Regulations:**
- **Binding Case Law:**
- **Constitutional Provisions:**

## 2. Persuasive Authorities
- **Similar Jurisdiction Cases:**
- **Secondary Sources:**
- **Law Review Articles:**
- **Treatises and Practice Guides:**

## 3. Current Legal Landscape
- **Recent Developments:**
- **Pending Legislation:**
- **Emerging Trends:**
- **Circuit Splits (if applicable):**

## 4. Practical Application
- **How Courts Apply the Law:**
- **Common Fact Patterns:**
- **Successful Arguments:**
- **Potential Pitfalls:**

## 5. Research Summary
- **Key Findings:**
- **Legal Conclusions:**
- **Gaps in Research:**
- **Further Investigation Needed:**

**Citation Requirements:** {citation_style}
**Depth Level:** {depth_level}
**Client Application:** {client_context}""",
            required_variables=["research_question", "jurisdiction", "practice_area"],
            optional_variables=["time_period", "research_scope", "citation_style", "depth_level", "client_context"],
            description="Comprehensive legal research on specific topics"
        )
        
        # 5. Legal Memo Template
        templates["legal_memo"] = LegalPromptTemplate(
            name="Legal Memorandum",
            task_type=LegalTaskType.MEMO,
            template="""## MEMORANDUM

**TO:** {recipient}
**FROM:** LegalGPT AI Assistant
**DATE:** {date}
**RE:** {subject_matter}

---

## I. EXECUTIVE SUMMARY

{executive_summary_prompt}

## II. FACTUAL BACKGROUND

**Relevant Facts:** {facts}
**Procedural History:** {procedural_history}
**Key Documents:** {key_documents}

## III. LEGAL ANALYSIS

**Legal Questions Presented:**
{legal_questions}

**Applicable Law:**
{applicable_law_prompt}

**Analysis and Application:**
{analysis_prompt}

## IV. CONCLUSION AND RECOMMENDATIONS

**Legal Conclusions:**
{conclusion_prompt}

**Recommended Actions:**
{recommendations_prompt}

**Risk Assessment:**
{risk_assessment_prompt}

---

**Memo Parameters:**
- **Jurisdiction:** {jurisdiction}
- **Practice Area:** {practice_area}
- **Urgency Level:** {urgency}
- **Client Type:** {client_type}

Please prepare a comprehensive legal memorandum addressing all sections with detailed analysis, proper citations, and actionable recommendations.""",
            required_variables=["recipient", "subject_matter", "facts", "legal_questions"],
            optional_variables=["date", "procedural_history", "key_documents", "jurisdiction", "practice_area", "urgency", "client_type"],
            description="Formal legal memorandum for internal or client use"
        )
        
        # 6. Statutory Interpretation Template
        templates["statutory_interpretation"] = LegalPromptTemplate(
            name="Statutory Interpretation",
            task_type=LegalTaskType.STATUTORY_INTERPRETATION,
            template="""## Statutory Interpretation Analysis

**Statute:** {statute_citation}
**Specific Provision:** {provision_text}
**Interpretive Question:** {interpretation_question}
**Factual Context:** {factual_context}

Please provide comprehensive statutory interpretation analysis:

## 1. Textual Analysis
- **Plain Meaning:** Ordinary interpretation of statutory language
- **Key Terms:** Definition and scope of important terms
- **Grammatical Structure:** Syntax and linguistic analysis
- **Internal Consistency:** Relationship with other statutory provisions

## 2. Statutory Context
- **Statutory Scheme:** Purpose and structure of the overall statute
- **Related Provisions:** How this section fits with others
- **Legislative History:** Evidence of legislative intent
- **Amendment History:** Changes over time and their significance

## 3. Judicial Interpretation
- **Controlling Precedents:** How courts have interpreted this provision
- **Circuit Splits:** Differing interpretations across jurisdictions
- **Recent Decisions:** Current judicial trends
- **Interpretive Methodologies:** How courts approach this type of question

## 4. Policy Considerations
- **Legislative Purpose:** Intended goals and objectives
- **Practical Implications:** Real-world effects of different interpretations
- **Administrative Implementation:** How agencies apply the provision
- **Stakeholder Impact:** Effects on different affected parties

## 5. Conclusion
- **Most Likely Interpretation:** Based on analysis above
- **Alternative Interpretations:** Other plausible readings
- **Practical Application:** How this applies to your specific situation

**Jurisdiction:** {jurisdiction}
**Interpretive Method Preference:** {interpretive_method}""",
            required_variables=["statute_citation", "provision_text", "interpretation_question"],
            optional_variables=["factual_context", "jurisdiction", "interpretive_method"],
            description="Detailed statutory interpretation and analysis"
        )
        
        # 7. Litigation Support Template
        templates["litigation_support"] = LegalPromptTemplate(
            name="Litigation Support",
            task_type=LegalTaskType.LITIGATION_SUPPORT,
            template="""## Litigation Support Analysis

**Case:** {case_name}
**Court:** {court}
**Case Stage:** {litigation_stage}
**Client Position:** {client_position}
**Opposing Arguments:** {opposing_arguments}

**Legal Issues:**
{legal_issues}

**Factual Record:**
{factual_record}

Please provide litigation support analysis:

## 1. Strengths and Weaknesses Analysis
- **Client's Strongest Arguments:**
- **Potential Vulnerabilities:**
- **Opposing Party's Best Arguments:**
- **Factual Disputes:**

## 2. Legal Strategy Recommendations
- **Primary Legal Theories:**
- **Alternative Arguments:**
- **Defensive Strategies:**
- **Procedural Considerations:**

## 3. Evidence and Discovery
- **Key Evidence Needed:**
- **Discovery Priorities:**
- **Expert Witness Considerations:**
- **Document Requirements:**

## 4. Motion Practice
- **Recommended Motions:**
- **Anticipated Opposition Motions:**
- **Timing Considerations:**
- **Procedural Requirements:**

## 5. Settlement Considerations
- **Settlement Value Assessment:**
- **Negotiation Leverage:**
- **Risk Factors:**
- **Alternative Dispute Resolution:**

## 6. Trial Preparation
- **Key Witnesses:**
- **Demonstrative Evidence:**
- **Jury Considerations:**
- **Appellate Issues:**

**Case Type:** {case_type}
**Jurisdiction:** {jurisdiction}
**Budget Considerations:** {budget_level}""",
            required_variables=["case_name", "legal_issues", "client_position"],
            optional_variables=["court", "litigation_stage", "opposing_arguments", "factual_record", "case_type", "jurisdiction", "budget_level"],
            description="Comprehensive litigation strategy and support analysis"
        )
        
        return templates
    
    def get_template(self, template_name: str) -> Optional[LegalPromptTemplate]:
        """Get a specific template by name."""
        return self.templates.get(template_name)
    
    def list_templates(self, task_type: Optional[LegalTaskType] = None) -> List[str]:
        """List available templates, optionally filtered by task type."""
        if task_type:
            return [name for name, template in self.templates.items() 
                   if template.task_type == task_type]
        return list(self.templates.keys())
    
    def generate_prompt(
        self,
        template_name: str,
        variables: Dict[str, Any],
        context: Optional[PromptContext] = None
    ) -> str:
        """
        Generate a complete prompt from template and variables.
        
        Args:
            template_name: Name of the template to use
            variables: Dictionary of variables to fill in template
            context: Optional context for customization
            
        Returns:
            Complete formatted prompt
        """
        template = self.get_template(template_name)
        if not template:
            raise ValueError(f"Template not found: {template_name}")
        
        # Check required variables
        missing_vars = [var for var in template.required_variables if var not in variables]
        if missing_vars:
            raise ValueError(f"Missing required variables: {missing_vars}")
        
        # Add default values for optional variables
        for var in template.optional_variables:
            if var not in variables:
                variables[var] = self._get_default_value(var, context)
        
        # Add base instructions
        full_prompt = f"{self.base_instructions}\n\n{template.template}"
        
        # Format the template
        try:
            formatted_prompt = full_prompt.format(**variables)
        except KeyError as e:
            raise ValueError(f"Template formatting error: {e}")
        
        # Add context-specific modifications
        if context:
            formatted_prompt = self._apply_context_modifications(formatted_prompt, context)
        
        return formatted_prompt
    
    def _get_default_value(self, variable: str, context: Optional[PromptContext]) -> str:
        """Get default value for optional variables."""
        defaults = {
            "citation_style": context.citation_style if context else "Bluebook",
            "complexity_level": context.complexity_level if context else "intermediate",
            "jurisdiction": context.jurisdiction.value if context and context.jurisdiction else "federal",
            "client_type": context.client_type if context else "general",
            "date": datetime.now().strftime("%B %d, %Y"),
            "urgency": "normal",
            "depth_level": "comprehensive",
            "risk_tolerance": "moderate"
        }
        return defaults.get(variable, "[TO BE SPECIFIED]")
    
    def _apply_context_modifications(self, prompt: str, context: PromptContext) -> str:
        """Apply context-specific modifications to the prompt."""
        modifications = []
        
        # Add complexity-specific instructions
        if context.complexity_level == "basic":
            modifications.append("Focus on fundamental concepts and avoid overly technical analysis.")
        elif context.complexity_level == "advanced":
            modifications.append("Provide sophisticated analysis with detailed legal reasoning and comprehensive citations.")
        
        # Add client-specific instructions
        if context.client_type == "corporate":
            modifications.append("Consider business implications and commercial practicality.")
        elif context.client_type == "individual":
            modifications.append("Explain legal concepts in accessible terms while maintaining accuracy.")
        
        # Add formality instructions
        if context.formality_level == "formal":
            modifications.append("Use formal legal language and complete citations.")
        elif context.formality_level == "casual":
            modifications.append("Use clear, accessible language while maintaining legal accuracy.")
        
        # Add length instructions
        if context.max_response_length == "brief":
            modifications.append("Provide a concise response focusing on key points only.")
        elif context.max_response_length == "comprehensive":
            modifications.append("Provide detailed, thorough analysis with complete reasoning.")
        
        if modifications:
            modification_text = "\n\nADDITIONAL INSTRUCTIONS:\n" + "\n".join(f"- {mod}" for mod in modifications)
            prompt += modification_text
        
        return prompt
    
    def validate_template(self, template_name: str, variables: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate that all required variables are provided for a template.
        
        Returns:
            Tuple of (is_valid, list_of_missing_variables)
        """
        template = self.get_template(template_name)
        if not template:
            return False, [f"Template '{template_name}' not found"]
        
        missing_vars = [var for var in template.required_variables if var not in variables]
        return len(missing_vars) == 0, missing_vars
    
    def get_template_help(self, template_name: str) -> Dict[str, Any]:
        """Get help information for a specific template."""
        template = self.get_template(template_name)
        if not template:
            return {"error": f"Template '{template_name}' not found"}
        
        return {
            "name": template.name,
            "description": template.description,
            "task_type": template.task_type.value,
            "required_variables": template.required_variables,
            "optional_variables": template.optional_variables,
            "examples": template.examples,
            "best_practices": template.best_practices
        }

def test_prompt_templates():
    """Test the legal prompt template system."""
    print("🚀 Testing Legal Prompt Templates...")
    print("=" * 50)
    
    manager = LegalPromptTemplateManager()
    
    # List available templates
    print(f"📋 Available templates: {len(manager.templates)}")
    for template_name in manager.list_templates():
        print(f"  - {template_name}")
    
    # Test legal analysis template
    print(f"\n🔍 Testing Legal Analysis Template:")
    
    variables = {
        "legal_question": "Whether a state law requiring parental consent for minors' medical procedures violates due process rights",
        "facts": "State statute requires parental consent for all medical procedures for minors under 18, with limited emergency exceptions",
        "jurisdiction": "Federal constitutional analysis",
        "context": "Constitutional challenge to state healthcare regulation"
    }
    
    try:
        prompt = manager.generate_prompt("legal_analysis", variables)
        print(f"✅ Generated prompt ({len(prompt)} characters)")
        print(f"📄 Preview: {prompt[:300]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test template validation
    print(f"\n🔍 Testing Template Validation:")
    is_valid, missing = manager.validate_template("legal_analysis", variables)
    print(f"Valid: {is_valid}, Missing: {missing}")
    
    # Test template help
    print(f"\n📚 Template Help for 'case_brief':")
    help_info = manager.get_template_help("case_brief")
    print(f"Description: {help_info.get('description', 'N/A')}")
    print(f"Required variables: {help_info.get('required_variables', [])}")
    
    print(f"\n✅ Prompt template test completed!")

if __name__ == "__main__":
    test_prompt_templates()
