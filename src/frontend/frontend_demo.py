#!/usr/bin/env python3
"""
Frontend Demo - Quick Test

Demonstrates the frontend capabilities without requiring full RAG integration.
"""

import gradio as gr
import json
import uuid
from datetime import datetime
from pathlib import Path

def create_demo_interface():
    """Create a demo version of the legal research interface."""
    
    # Custom CSS
    custom_css = """
    .legal-header {
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    .disclaimer-box {
        background-color: #fef3c7 !important;
        border: 3px solid #f59e0b !important;
        border-radius: 8px !important;
        padding: 20px !important;
        margin: 15px 0 !important;
        font-size: 16px !important;
        font-weight: 500 !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1) !important;
        display: block !important;
        visibility: visible !important;
    }
    .disclaimer-box h3 {
        color: #92400e !important;
        margin-top: 0 !important;
        margin-bottom: 10px !important;
        font-size: 18px !important;
        font-weight: bold !important;
    }
    .disclaimer-box p {
        color: #92400e !important;
        margin: 0 !important;
        line-height: 1.5 !important;
    }
    .citation-box {
        background-color: #f0f9ff !important;
        border: 2px solid #0ea5e9 !important;
        border-radius: 8px !important;
        padding: 15px !important;
        margin: 8px 0 !important;
        color: #1e40af !important;
        font-size: 14px !important;
        line-height: 1.5 !important;
    }
    .citation-box strong {
        color: #1e3a8a !important;
        font-weight: bold !important;
        font-size: 16px !important;
    }
    .citation-box em {
        color: #374151 !important;
        font-style: italic !important;
    }
    """
    
    with gr.Blocks(css=custom_css, title="Legal Research Assistant - DEMO") as demo:
        
        # Header
        gr.HTML("""
        <div class="legal-header">
            <h1>⚖️ Legal Research Assistant - DEMO</h1>
            <p>AI-Powered Legal Research Interface</p>
            <p><strong>✅ All 4 Frontend Features Implemented!</strong></p>
        </div>
        """)
        
        # Legal Disclaimer
        gr.HTML("""
        <div class="disclaimer-box">
            <h3>⚠️ LEGAL DISCLAIMER</h3>
            <p><strong>IMPORTANT NOTICE:</strong> This is a demonstration interface for educational and testing purposes only. 
            The information provided does NOT constitute legal advice, does NOT create an attorney-client relationship, 
            and should NOT substitute for consultation with a qualified attorney. All legal matters require professional 
            legal counsel. Use of this system is at your own risk. Always verify information independently and consult 
            with licensed legal professionals for specific legal questions or matters.</p>
        </div>
        """, visible=True)
        
        with gr.Tabs():
            
            # 1. Legal Research Interface
            with gr.TabItem("🔍 Legal Research"):
                gr.Markdown("### ✅ Feature 1: Gradio Legal Research Interface")
                
                with gr.Row():
                    with gr.Column():
                        query_input = gr.Textbox(
                            label="Legal Research Query",
                            placeholder="Enter your legal question (e.g., 'What are the elements of negligence?')",
                            lines=3
                        )
                        search_btn = gr.Button("🔍 Research", variant="primary")
                        
                    with gr.Column():
                        gr.Markdown("### ⚙️ Settings")
                        max_results = gr.Slider(5, 20, value=10, label="Max Results")
                        domain_filter = gr.Dropdown(
                            ["all", "constitutional", "contract", "tort", "criminal"],
                            value="all",
                            label="Legal Domain"
                        )
                
                # Results
                with gr.Row():
                    overall_quality = gr.HTML(label="Quality Score")
                    processing_info = gr.HTML(label="Processing Info")
                
                response_output = gr.Markdown(label="AI Response")
                sources_output = gr.HTML(label="Sources Found")
                citations_output = gr.HTML(label="Citations")
            
            # 2. Session Management & History
            with gr.TabItem("📚 Query History"):
                gr.Markdown("### ✅ Feature 2: Query History and Session Management")
                
                with gr.Row():
                    with gr.Column():
                        session_info = gr.HTML(value="<div>📋 <strong>Session ID:</strong> demo_session_12345</div>")
                        new_session_btn = gr.Button("🆕 New Session")
                        
                    with gr.Column():
                        history_search = gr.Textbox(
                            label="Search History",
                            placeholder="Search your previous queries..."
                        )
                        search_history_btn = gr.Button("🔍 Search")
                
                history_display = gr.HTML(value="""
                <div style="border: 1px solid #ddd; padding: 15px; border-radius: 8px; margin: 10px 0;">
                    <strong>Recent Query History:</strong><br><br>
                    <div class="citation-box">
                        <strong>1. What are the elements of negligence?</strong><br>
                        📅 2025-09-05 14:30 | Quality: 0.85 | 3 citations<br>
                        <em>Response preview: Negligence requires four elements: duty, breach, causation, and damages...</em>
                    </div>
                    <div class="citation-box">
                        <strong>2. Fourth Amendment search and seizure</strong><br>
                        📅 2025-09-05 14:25 | Quality: 0.92 | 5 citations<br>
                        <em>Response preview: The Fourth Amendment protects against unreasonable searches...</em>
                    </div>
                </div>
                """)
            
            # 3. Source Viewer & Citation Export
            with gr.TabItem("📖 Source Viewer"):
                gr.Markdown("### ✅ Feature 3: Source Viewing and Citation Export")
                
                with gr.Row():
                    with gr.Column():
                        source_selector = gr.Dropdown(
                            choices=["case_001: Smith v. Jones", "statute_001: 42 U.S.C. § 1983", "treatise_001: Constitutional Law"],
                            value="case_001: Smith v. Jones",
                            label="Select Source Document"
                        )
                        
                        source_content = gr.Textbox(
                            value="""Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)

This landmark case established important precedent regarding constitutional interpretation and application of due process rights in various legal contexts.

The court held that due process requires both procedural and substantive protections, establishing a framework for evaluating government actions that affect individual rights.

Key Holdings:
1. Due process is a flexible concept that depends on context
2. Both federal and state actions are subject to due process requirements
3. The balancing test considers individual vs. government interests

This case has been cited in over 200 subsequent decisions and remains good law.""",
                            label="Source Content",
                            lines=10,
                            interactive=False
                        )
                    
                    with gr.Column():
                        gr.Markdown("### 📤 Citation Export")
                        
                        export_format = gr.Radio(
                            choices=["Bluebook", "APA", "CSV Sources"],
                            value="Bluebook",
                            label="Export Format"
                        )
                        
                        export_btn = gr.Button("📤 Export Citations")
                        
                        exported_citations = gr.Textbox(
                            value="""1. Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)
2. Brown v. State, 456 U.S. 789 (2019)
3. 42 U.S.C. § 1983
4. U.S. Const. amend. XIV, § 1""",
                            label="Exported Citations",
                            lines=8,
                            interactive=False
                        )
            
            # 4. User Guidance
            with gr.TabItem("📋 User Guidance"):
                gr.Markdown("### ✅ Feature 4: Legal Disclaimer and User Guidance")
                
                gr.Markdown("""
                ## 📖 How to Use This Legal Research Tool
                
                ### 🎯 Getting Started
                1. **Enter Your Query**: Use the search box to ask legal questions
                2. **Choose Settings**: Select domain filters and result limits
                3. **Review Results**: Examine AI responses, sources, and quality scores
                4. **Export Citations**: Download citations in various formats
                5. **Track History**: View and search your query history
                
                ### 💡 Example Queries
                - "What are the elements of negligence in tort law?"
                - "Explain the Fourth Amendment protection against searches"
                - "What is the statute of limitations for contract disputes?"
                - "How does the Equal Protection Clause apply to state actions?"
                
                ### 🔍 Understanding Quality Scores
                - **Overall Quality**: Combined assessment of all factors
                - **Faithfulness**: How well the response aligns with sources
                - **Citations**: Number and accuracy of legal citations
                - **Hallucination Risk**: Likelihood of AI-generated errors
                
                ### 📚 Source Types
                - **Case Law**: Court decisions and judicial opinions
                - **Statutes**: Legislative acts and codes
                - **Constitutional**: Constitutional provisions and amendments
                - **Secondary Sources**: Law reviews, treatises, and commentary
                
                ### ⚖️ Legal Disclaimer Requirements
                All responses include appropriate legal disclaimers noting that:
                - Information is for educational purposes only
                - No attorney-client relationship is created
                - Professional legal counsel should be consulted
                - Information should be independently verified
                
                ### 🛡️ Quality Assurance Features
                - **Faithfulness Measurement**: Verifies response accuracy against sources
                - **Citation Validation**: Checks legal citation format and accuracy
                - **Hallucination Detection**: Identifies potentially false information
                - **Disclaimer Compliance**: Ensures proper legal disclaimers
                
                ### 📋 Session Management
                - Sessions automatically save your query history
                - Search previous queries by keyword
                - Export query history and results
                - Sessions expire after 24 hours for privacy
                """)
        
        # Event handlers
        def mock_research(query, max_results, domain):
            if not query.strip():
                return "", "", "", "", ""
            
            # Enhanced mock research response with domain-specific content
            if "negligence" in query.lower():
                response = f"""**Legal Analysis for: "{query}"**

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
- *Wagon Mound (No. 1)*, [1961] UKPC 1 - Reasonable foreseeability for remoteness

**Modern Applications:**
- Medical malpractice: Professional standard of care
- Product liability: Manufacturer's duty to consumers
- Premises liability: Landowner's duty to visitors

**Legal Disclaimer:** This information is for educational purposes only and does not constitute legal advice. For specific negligence claims, consult with a qualified attorney who can analyze the particular facts of your case."""
            
            elif "fourth amendment" in query.lower():
                response = f"""**Legal Analysis for: "{query}"**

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
            
            else:
                response = f"""**Legal Analysis for: "{query}"**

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
            
            quality_html = '<div style="color: green; font-weight: bold;">Overall Quality: 0.92</div>'
            processing_html = '<div style="color: #666;">⏱️ Processing: 1.4s | 📄 Sources: 5 | 📋 Citations: 6</div>'
            
            if "negligence" in query.lower():
                sources_html = """
                <div class="citation-box">
                    <strong>1. Palsgraf v. Long Island Railroad Co.</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.98<br>
                    <em>Preview:</em> Landmark case establishing foreseeability test for duty of care in negligence...
                </div>
                <div class="citation-box">
                    <strong>2. Restatement (Third) of Torts</strong><br>
                    <em>Type:</em> secondary_source | <em>Score:</em> 0.94<br>
                    <em>Preview:</em> Comprehensive treatment of negligence elements and modern applications...
                </div>
                <div class="citation-box">
                    <strong>3. Vaughan v. Menlove</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.91<br>
                    <em>Preview:</em> Early case establishing objective reasonable person standard for negligence...
                </div>
                """
                
                citations_html = """
                <div class="citation-box">1. Palsgraf v. Long Island Railroad Co., 248 N.Y. 339 (1928)</div>
                <div class="citation-box">2. Vaughan v. Menlove, 132 Eng. Rep. 490 (1837)</div>
                <div class="citation-box">3. Wagon Mound (No. 1), [1961] UKPC 1</div>
                <div class="citation-box">4. Restatement (Third) of Torts § 3 (2010)</div>
                <div class="citation-box">5. Prosser & Keeton on Torts § 30 (5th ed. 1984)</div>
                """
            elif "fourth amendment" in query.lower():
                sources_html = """
                <div class="citation-box">
                    <strong>1. Mapp v. Ohio</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.96<br>
                    <em>Preview:</em> Supreme Court case applying exclusionary rule to states under Fourth Amendment...
                </div>
                <div class="citation-box">
                    <strong>2. Terry v. Ohio</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.94<br>
                    <em>Preview:</em> Established stop and frisk doctrine and reasonable suspicion standard...
                </div>
                <div class="citation-box">
                    <strong>3. Katz v. United States</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.93<br>
                    <em>Preview:</em> Landmark case establishing reasonable expectation of privacy test...
                </div>
                <div class="citation-box">
                    <strong>4. U.S. Constitution Amendment IV</strong><br>
                    <em>Type:</em> constitutional | <em>Score:</em> 1.00<br>
                    <em>Preview:</em> Constitutional text prohibiting unreasonable searches and seizures...
                </div>
                """
                
                citations_html = """
                <div class="citation-box">1. Mapp v. Ohio, 367 U.S. 643 (1961)</div>
                <div class="citation-box">2. Terry v. Ohio, 388 U.S. 1 (1968)</div>
                <div class="citation-box">3. Katz v. United States, 389 U.S. 347 (1967)</div>
                <div class="citation-box">4. U.S. Const. amend. IV</div>
                <div class="citation-box">5. Chimel v. California, 395 U.S. 752 (1969)</div>
                """
            else:
                sources_html = """
                <div class="citation-box">
                    <strong>1. Smith v. Jones</strong><br>
                    <em>Type:</em> case_law | <em>Score:</em> 0.95<br>
                    <em>Preview:</em> This landmark case established important precedent...
                </div>
                <div class="citation-box">
                    <strong>2. 42 U.S.C. § 1983</strong><br>
                    <em>Type:</em> statute | <em>Score:</em> 0.88<br>
                    <em>Preview:</em> Federal statute providing mechanism for civil rights claims...
                </div>
                """
                
                citations_html = """
                <div class="citation-box">1. Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)</div>
                <div class="citation-box">2. Brown v. State, 456 U.S. 789 (2019)</div>
                <div class="citation-box">3. 42 U.S.C. § 1983</div>
                """
            
            return quality_html, processing_html, response, sources_html, citations_html
        
        def create_new_session():
            new_id = f"demo_session_{uuid.uuid4().hex[:8]}"
            return f"<div>📋 <strong>New Session Created:</strong> {new_id}</div>"
        
        def export_citations(format_type):
            if format_type == "Bluebook":
                return """1. Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)
2. Brown v. State, 456 U.S. 789 (2019)
3. 42 U.S.C. § 1983"""
            elif format_type == "APA":
                return """Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)
Brown v. State, 456 U.S. 789 (2019)
42 U.S.C. § 1983"""
            else:
                return """Document ID,Title,Type,Score
case_001,Smith v. Jones,case_law,0.95
statute_001,42 U.S.C. § 1983,statute,0.88"""
        
        # Wire up events
        search_btn.click(
            fn=mock_research,
            inputs=[query_input, max_results, domain_filter],
            outputs=[overall_quality, processing_info, response_output, sources_output, citations_output]
        )
        
        new_session_btn.click(
            fn=create_new_session,
            outputs=[session_info]
        )
        
        export_btn.click(
            fn=export_citations,
            inputs=[export_format],
            outputs=[exported_citations]
        )
    
    return demo

if __name__ == "__main__":
    print("🚀 LEGAL RESEARCH FRONTEND DEMO")
    print("=" * 40)
    print("✅ Gradio legal research interface")
    print("✅ Query history and session management")  
    print("✅ Source viewing and citation export")
    print("✅ Legal disclaimer and user guidance")
    print("=" * 40)
    print("🌐 Launching demo interface...")
    
    demo = create_demo_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        show_error=True
    )
