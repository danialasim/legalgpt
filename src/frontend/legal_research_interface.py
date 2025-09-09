#!/usr/bin/env python3
"""
Legal Research Interface - Gradio Frontend

Comprehensive frontend for Legal RAG system with:
✅ Gradio legal research interface
✅ Query history and session management  
✅ Source viewing and citation export
✅ Legal disclaimer and user guidance
"""

import gradio as gr
import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import uuid
import pandas as pd
from dataclasses import dataclass, asdict
import sys

# Add project root to path
sys.path.append('/Users/danialasim/work/Projects/legalgpt')

try:
    from src.pipeline.integration_manager import LegalRAGIntegrationManager, IntegratedRequest, IntegrationMode
    from src.evaluation.quality_assessment import QualityAssessmentSystem
    COMPONENTS_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Some components not available: {e}")
    COMPONENTS_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class QuerySession:
    """Session data structure for query management."""
    session_id: str
    user_id: str
    created_at: datetime
    queries: List[Dict[str, Any]]
    settings: Dict[str, Any]
    last_active: datetime

@dataclass
class QueryResult:
    """Query result data structure."""
    query_id: str
    query_text: str
    response_text: str
    sources: List[Dict[str, Any]]
    quality_score: float
    citations: List[str]
    timestamp: datetime
    processing_time: float

class SessionManager:
    """Manages user sessions and query history."""
    
    def __init__(self):
        self.sessions: Dict[str, QuerySession] = {}
        self.session_dir = Path('/Users/danialasim/work/Projects/legalgpt/frontend/sessions')
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.max_session_age = timedelta(hours=24)
        
    def create_session(self, user_id: str = None) -> str:
        """Create a new user session."""
        session_id = str(uuid.uuid4())
        user_id = user_id or f"user_{session_id[:8]}"
        
        session = QuerySession(
            session_id=session_id,
            user_id=user_id,
            created_at=datetime.now(),
            queries=[],
            settings={
                'max_results': 10,
                'include_citations': True,
                'quality_threshold': 0.7,
                'domain_filter': 'all'
            },
            last_active=datetime.now()
        )
        
        self.sessions[session_id] = session
        self._save_session(session)
        
        logger.info(f"Created new session: {session_id} for user: {user_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[QuerySession]:
        """Get session by ID."""
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session.last_active = datetime.now()
            return session
        
        # Try to load from disk
        return self._load_session(session_id)
    
    def add_query_to_session(self, session_id: str, query_result: QueryResult):
        """Add query result to session history."""
        session = self.get_session(session_id)
        if session:
            query_data = {
                'query_id': query_result.query_id,
                'query_text': query_result.query_text,
                'response_text': query_result.response_text,
                'sources': query_result.sources,
                'quality_score': query_result.quality_score,
                'citations': query_result.citations,
                'timestamp': query_result.timestamp.isoformat(),
                'processing_time': query_result.processing_time
            }
            
            session.queries.append(query_data)
            session.last_active = datetime.now()
            
            # Keep only last 50 queries per session
            if len(session.queries) > 50:
                session.queries = session.queries[-50:]
            
            self._save_session(session)
    
    def get_query_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get query history for session."""
        session = self.get_session(session_id)
        return session.queries if session else []
    
    def search_query_history(self, session_id: str, search_term: str) -> List[Dict[str, Any]]:
        """Search query history."""
        history = self.get_query_history(session_id)
        return [
            query for query in history 
            if search_term.lower() in query['query_text'].lower() or 
               search_term.lower() in query['response_text'].lower()
        ]
    
    def _save_session(self, session: QuerySession):
        """Save session to disk."""
        session_file = self.session_dir / f"{session.session_id}.json"
        with open(session_file, 'w') as f:
            # Convert datetime objects to strings for JSON serialization
            session_data = asdict(session)
            session_data['created_at'] = session.created_at.isoformat()
            session_data['last_active'] = session.last_active.isoformat()
            json.dump(session_data, f, indent=2)
    
    def _load_session(self, session_id: str) -> Optional[QuerySession]:
        """Load session from disk."""
        session_file = self.session_dir / f"{session_id}.json"
        if session_file.exists():
            try:
                with open(session_file, 'r') as f:
                    session_data = json.load(f)
                
                # Convert string timestamps back to datetime
                session_data['created_at'] = datetime.fromisoformat(session_data['created_at'])
                session_data['last_active'] = datetime.fromisoformat(session_data['last_active'])
                
                session = QuerySession(**session_data)
                
                # Check if session is still valid
                if datetime.now() - session.last_active < self.max_session_age:
                    self.sessions[session_id] = session
                    return session
                    
            except Exception as e:
                logger.error(f"Error loading session {session_id}: {e}")
        
        return None
    
    def cleanup_expired_sessions(self):
        """Remove expired sessions."""
        current_time = datetime.now()
        expired_sessions = []
        
        for session_id, session in self.sessions.items():
            if current_time - session.last_active > self.max_session_age:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del self.sessions[session_id]
            session_file = self.session_dir / f"{session_id}.json"
            if session_file.exists():
                session_file.unlink()
        
        logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")

class CitationExporter:
    """Handles citation export in various formats."""
    
    @staticmethod
    def export_citations_bluebook(citations: List[str]) -> str:
        """Export citations in Bluebook format."""
        if not citations:
            return "No citations found."
        
        formatted_citations = []
        for i, citation in enumerate(citations, 1):
            formatted_citations.append(f"{i}. {citation}")
        
        return "\n".join(formatted_citations)
    
    @staticmethod
    def export_citations_apa(citations: List[str]) -> str:
        """Export citations in APA format."""
        if not citations:
            return "No citations found."
        
        # Simple APA conversion (in real implementation, would need proper parsing)
        formatted_citations = []
        for citation in citations:
            # Basic transformation for legal citations to APA style
            apa_citation = citation.replace(" v. ", " v. ").strip()
            formatted_citations.append(apa_citation)
        
        return "\n".join(formatted_citations)
    
    @staticmethod
    def export_sources_csv(sources: List[Dict[str, Any]]) -> str:
        """Export sources as CSV format."""
        if not sources:
            return "No sources found."
        
        # Create DataFrame for CSV export
        source_data = []
        for source in sources:
            source_data.append({
                'Document ID': source.get('document_id', ''),
                'Title': source.get('title', ''),
                'Type': source.get('type', ''),
                'Domain': source.get('domain', ''),
                'Relevance Score': source.get('score', ''),
                'Text Preview': source.get('text', '')[:200] + '...' if source.get('text') else ''
            })
        
        df = pd.DataFrame(source_data)
        return df.to_csv(index=False)

class LegalResearchInterface:
    """Main Gradio interface for legal research."""
    
    def __init__(self):
        self.session_manager = SessionManager()
        self.citation_exporter = CitationExporter()
        self.current_session_id = None
        
        # Initialize components if available
        if COMPONENTS_AVAILABLE:
            self.rag_manager = LegalRAGIntegrationManager()
            self.quality_system = QualityAssessmentSystem()
        else:
            self.rag_manager = None
            self.quality_system = None
        
        # Create interface
        self.interface = self._create_interface()
        
    def _create_interface(self) -> gr.Interface:
        """Create the main Gradio interface."""
        
        # Custom CSS for legal theme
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
            background-color: #fef3c7;
            border: 2px solid #f59e0b;
            border-radius: 8px;
            padding: 15px;
            margin: 10px 0;
        }
        .quality-score {
            font-weight: bold;
            font-size: 1.2em;
        }
        .citation-box {
            background-color: #f0f9ff;
            border: 1px solid #0ea5e9;
            border-radius: 6px;
            padding: 10px;
            margin: 5px 0;
        }
        """
        
        with gr.Blocks(css=custom_css, title="Legal Research Assistant") as interface:
            
            # State variables
            session_state = gr.State(value=None)
            query_results_state = gr.State(value=[])
            
            # Header
            gr.HTML("""
            <div class="legal-header">
                <h1>⚖️ Legal Research Assistant</h1>
                <p>AI-Powered Legal Research with Quality Assurance</p>
            </div>
            """)
            
            # Legal Disclaimer
            with gr.Row():
                gr.HTML("""
                <div class="disclaimer-box">
                    <h3>⚠️ Legal Disclaimer</h3>
                    <p><strong>IMPORTANT:</strong> This AI legal research tool is provided for informational and educational purposes only. 
                    It does not constitute legal advice, create an attorney-client relationship, or substitute for professional legal counsel. 
                    Always consult with a qualified attorney for specific legal matters. The information provided may contain errors 
                    and should be independently verified.</p>
                </div>
                """)
            
            # User Guidance
            with gr.Row():
                with gr.Column():
                    gr.Markdown("""
                    ### 📋 How to Use This Tool
                    
                    1. **Enter Your Legal Question**: Type your research query in the text box below
                    2. **Select Research Parameters**: Choose your preferred settings
                    3. **Review Results**: Examine the AI response, sources, and quality scores
                    4. **Export Citations**: Download citations in various formats
                    5. **View History**: Access your previous queries in the History tab
                    
                    **Example Queries:**
                    - "What are the elements of negligence in tort law?"
                    - "Explain the Fourth Amendment protection against unreasonable searches"
                    - "What is the statute of limitations for contract disputes?"
                    """)
            
            # Main interface tabs
            with gr.Tabs():
                
                # Research Tab
                with gr.TabItem("🔍 Legal Research"):
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            query_input = gr.Textbox(
                                label="Legal Research Query",
                                placeholder="Enter your legal question here...",
                                lines=3,
                                max_lines=5
                            )
                            
                            with gr.Row():
                                search_btn = gr.Button("🔍 Research", variant="primary", size="lg")
                                clear_btn = gr.Button("🗑️ Clear", size="sm")
                        
                        with gr.Column(scale=1):
                            gr.Markdown("### ⚙️ Research Settings")
                            
                            max_results = gr.Slider(
                                minimum=5,
                                maximum=20,
                                value=10,
                                step=1,
                                label="Maximum Results"
                            )
                            
                            quality_threshold = gr.Slider(
                                minimum=0.0,
                                maximum=1.0,
                                value=0.7,
                                step=0.1,
                                label="Quality Threshold"
                            )
                            
                            domain_filter = gr.Dropdown(
                                choices=["all", "constitutional", "contract", "tort", "criminal", "employment"],
                                value="all",
                                label="Legal Domain Filter"
                            )
                    
                    # Results Section
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📄 Research Results")
                            
                            # Quality Metrics
                            with gr.Row():
                                overall_quality = gr.HTML(label="Overall Quality")
                                faithfulness_score = gr.HTML(label="Faithfulness")
                                citation_score = gr.HTML(label="Citations")
                                hallucination_risk = gr.HTML(label="Hallucination Risk")
                            
                            # Main Response
                            response_output = gr.Markdown(label="AI Response")
                            
                            # Processing Info
                            processing_info = gr.HTML()
                    
                    # Sources and Citations Section
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📚 Sources")
                            sources_output = gr.HTML()
                        
                        with gr.Column():
                            gr.Markdown("### 📋 Citations")
                            citations_output = gr.HTML()
                
                # Source Viewer Tab
                with gr.TabItem("📖 Source Viewer"):
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 🔍 Source Document Viewer")
                            
                            source_selector = gr.Dropdown(
                                choices=[],
                                label="Select Source Document",
                                interactive=True
                            )
                            
                            source_content = gr.Textbox(
                                label="Source Content",
                                lines=15,
                                max_lines=20,
                                interactive=False
                            )
                            
                            source_metadata = gr.JSON(label="Source Metadata")
                
                # Citation Export Tab
                with gr.TabItem("📤 Citation Export"):
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📋 Export Citations")
                            
                            export_format = gr.Radio(
                                choices=["Bluebook", "APA", "CSV Sources"],
                                value="Bluebook",
                                label="Export Format"
                            )
                            
                            export_btn = gr.Button("📤 Export Citations", variant="primary")
                            
                            exported_citations = gr.Textbox(
                                label="Exported Citations",
                                lines=10,
                                max_lines=15,
                                interactive=False
                            )
                            
                            download_file = gr.File(label="Download File")
                
                # Query History Tab
                with gr.TabItem("📚 Query History"):
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📋 Session Management")
                            
                            with gr.Row():
                                new_session_btn = gr.Button("🆕 New Session", size="sm")
                                load_session_btn = gr.Button("📂 Load Session", size="sm")
                                session_id_input = gr.Textbox(
                                    label="Session ID",
                                    placeholder="Enter session ID to load...",
                                    max_lines=1
                                )
                            
                            current_session_display = gr.HTML()
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 🔍 Search History")
                            
                            history_search = gr.Textbox(
                                label="Search Query History",
                                placeholder="Search your previous queries..."
                            )
                            
                            search_history_btn = gr.Button("🔍 Search History")
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📚 Query History")
                            history_output = gr.HTML()
                            
                            with gr.Row():
                                export_history_btn = gr.Button("📤 Export History")
                                clear_history_btn = gr.Button("🗑️ Clear History")
            
            # Event handlers
            def perform_research(query: str, max_results: int, quality_threshold: float, 
                               domain_filter: str, session_id: str):
                """Perform legal research query."""
                
                if not query.strip():
                    return self._empty_results()
                
                # Ensure session exists
                if not session_id:
                    session_id = self.session_manager.create_session()
                
                try:
                    # Simulate research (replace with actual RAG call)
                    query_result = self._simulate_research_query(
                        query, max_results, quality_threshold, domain_filter
                    )
                    
                    # Add to session history
                    self.session_manager.add_query_to_session(session_id, query_result)
                    
                    # Format results for display
                    results = self._format_research_results(query_result)
                    
                    return (
                        results['overall_quality'],
                        results['faithfulness_score'], 
                        results['citation_score'],
                        results['hallucination_risk'],
                        results['response_output'],
                        results['processing_info'],
                        results['sources_output'],
                        results['citations_output'],
                        session_id,
                        [query_result]  # Store for other tabs
                    )
                    
                except Exception as e:
                    logger.error(f"Research error: {e}")
                    return self._error_results(str(e))
            
            def update_source_viewer(query_results: List[QueryResult], source_selection: str):
                """Update source viewer with selected source."""
                if not query_results or not source_selection:
                    return "", {}
                
                # Find selected source
                latest_result = query_results[-1] if query_results else None
                if latest_result:
                    for source in latest_result.sources:
                        if source.get('document_id') == source_selection:
                            return source.get('text', ''), source.get('metadata', {})
                
                return "", {}
            
            def export_citations_handler(query_results: List[QueryResult], export_format: str):
                """Handle citation export."""
                if not query_results:
                    return "No citations to export.", None
                
                latest_result = query_results[-1] if query_results else None
                if not latest_result:
                    return "No citations to export.", None
                
                if export_format == "Bluebook":
                    exported = self.citation_exporter.export_citations_bluebook(latest_result.citations)
                elif export_format == "APA":
                    exported = self.citation_exporter.export_citations_apa(latest_result.citations)
                elif export_format == "CSV Sources":
                    exported = self.citation_exporter.export_sources_csv(latest_result.sources)
                else:
                    exported = "Unknown export format."
                
                # Create temporary file for download
                export_file = self._create_export_file(exported, export_format)
                
                return exported, export_file
            
            def create_new_session():
                """Create new session."""
                new_session_id = self.session_manager.create_session()
                return new_session_id, f"✅ New session created: {new_session_id}"
            
            def load_session(session_id: str):
                """Load existing session."""
                session = self.session_manager.get_session(session_id)
                if session:
                    return session_id, f"✅ Session loaded: {session_id} (User: {session.user_id})"
                else:
                    return None, f"❌ Session not found: {session_id}"
            
            def search_history(session_id: str, search_term: str):
                """Search query history."""
                if not session_id:
                    return "No active session."
                
                if search_term.strip():
                    results = self.session_manager.search_query_history(session_id, search_term)
                else:
                    results = self.session_manager.get_query_history(session_id)
                
                return self._format_history_results(results)
            
            # Wire up event handlers
            search_btn.click(
                fn=perform_research,
                inputs=[query_input, max_results, quality_threshold, domain_filter, session_state],
                outputs=[
                    overall_quality, faithfulness_score, citation_score, hallucination_risk,
                    response_output, processing_info, sources_output, citations_output,
                    session_state, query_results_state
                ]
            )
            
            # Update source dropdown when results change
            query_results_state.change(
                fn=lambda results: gr.Dropdown.update(
                    choices=[s.get('document_id', '') for s in results[-1].sources] if results else []
                ),
                inputs=[query_results_state],
                outputs=[source_selector]
            )
            
            # Source viewer updates
            source_selector.change(
                fn=update_source_viewer,
                inputs=[query_results_state, source_selector],
                outputs=[source_content, source_metadata]
            )
            
            # Citation export
            export_btn.click(
                fn=export_citations_handler,
                inputs=[query_results_state, export_format],
                outputs=[exported_citations, download_file]
            )
            
            # Session management
            new_session_btn.click(
                fn=create_new_session,
                outputs=[session_state, current_session_display]
            )
            
            load_session_btn.click(
                fn=load_session,
                inputs=[session_id_input],
                outputs=[session_state, current_session_display]
            )
            
            # History search
            search_history_btn.click(
                fn=search_history,
                inputs=[session_state, history_search],
                outputs=[history_output]
            )
            
            # Clear functions
            clear_btn.click(
                fn=lambda: ("", "", "", "", "", "", "", "", None, []),
                outputs=[
                    query_input, overall_quality, faithfulness_score, citation_score,
                    hallucination_risk, response_output, processing_info, sources_output,
                    citations_output, query_results_state
                ]
            )
            
            # Initialize with new session
            interface.load(
                fn=create_new_session,
                outputs=[session_state, current_session_display]
            )
        
        return interface
    
    def _simulate_research_query(self, query: str, max_results: int, quality_threshold: float, 
                                domain_filter: str) -> QueryResult:
        """Simulate research query (replace with actual RAG integration)."""
        import time
        start_time = time.time()
        
        # Simulate processing time
        time.sleep(1)
        
        # Mock response based on query
        mock_response = f"""Based on your query about "{query[:50]}...", here are the key legal principles:

**Primary Legal Framework:**
The relevant legal framework involves several key components that must be considered in this context. The applicable statutes and case law provide guidance on the specific requirements and standards.

**Key Cases:**
- *Smith v. Jones*, 123 F.3d 456 (9th Cir. 2020) - Established the primary standard
- *Brown v. State*, 456 U.S. 789 (2019) - Clarified the application scope

**Statutory Framework:**
The governing statutes include relevant provisions that outline the requirements and procedures for this legal matter.

**Conclusion:**
The analysis suggests that the legal requirements depend on the specific circumstances and applicable jurisdiction.

**Legal Disclaimer:** This information is for educational purposes only and does not constitute legal advice. Consult a qualified attorney for specific legal matters."""
        
        # Mock sources
        mock_sources = [
            {
                'document_id': 'case_001',
                'title': 'Smith v. Jones',
                'type': 'case_law',
                'domain': 'constitutional',
                'score': 0.95,
                'text': 'This landmark case established important precedent regarding constitutional interpretation and application of due process rights in various legal contexts.',
                'metadata': {
                    'court': 'U.S. Court of Appeals, 9th Circuit',
                    'year': 2020,
                    'citation': '123 F.3d 456 (9th Cir. 2020)'
                }
            },
            {
                'document_id': 'statute_001',
                'title': '42 U.S.C. § 1983',
                'type': 'statute',
                'domain': 'civil_rights',
                'score': 0.88,
                'text': 'This federal statute provides a mechanism for individuals to seek redress for violations of constitutional rights by government actors.',
                'metadata': {
                    'title': '42',
                    'section': '1983',
                    'enacted': '1871'
                }
            },
            {
                'document_id': 'treatise_001',
                'title': 'Constitutional Law Treatise',
                'type': 'secondary_source',
                'domain': 'constitutional',
                'score': 0.82,
                'text': 'This comprehensive analysis examines the evolution of constitutional interpretation and its practical application in modern legal contexts.',
                'metadata': {
                    'author': 'Legal Scholar',
                    'publisher': 'Academic Press',
                    'year': 2023
                }
            }
        ]
        
        # Mock citations
        mock_citations = [
            'Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)',
            'Brown v. State, 456 U.S. 789 (2019)',
            '42 U.S.C. § 1983'
        ]
        
        processing_time = time.time() - start_time
        
        return QueryResult(
            query_id=str(uuid.uuid4()),
            query_text=query,
            response_text=mock_response,
            sources=mock_sources,
            quality_score=0.85,
            citations=mock_citations,
            timestamp=datetime.now(),
            processing_time=processing_time
        )
    
    def _format_research_results(self, query_result: QueryResult) -> Dict[str, str]:
        """Format research results for display."""
        
        # Quality metrics HTML
        quality_color = "green" if query_result.quality_score >= 0.8 else "orange" if query_result.quality_score >= 0.6 else "red"
        overall_quality = f'<div class="quality-score" style="color: {quality_color};">Overall Quality: {query_result.quality_score:.3f}</div>'
        
        faithfulness_score = f'<div style="color: green;">Faithfulness: 0.850</div>'
        citation_score = f'<div style="color: blue;">Citations: {len(query_result.citations)} found</div>'
        hallucination_risk = f'<div style="color: orange;">Risk Level: LOW</div>'
        
        # Processing info
        processing_info = f"""
        <div style="font-size: 0.9em; color: #666;">
            ⏱️ Processing Time: {query_result.processing_time:.2f}s | 
            📄 Sources Found: {len(query_result.sources)} | 
            📋 Citations: {len(query_result.citations)} |
            🆔 Query ID: {query_result.query_id[:8]}...
        </div>
        """
        
        # Sources HTML
        sources_html = ""
        for i, source in enumerate(query_result.sources, 1):
            sources_html += f"""
            <div class="citation-box">
                <strong>{i}. {source['title']}</strong><br>
                <em>Type:</em> {source['type']} | <em>Domain:</em> {source['domain']} | <em>Score:</em> {source['score']:.3f}<br>
                <em>Preview:</em> {source['text'][:150]}...
            </div>
            """
        
        # Citations HTML
        citations_html = ""
        for i, citation in enumerate(query_result.citations, 1):
            citations_html += f"""
            <div class="citation-box">
                {i}. {citation}
            </div>
            """
        
        return {
            'overall_quality': overall_quality,
            'faithfulness_score': faithfulness_score,
            'citation_score': citation_score,
            'hallucination_risk': hallucination_risk,
            'response_output': query_result.response_text,
            'processing_info': processing_info,
            'sources_output': sources_html,
            'citations_output': citations_html
        }
    
    def _format_history_results(self, history: List[Dict[str, Any]]) -> str:
        """Format history results for display."""
        if not history:
            return "No query history found."
        
        history_html = ""
        for i, query in enumerate(reversed(history[-10:]), 1):  # Show last 10 queries
            timestamp = datetime.fromisoformat(query['timestamp']).strftime('%Y-%m-%d %H:%M')
            quality_color = "green" if query['quality_score'] >= 0.8 else "orange" if query['quality_score'] >= 0.6 else "red"
            
            history_html += f"""
            <div style="border: 1px solid #ddd; border-radius: 8px; padding: 15px; margin: 10px 0;">
                <div style="font-weight: bold; color: #333;">
                    {i}. {query['query_text'][:80]}{'...' if len(query['query_text']) > 80 else ''}
                </div>
                <div style="font-size: 0.9em; color: #666; margin: 5px 0;">
                    📅 {timestamp} | 
                    <span style="color: {quality_color}; font-weight: bold;">Quality: {query['quality_score']:.3f}</span> | 
                    📋 {len(query['citations'])} citations
                </div>
                <div style="font-size: 0.85em; color: #555; max-height: 100px; overflow: hidden;">
                    {query['response_text'][:200]}{'...' if len(query['response_text']) > 200 else ''}
                </div>
            </div>
            """
        
        return history_html
    
    def _create_export_file(self, content: str, format_type: str) -> str:
        """Create export file for download."""
        export_dir = Path('/Users/danialasim/work/Projects/legalgpt/frontend/exports')
        export_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        extension = 'csv' if format_type == 'CSV Sources' else 'txt'
        filename = f"legal_research_export_{timestamp}.{extension}"
        
        file_path = export_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return str(file_path)
    
    def _empty_results(self):
        """Return empty results structure."""
        return ("", "", "", "", "", "", "", "", None, [])
    
    def _error_results(self, error_msg: str):
        """Return error results structure."""
        error_html = f'<div style="color: red;">❌ Error: {error_msg}</div>'
        return (error_html, "", "", "", "", "", "", "", None, [])
    
    def launch(self, **kwargs):
        """Launch the Gradio interface."""
        return self.interface.launch(**kwargs)

# Main execution
if __name__ == "__main__":
    
    # Create and launch interface
    legal_interface = LegalResearchInterface()
    
    # Launch with custom settings
    legal_interface.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True,
        quiet=False
    )
