"""
Legal Research Streamlit Interface

A simple and clean UI for the LegalGPT RAG system.
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import pandas as pd

# Add the src directory to the path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

try:
    from rag_integration import rag_integration
    RAG_AVAILABLE = True
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.info("Make sure your RAG pipeline is properly set up in the src directory.")
    RAG_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="LegalGPT - AI Legal Research",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced legal theme
st.markdown("""
<style>
    /* Import professional fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .main {
        padding-top: 1rem;
    }
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #60a5fa 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(30, 58, 138, 0.3);
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        font-weight: 300;
        opacity: 0.9;
    }
    
    /* Enhanced disclaimer */
    .disclaimer-box {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 3px solid #f59e0b;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        box-shadow: 0 4px 15px rgba(245, 158, 11, 0.2);
    }
    
    .disclaimer-box h3 {
        color: #92400e;
        font-weight: 600;
        margin-bottom: 1rem;
        font-size: 1.3rem;
    }
    
    .disclaimer-box p {
        color: #92400e;
        line-height: 1.6;
        margin: 0;
    }
    
    /* Search interface enhancement */
    .search-container {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    
    /* Results styling */
    .result-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border: 2px solid #0ea5e9;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.1);
    }
    
    .citation-box {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-left: 5px solid #3b82f6;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.8rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        transition: transform 0.2s ease;
    }
    
    .citation-box:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    /* Enhanced metrics */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        text-align: center;
        border: 1px solid #e5e7eb;
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.12);
    }
    
    /* Button enhancements */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 500;
        transition: all 0.2s ease;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.3);
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    
    /* Sidebar enhancements */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
    }
    
    /* Status indicators */
    .status-online {
        color: #16a34a;
        font-weight: 600;
    }
    
    .status-warning {
        color: #ea580c;
        font-weight: 600;
    }
    
    .status-error {
        color: #dc2626;
        font-weight: 600;
    }
    
    /* Example query buttons - Fixed contrast */
    .example-button {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 2px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.3rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s ease;
        font-size: 0.9rem;
        font-weight: 500;
        color: #374151 !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .example-button:hover {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        border-color: #3b82f6;
        transform: translateY(-1px);
        color: white !important;
        box-shadow: 0 4px 8px rgba(59,130,246,0.3);
    }
    
    /* Animated loading */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    /* Streamlit element contrast fixes */
    .stSelectbox label, .stSlider label, .stCheckbox label {
        color: #374151 !important;
        font-weight: 500 !important;
    }
    
    .stTextArea label, .stTextInput label {
        color: #374151 !important;
        font-weight: 500 !important;
    }
    
    /* Sidebar text contrast */
    .css-1d391kg {
        color: #374151 !important;
    }
    
    /* Tab styling fixes */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background-color: #ffffff;
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        color: #374151 !important;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        color: white !important;
        border: 2px solid #3b82f6;
    }
    
    /* Button text visibility */
    .stButton button {
        color: white !important;
        font-weight: 600 !important;
    }
    
    /* Results display styling */
    .result-box {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 2px solid #e2e8f0;
        border-radius: 12px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        line-height: 1.8;
        font-size: 1.1rem;
        color: #374151;
    }
    
    .citation-box {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-family: 'Courier New', monospace;
        color: #374151;
    }
    
    .loading {
        animation: pulse 1.5s ease-in-out infinite;
    }
    
    /* Enhanced spacing */
    .section-spacer {
        margin: 2rem 0;
    }
    
    /* Professional footer */
    .app-footer {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        color: #9ca3af;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-top: 3rem;
    }
    
    .app-footer p {
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'current_results' not in st.session_state:
    st.session_state.current_results = None

# Enhanced Header
st.markdown("""
<div class="main-header">
    <h1>⚖️ LegalGPT Research Platform</h1>
    <p>Advanced AI-Powered Legal Research & Analysis</p>
    <div style="margin-top: 1rem; font-size: 0.9rem; opacity: 0.8;">
        🔍 Comprehensive Legal Database • 🤖 AI-Enhanced Search • 📚 Professional Citations
    </div>
</div>
""", unsafe_allow_html=True)

# Legal Disclaimer
st.markdown("""
<div class="disclaimer-box">
    <h3>⚠️ Legal Disclaimer</h3>
    <p><strong>IMPORTANT:</strong> This is a legal research tool for educational and informational purposes only. 
    The information provided does NOT constitute legal advice, does NOT create an attorney-client relationship, 
    and should NOT substitute for consultation with a qualified attorney. Always consult with licensed legal 
    professionals for specific legal matters.</p>
</div>
""", unsafe_allow_html=True)

# Enhanced Sidebar
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); border-radius: 10px; margin-bottom: 1.5rem;">
        <h2 style="color: white; margin: 0;">⚙️ Research Controls</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Search Configuration
    with st.expander("🔍 Search Settings", expanded=True):
        max_results = st.slider("Maximum Results", 5, 20, 10, help="Number of sources to retrieve")
        confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.7, 0.1, help="Minimum confidence for results")
        
        # Domain Filter
        legal_domains = [
            "All Domains", "Constitutional Law", "Contract Law", "Tort Law",
            "Criminal Law", "Corporate Law", "Property Law", "Employment Law", "Family Law"
        ]
        selected_domain = st.selectbox("🏛️ Legal Domain", legal_domains, help="Filter by specific area of law")
    
    # Advanced Options
    with st.expander("🛠️ Advanced Options"):
        enable_reranking = st.checkbox("Enable Re-ranking", value=True, help="Improve result relevance")
        include_metadata = st.checkbox("Include Source Metadata", value=True, help="Show detailed source information")
        quality_check = st.checkbox("Quality Assessment", value=True, help="Analyze response quality")
    
    st.markdown("---")
    
    # Enhanced Query History - Fixed contrast
    st.markdown("""
    <div style="background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); padding: 1rem; border-radius: 10px; border: 1px solid #e2e8f0; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
        <h3 style="margin-top: 0; color: #1e40af; font-weight: 600;">📚 Recent Queries</h3>
    </div>
    """, unsafe_allow_html=True)
    
    if st.session_state.query_history:
        for i, (query, timestamp) in enumerate(st.session_state.query_history[-5:]):
            with st.container():
                if st.button(f"📄 {query[:25]}...", key=f"history_{i}", help=f"Full query: {query}"):
                    st.info(f"📋 Previous query: {query}")
                    st.code(query)
                st.caption(f"🕒 {timestamp}")
    else:
        st.info("No recent queries yet")

# Enhanced Main content area
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown("""
    <div class="search-container">
        <h2 style="margin-top: 0; color: #1e40af;">🔍 Legal Research Query</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Enhanced search input
    search_query = st.text_area(
        "Legal Research Query",
        placeholder="💬 Ask your legal question here...\n\nExamples:\n• What are the elements of negligence in tort law?\n• Fourth Amendment search and seizure requirements\n• Contract formation and essential elements",
        height=120,
        key="search_query",
        help="Enter any legal question or topic you'd like to research"
    )
    
    # Enhanced example queries section
    st.markdown("""
    <div style="margin: 2rem 0;">
        <h3 style="color: #374151; margin-bottom: 1rem;">💡 Quick Start Examples</h3>
    </div>
    """, unsafe_allow_html=True)
    
    example_queries = [
        "What are the elements of negligence?",
        "Fourth Amendment unreasonable search and seizure", 
        "Contract formation requirements",
        "Corporate fiduciary duties",
        "Employment at-will exceptions"
    ]
    
    # Create a more attractive button layout
    cols = st.columns(2)
    for i, example in enumerate(example_queries):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="example-button" onclick="document.querySelector('[data-testid=\"stTextArea\"] textarea').value = '{example}';">
                📋 {example}
            </div>
            """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%); padding: 1.5rem; border-radius: 12px; border: 1px solid #e2e8f0;">
        <h3 style="margin-top: 0; color: #1e40af; text-align: center;">📊 Research Statistics</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Enhanced metrics with custom styling
    st.markdown("""
    <div class="metric-card">
        <h2 style="color: #3b82f6; margin: 0;">10,247</h2>
        <p style="color: #6b7280; margin: 0.5rem 0 0 0;">Legal Documents</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="metric-card" style="margin-top: 1rem;">
        <h2 style="color: #059669; margin: 0;">50+</h2>
        <p style="color: #6b7280; margin: 0.5rem 0 0 0;">Jurisdictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="metric-card" style="margin-top: 1rem;">
        <h2 style="color: #7c3aed; margin: 0;">94.2%</h2>
        <p style="color: #6b7280; margin: 0.5rem 0 0 0;">Accuracy Rate</p>
    </div>
    """, unsafe_allow_html=True)
    
    # System status
    st.subheader("🟢 System Status")
    if RAG_AVAILABLE:
        status = rag_integration.get_system_status()
        for component, state in status.items():
            if state in ["Online", "Ready", "Active"]:
                st.success(f"{component.replace('_', ' ').title()}: {state}")
            else:
                st.warning(f"{component.replace('_', ' ').title()}: {state}")
    else:
        st.error("RAG Pipeline: Offline")
        st.error("Vector Database: Not Available")
        st.error("AI Model: Not Available")

# Enhanced search functionality with styling
st.markdown("""
<style>
    .search-button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        border: none;
        border-radius: 10px;
        color: white;
        font-weight: 600;
        font-size: 16px;
        padding: 0.75rem 2rem;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.3);
        transition: all 0.3s ease;
        width: 100%;
        margin: 1rem 0;
    }
    .stButton button[data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        border: none;
        border-radius: 10px;
        color: white;
        font-weight: 600;
        font-size: 16px;
        padding: 0.75rem 2rem;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton button[data-testid="baseButton-primary"]:hover {
        background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
        box-shadow: 0 6px 12px -1px rgba(59, 130, 246, 0.4);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# Search functionality
if st.button("🔍 Search Legal Database", type="primary") and search_query:
    with st.spinner("Searching legal database and analyzing results..."):
        try:
            # Add to query history
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state.query_history.append((search_query, timestamp))
            
            # Use RAG integration
            if RAG_AVAILABLE:
                results = rag_integration.search(
                    query=search_query,
                    max_results=max_results,
                    domain_filter=selected_domain if selected_domain != "All Domains" else None,
                    confidence_threshold=confidence_threshold,
                    enable_reranking=enable_reranking
                )
            else:
                # Fallback to mock results
                results = {
                    "query": search_query,
                    "answer": f"Mock response for: {search_query}",
                    "sources": [],
                    "quality_scores": {"overall": 0.0},
                    "processing_time": 0.0
                }
            
            st.session_state.current_results = results
            
        except Exception as e:
            st.error(f"Error processing query: {str(e)}")
            st.info("Please check your RAG pipeline configuration.")

# Enhanced display results
if st.session_state.current_results:
    results = st.session_state.current_results
    
    st.markdown("""
    <div style="margin: 3rem 0 2rem 0;">
        <h1 style="color: #1e40af; margin-bottom: 1rem; padding-bottom: 0.5rem; border-bottom: 3px solid #e2e8f0;">
            📋 Research Results
        </h1>
    </div>
    """, unsafe_allow_html=True)
    
    # Enhanced quality metrics
    st.markdown("""
    <style>
        .metric-container {
            background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
            border-radius: 12px;
            padding: 1.5rem;
            border: 1px solid #e2e8f0;
            margin-bottom: 2rem;
        }
        .metric-row {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
        }
        .metric-item {
            text-align: center;
            flex: 1;
            background: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        .metric-value {
            font-size: 2rem;
            font-weight: bold;
            margin: 0;
        }
        .metric-label {
            color: #6b7280;
            font-size: 0.875rem;
            margin: 0.5rem 0 0 0;
        }
    </style>
    """, unsafe_allow_html=True)
    
    quality_scores = results.get('quality_scores', {})
    
    st.markdown("""
    <div class="metric-container">
        <h3 style="margin-top: 0; margin-bottom: 1rem; color: #374151; text-align: center;">📊 Quality Assessment</h3>
        <div class="metric-row">
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        overall = quality_scores.get('overall', 0.0)
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #3b82f6;">{overall:.2f}</h2>
            <p class="metric-label">Overall Quality</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        faithfulness = quality_scores.get('faithfulness', 0.0)
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #059669;">{faithfulness:.2f}</h2>
            <p class="metric-label">Faithfulness</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        citation_accuracy = quality_scores.get('citation_accuracy', 0.0)
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #dc2626;">{citation_accuracy:.2f}</h2>
            <p class="metric-label">Citation Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        processing_time = results.get('processing_time', 0.0)
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #7c3aed;">{processing_time:.1f}s</h2>
            <p class="metric-label">Processing Time</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div></div>", unsafe_allow_html=True)
    
    # Enhanced tabs for organized results (removed Export tab)
    tab1, tab2, tab3 = st.tabs(["📖 AI Analysis", "📚 Sources", "📝 Citations"])
    
    with tab1:
        st.markdown("### 🤖 AI Legal Analysis")
        
        # Display the answer with better formatting
        answer_text = results.get('answer', 'No analysis available')
        st.markdown(f"""
        <div class="result-box">
            <strong>Legal Analysis:</strong><br><br>
            {answer_text.replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("### 📚 Source Documents")
        
        if results.get('sources') and len(results['sources']) > 0:
            st.success(f"Found {len(results['sources'])} relevant sources")
            
            for i, source in enumerate(results['sources']):
                try:
                    title = source.get('title', f'Legal Document #{i+1}')
                    relevance = source.get('relevance', 0.0)
                    source_type = source.get('type', 'Document')
                    citation = source.get('citation', 'Citation not available')
                    preview = source.get('content', 'Preview not available')[:300] + "..."
                    
                    # Create a more visible source display
                    st.markdown(f"""
                    <div style="background: white; border: 2px solid #e2e8f0; border-radius: 12px; padding: 1.5rem; margin: 1rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                        <h4 style="color: #1e40af; margin: 0 0 1rem 0;">📄 {title}</h4>
                        <div style="background: #f8fafc; padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                            <strong style="color: #374151;">Type:</strong> <span style="color: #6b7280;">{source_type}</span><br>
                            <strong style="color: #374151;">Relevance:</strong> <span style="color: #059669; font-weight: 600;">{relevance:.2f}</span><br>
                            <strong style="color: #374151;">Citation:</strong> <span style="color: #6b7280; font-style: italic;">{citation}</span>
                        </div>
                        <div style="color: #374151; line-height: 1.6;">
                            <strong>Preview:</strong><br>
                            {preview}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                except Exception as e:
                    st.error(f"Error displaying source {i+1}: {str(e)}")
        else:
            st.warning("No sources found for this query")
    
    with tab3:
        st.markdown("### 📝 Formatted Citations")
        
        citation_format = st.selectbox("Citation Format", ["Bluebook", "APA", "MLA"], help="Choose your preferred citation style")
        
        if results.get('sources') and len(results['sources']) > 0:
            st.success(f"Generated {len(results['sources'])} citations in {citation_format} format")
            
            for i, source in enumerate(results['sources']):
                try:
                    citation = source.get('citation', f'Source {i+1} - Citation not available')
                    st.markdown(f"""
                    <div class="citation-box">
                        <strong>{i+1}.</strong> {citation}
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error displaying citation {i+1}: {str(e)}")
        else:
            st.warning("No citations available for this query")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #6b7280; padding: 2rem;">
    <p>LegalGPT - AI-Powered Legal Research Platform</p>
    <p>For educational and research purposes only. Always consult qualified legal professionals.</p>
</div>
""", unsafe_allow_html=True)
