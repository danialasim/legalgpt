"""
Groq-Powered Legal Research Interface
New Streamlit interface for baseline model queries using Groq API
"""

import streamlit as st
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import time

# Add the src directory to the path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

try:
    from models.groq_integration import GroqLegalLLM, GroqConfig
    from models.vector_query import LegalVectorDB
    GROQ_AVAILABLE = True
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.info("Make sure Groq integration is properly set up.")
    GROQ_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="LegalGPT - Groq Edition",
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
    .groq-header {
        background: linear-gradient(135deg, #0f766e 0%, #059669 50%, #10b981 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(15, 118, 110, 0.3);
    }
    
    .groq-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .groq-header p {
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
    
    /* Model selection styling */
    .model-selector {
        background: #f0fdf4;
        border: 2px solid #22c55e;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        color: #1f2937;
        font-weight: 500;
    }
    
    /* Results styling */
    .result-box {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        color: #1f2937;
        line-height: 1.6;
    }
    
    .context-box {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        color: #374151;
    }
    
    .metrics-container {
        display: flex;
        justify-content: space-around;
        background: #f8fafc;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .metric-item {
        text-align: center;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: bold;
        margin: 0;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: #6b7280;
        margin: 0;
    }
    
    /* Status indicators */
    .status-success {
        color: #059669;
        font-weight: 600;
    }
    
    .status-error {
        color: #dc2626;
        font-weight: 600;
    }
    
    /* Tab content styling */
    .tab-content h3 {
        color: #1f2937;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    
    /* Ensure all text is visible */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 0 16px;
        color: #374151;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #059669;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'groq_query_history' not in st.session_state:
    st.session_state.groq_query_history = []
if 'groq_current_results' not in st.session_state:
    st.session_state.groq_current_results = None
if 'current_query' not in st.session_state:
    st.session_state.current_query = ""

# Enhanced Header
st.markdown("""
<div class="groq-header">
    <h1>🚀 LegalGPT - Groq Edition</h1>
    <p>Baseline Legal Research with Groq's Llama Models</p>
    <div style="margin-top: 1rem; font-size: 0.9rem; opacity: 0.8;">
        🔥 Powered by Groq • ⚡ Fast Inference • 🤖 Baseline Llama Models
    </div>
</div>
""", unsafe_allow_html=True)

# Legal Disclaimer
st.markdown("""
<div class="disclaimer-box">
    <h3>⚠️ Legal Disclaimer</h3>
    <p><strong>IMPORTANT:</strong> This is a legal research tool using baseline (non-fine-tuned) models for educational and informational purposes only. 
    Responses are generated by AI and should not be considered as legal advice. Always consult qualified legal professionals for specific legal matters.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for settings
with st.sidebar:
    st.header("🔧 Groq Settings")
    
    # API Key input
    api_key = st.text_input(
        "Groq API Key", 
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Enter your Groq API key"
    )
    
    # Model selection
    if GROQ_AVAILABLE:
        try:
            temp_llm = GroqLegalLLM(GroqConfig(api_key=api_key or "dummy"))
            available_models = temp_llm.get_available_models()
        except:
            if GROQ_AVAILABLE:
                available_models = {
                    "llama-3.1-8b-instant": "Llama 3.1 8B (Instant)",
                    "llama-3.3-70b-versatile": "Llama 3.3 70B (Versatile)",
                    "openai/gpt-oss-120b": "GPT-OSS 120B (OpenAI)",
                    "openai/gpt-oss-20b": "GPT-OSS 20B (OpenAI)"
                }
            else:
                available_models = {"llama-3.1-8b-instant": "Llama 3.1 8B (Instant)"}
    
    selected_model = st.selectbox(
        "Select Groq Model",
        options=list(available_models.keys()),
        format_func=lambda x: available_models[x],
        help="Choose the model for legal research"
    )
    
    st.markdown(f"""
    <div class="model-selector">
        <strong>Selected Model:</strong><br>
        {available_models[selected_model]}
    </div>
    """, unsafe_allow_html=True)
    
    # Model parameters
    st.subheader("Model Parameters")
    max_tokens = st.slider("Max Tokens", 100, 2048, 1024)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1)
    
    # Vector DB settings
    st.subheader("📚 Vector Database")
    use_vector_db = st.checkbox("Use Vector Database", value=True)
    
    if use_vector_db:
        max_context = st.slider("Max Context Length", 500, 3000, 2000)
        top_k_results = st.slider("Top K Results", 1, 10, 3)

# Main interface
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🔍 Legal Research Query")
    
    # Quick example buttons (placed before text area to update session state)
    st.subheader("📚 Example Queries")
    example_col1, example_col2, example_col3 = st.columns(3)
    
    with example_col1:
        if st.button("Fourth Amendment Rights"):
            st.session_state.current_query = "What does the Fourth Amendment protect against?"
    
    with example_col2:
        if st.button("Contract Formation"):
            st.session_state.current_query = "What are the essential elements for contract formation?"
    
    with example_col3:
        if st.button("Miranda Rights"):
            st.session_state.current_query = "When must Miranda warnings be given?"
    
    # Query input (uses session state value)
    query = st.text_area(
        "Enter your legal research question:",
        value=st.session_state.current_query,
        height=100,
        placeholder="e.g., What are the elements of negligence in tort law?",
        key="query_input"
    )
    
    # Update session state when user types in text area
    if query != st.session_state.current_query:
        st.session_state.current_query = query
    
    # Process query
    if st.button("🚀 Search Legal Database", type="primary") and query:
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar.")
        elif not GROQ_AVAILABLE:
            st.error("Groq integration not available. Please install required dependencies.")
        else:
            with st.spinner("Processing your legal research query..."):
                try:
                    # Initialize Groq LLM
                    config = GroqConfig(
                        api_key=api_key,
                        model=selected_model
                    )
                    # Update config parameters
                    config.max_tokens = max_tokens
                    config.temperature = temperature
                    
                    groq_llm = GroqLegalLLM(config)
                    
                    # Get context from vector database if enabled
                    context = None
                    context_results = []
                    
                    if use_vector_db:
                        vector_db = LegalVectorDB()
                        context = vector_db.get_context_for_query(query, max_context)
                        context_results = vector_db.search(query, top_k_results)
                    
                    # Generate response
                    result = groq_llm.generate_response(
                        query=query,
                        context=context
                    )
                    
                    # Store results
                    st.session_state.groq_current_results = {
                        "query": query,
                        "result": result,
                        "context_results": context_results,
                        "settings": {
                            "model": selected_model,
                            "max_tokens": max_tokens,
                            "temperature": temperature,
                            "used_vector_db": use_vector_db
                        }
                    }
                    
                    # Add to history
                    st.session_state.groq_query_history.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "query": query,
                        "model": selected_model,
                        "status": result["status"]
                    })
                    
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")

with col2:
    st.header("📊 System Status")
    
    # System status check
    if GROQ_AVAILABLE and api_key:
        try:
            config = GroqConfig(api_key=api_key, model=selected_model)
            groq_llm = GroqLegalLLM(config)
            connection_status = groq_llm.test_connection()
            
            if connection_status:
                st.success("✅ Groq API Connected")
            else:
                st.error("❌ Groq API Connection Failed")
        except:
            st.warning("⚠️ API Key Required")
    else:
        st.warning("⚠️ Groq Not Available")
    
    # Vector DB status
    if use_vector_db:
        try:
            vector_db = LegalVectorDB()
            db_stats = vector_db.get_database_stats()
            st.info(f"📚 Vector DB: {db_stats['total_documents']} docs")
        except:
            st.warning("⚠️ Vector DB Not Available")
    
    # Query history
    st.subheader("📜 Recent Queries")
    if st.session_state.groq_query_history:
        for item in st.session_state.groq_query_history[-5:]:
            status_class = "status-success" if item["status"] == "success" else "status-error"
            st.markdown(f"""
            <div style="font-size: 0.8rem; margin: 0.5rem 0; padding: 0.5rem; background: #f9fafb; border-radius: 5px;">
                <strong>{item['timestamp']}</strong><br>
                <span class="{status_class}">{item['status'].upper()}</span> | {item['model']}<br>
                <em>{item['query'][:50]}...</em>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No queries yet")

# Display results
if st.session_state.groq_current_results:
    results = st.session_state.groq_current_results
    result = results["result"]
    
    st.header("📋 Query Results")
    
    # Metrics display
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        status = result["status"]
        status_class = "status-success" if status == "success" else "status-error"
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value {status_class}">{status.upper()}</h2>
            <p class="metric-label">Status</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #059669;">{result['model']}</h2>
            <p class="metric-label">Model Used</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        processing_time = result.get('processing_time', 0)
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #7c3aed;">{processing_time:.2f}s</h2>
            <p class="metric-label">Processing Time</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        tokens = result.get('tokens_used', 'N/A')
        st.markdown(f"""
        <div class="metric-item">
            <h2 class="metric-value" style="color: #dc2626;">{tokens}</h2>
            <p class="metric-label">Tokens Used</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Tabs for organized results
    tab1, tab2, tab3 = st.tabs(["🤖 AI Response", "📚 Retrieved Context", "⚙️ Details"])
    
    with tab1:
        st.markdown('<div class="tab-content">', unsafe_allow_html=True)
        st.markdown("### 🤖 Groq AI Response")
        
        answer = result.get('answer', 'No response generated')
        # Replace newlines with HTML breaks
        formatted_answer = answer.replace('\n', '<br>').replace('\r\n', '<br>')
        st.markdown(f"""
        <div class="result-box">
            {formatted_answer}
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.markdown('<div class="tab-content">', unsafe_allow_html=True)
        st.markdown("### 📚 Retrieved Legal Context")
        
        if results.get('context_results'):
            st.success(f"Found {len(results['context_results'])} relevant sources")
            
            for i, doc_result in enumerate(results['context_results']):
                metadata = doc_result['metadata']
                st.markdown(f"""
                <div class="context-box">
                    <strong>Source {i+1}:</strong> {metadata.get('source', 'Unknown')}<br>
                    <strong>Citation:</strong> {metadata.get('citation', 'No citation')}<br>
                    <strong>Relevance:</strong> {doc_result['score']:.2f}<br><br>
                    <strong>Content:</strong> {doc_result['text']}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No vector database results (vector DB disabled or unavailable)")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        st.markdown('<div class="tab-content">', unsafe_allow_html=True)
        st.markdown("### ⚙️ Query Details")
        
        settings = results.get('settings', {})
        st.json({
            "query": results['query'],
            "model_settings": settings,
            "api_response": {
                "status": result['status'],
                "processing_time": result.get('processing_time'),
                "tokens_used": result.get('tokens_used'),
                "timestamp": result.get('timestamp')
            }
        })
        st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
---
<div style="text-align: center; color: #6b7280; padding: 2rem;">
    <p><strong>LegalGPT - Groq Edition</strong></p>
    <p>Powered by Groq's Lightning-Fast Inference • Baseline Llama Models</p>
    <p>⚖️ For Educational and Research Purposes Only</p>
</div>
""", unsafe_allow_html=True)
