# 🏛️ LegalGPT - Project Structure

## 📁 Directory Organization

```
legalgpt/
├── 📋 README.md                    # Main project documentation
├── 📦 requirements.txt             # Python dependencies  
├── ⚙️ .env.example                 # Environment template
├── 🚫 .gitignore                   # Git ignore rules
│
├── 🎨 frontend/                    # User Interfaces
│   ├── legal_research_app.py       # Original enhanced interface
│   ├── groq_legal_app.py          # Groq-powered interface  
│   ├── launch_app.py              # Original app launcher
│   ├── launch_groq_app.py         # Groq app launcher
│   ├── rag_integration.py         # RAG pipeline integration
│   └── requirements_streamlit.txt  # Frontend dependencies
│
├── 🧠 src/                        # Core Application Code
│   ├── config/                    # Configuration management
│   ├── data_processing/           # Document processing pipeline
│   ├── models/                    # LLM integration & management
│   │   ├── groq_integration.py    # Groq API integration
│   │   ├── llama_integration.py   # Local model integration
│   │   └── vector_query.py        # Vector database queries
│   ├── pipeline/                  # Query processing workflow
│   ├── rag/                       # RAG implementation
│   ├── utils/                     # Utility functions
│   └── vector_db/                 # Vector database management
│
├── 🔧 api/                        # FastAPI Backend (Future)
│   ├── __init__.py
│   ├── middleware/
│   ├── models/
│   └── routers/
│
├── 📊 data/                       # Data Storage
│   ├── raw/                       # Original legal documents
│   │   ├── courtlistener/         # Court opinions
│   │   └── ledgar/                # Legal contracts
│   ├── processed/                 # Processed chunks & metadata
│   ├── models/                    # Model storage
│   ├── embeddings/                # Vector embeddings
│   └── vector_db/                 # Vector database files
│
├── 🧪 evaluation/                 # Performance Testing
│   ├── evaluate_legalgpt.py       # Comprehensive evaluation suite
│   ├── EVALUATION_REPORT.md       # Performance results (A+ grade)
│   ├── EVALUATION_SUMMARY.md      # Achievement summary
│   └── evaluation_results.json    # Raw evaluation data
│
├── 🛠️ tools/                      # Utilities & Scripts
│   ├── fix_legalgpt.py           # System repair utilities
│   ├── quick_fix.py              # Quick fixes
│   └── test_groq_integration.py   # Integration testing
│
├── 📜 scripts/                    # Processing Scripts
│   ├── demo_showcase.py           # Demo functionality
│   ├── optimized_large_scale_processing.py
│   ├── run_final_large_scale_processing.py
│   └── validate_processing_setup.py
│
├── 📚 docs/                       # Documentation
│   ├── ADVANCED_QUERY_PROCESSING_COMPLETE.md
│   ├── ADVANCED_RAG_COMPLETE.md
│   ├── DEPLOYMENT.md
│   ├── LLM_INTEGRATION_COMPLETE.md
│   └── reports/                   # Status reports
│       ├── COMPREHENSIVE_PROJECT_REVIEW.md
│       ├── GROQ_INTEGRATION_GUIDE.md
│       └── LEGALGPT_STATUS.md
│
├── 📓 notebooks/                  # Jupyter Notebooks
│   └── Llama3_1_(8B)_Alpaca(1).ipynb
│
├── 🧪 tests/                      # Test Suites
│   ├── test_api/
│   ├── test_data_processing/
│   └── test_models/
│
└── 📊 monitoring/                 # System Monitoring
    ├── logs/                      # Application logs
    └── metrics/                   # Performance metrics
```

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Clone repository
git clone https://github.com/yourusername/legalgpt.git
cd legalgpt

# Create virtual environment  
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration
```bash
# Copy environment template
cp .env.example .env

# Add your Groq API key to .env
echo "GROQ_API_KEY=your_groq_api_key_here" >> .env
```

### 3. Run Applications
```bash
# Original Enhanced Interface (Port 8501)
python frontend/launch_app.py

# Groq-Powered Interface (Port 8502)  
python frontend/launch_groq_app.py

# Run Evaluation Suite
python evaluation/evaluate_legalgpt.py
```

## 📊 Performance Scores

- **🏆 Overall Grade**: A+ (93% Groq Interface)
- **🎯 Accuracy**: 91% response accuracy
- **⚡ Speed**: 1.16s average response time
- **📚 Coverage**: 88% legal element coverage

## 🔧 Development

### Code Organization
- **`src/`** - Core application logic
- **`frontend/`** - User interfaces (Streamlit)
- **`evaluation/`** - Testing and performance measurement
- **`tools/`** - Development utilities
- **`data/`** - Data storage (excluded from git)

### Testing
```bash
# Run evaluation suite
python evaluation/evaluate_legalgpt.py

# Run unit tests  
python -m pytest tests/

# Fix common issues
python tools/quick_fix.py
```

## 📝 Contributing

1. Fork the repository
2. Create a feature branch
3. Run evaluation suite to ensure quality
4. Submit pull request

---

🏛️ **LegalGPT** - AI-Powered Legal Research with A+ Performance
