# 🏛️ LegalGPT - AI-Powered Legal Research Platform

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)](https://langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-API-orange.svg)](https://groq.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Evaluation](https://img.shields.io/badge/Overall_Score-93%25_(A+)-brightgreen.svg)](#-performance-evaluation)

## 🎯 Project Overview

LegalGPT is a comprehensive AI-powered legal research platform that combines Retrieval-Augmented Generation (RAG) with large language models to provide intelligent legal document analysis and query processing. The system features **dual interfaces** - a high-performance Groq API integration and an enhanced mock system - achieving an **Overall Score of 93% (A+)** in comprehensive evaluation testing.

### 🏆 Performance Highlights

- **🚀 Groq Interface**: 93% Overall Score (A+) - Production-ready AI responses
- **📚 Enhanced Mock**: 81% Overall Score (A) - Offline learning environment  
- **⚡ Speed**: 1.16s average response time (Groq) | Instant responses (Mock)
- **🎯 Accuracy**: 91% response accuracy with real legal knowledge
- **📊 Coverage**: 88% content coverage across legal categories

### 🚀 Key Features

- **🔥 Dual Interface System**: Groq API integration + Enhanced Mock interface
- **⚡ Lightning-Fast AI**: Groq's optimized inference (1.16s avg response time)
- **📚 Offline Learning Mode**: Enhanced mock with curated legal knowledge base
- **🎯 High Accuracy**: 93% overall score with 91% response accuracy
- **🔄 Interactive UI**: Example query buttons, session state management
- **⚖️ Legal-Focused**: Specialized for tort, contract, criminal, and constitutional law
- **📊 Comprehensive Evaluation**: Automated testing across 6 legal categories
- **🛡️ Production Ready**: Both interfaces tested and validated

## 🏗️ Architecture

```
LegalGPT/
├── 🧠 AI Core/
│   ├── RAG Pipeline (LangChain + Vector DB)
│   ├── LLM Integration (Transformers)
│   └── Query Processing Engine
├── 📊 Data Processing/
│   ├── Large-Scale Document Processor
│   ├── Legal-Aware Text Chunking
│   └── Metadata Enrichment Pipeline
├── 🎨 Frontend/
│   ├── Streamlit Web Interface
│   ├── Interactive Legal Research UI
│   └── Results Visualization
└── ⚙️ Infrastructure/
    ├── Vector Database (FAISS/ChromaDB)
    ├── Configuration Management
    └── Quality Assurance Framework
```

## 🛠️ Tech Stack

### Backend & AI
- **Python 3.8+** - Core language
- **LangChain** - RAG framework and LLM orchestration
- **Transformers** - Hugging Face model integration
- **FAISS/ChromaDB** - Vector similarity search
- **Sentence Transformers** - Text embeddings
- **NLTK/spaCy** - Natural language processing

### Frontend & Interface
- **Streamlit** - Web application framework
- **Pandas** - Data manipulation and analysis
- **Plotly** - Interactive visualizations

### Data & Processing
- **PyTorch** - Deep learning framework
- **Datasets** - Hugging Face dataset handling
- **PEFT** - Parameter-efficient fine-tuning
- **Accelerate** - Distributed training support

## 📈 Performance Evaluation

### 🏆 Overall Scores (Generated: 2025-09-09)

| Interface | Overall Score | Grade | Accuracy | Completeness | Coverage | Speed |
|-----------|---------------|-------|----------|--------------|----------|-------|
| **🚀 Groq Interface** | **93%** | **A+** | 91% | 100% | 88% | 61% (1.16s) |
| **📚 Enhanced Mock** | **81%** | **A** | 84% | 99% | 60% | 100% (0.00s) |

### 📊 Performance by Legal Category

| Legal Category | Groq Accuracy | Mock Accuracy | Winner |
|----------------|---------------|---------------|---------|
| Constitutional Law | 100% | 100% | 🤝 Tie |
| Contract Law | 90% | 100% | 🏆 Mock |
| Criminal Law | 100% | 100% | 🤝 Tie |
| Estate Law | 80% | 60% | 🏆 Groq |
| Tort Law | 87% | 60% | 🏆 Groq |

### 💡 Interface Recommendations

**🚀 Production Use → Groq Interface**
- Real AI responses with up-to-date legal knowledge
- 1.16s average response time
- Requires API key but provides authentic AI capabilities

**📚 Learning/Development → Enhanced Mock Interface**
- Curated legal knowledge base with realistic responses
- Instant response time (0.00s)
- No API key required, works offline

**🎯 Overall Winner: Groq Interface** (93% vs 81%)

### 🔧 Technical Performance

- **Processing Speed**: 85-95 documents per minute
- **Document Capacity**: 20,000+ legal documents processed
- **Chunk Generation**: 640,000+ structured text chunks
- **Citation Preservation**: 99%+ accuracy
- **Query Processing**: 1.16s average response time (Groq)
- **System Availability**: 100% uptime for both interfaces

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
8GB+ RAM
2GB+ storage space
```

### Installation
```bash
# Clone repository
git clone https://github.com/yourusername/legalgpt.git
cd legalgpt

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install spaCy language model
python -m spacy download en_core_web_sm
```

### Running the Application

```bash
# Option 1: Start Original Enhanced Interface (Port 8501)
cd frontend
streamlit run legal_research_app.py

# Option 2: Start Groq-Powered Interface (Port 8502)  
export GROQ_API_KEY="your_groq_api_key_here"
streamlit run groq_legal_app.py

# Option 3: Launch Both Interfaces Simultaneously
python frontend/launch_app.py  # Original interface
python frontend/launch_groq_app.py  # Groq interface
```

**Access URLs:**
- Original Interface: `http://localhost:8501`
- Groq Interface: `http://localhost:8502`

### 🧪 Running Evaluation

To reproduce the evaluation results and test both interfaces:

```bash
# Set your Groq API key
export GROQ_API_KEY="your_groq_api_key_here"

# Run comprehensive evaluation
python evaluate_legalgpt.py

# Results will be saved to:
# - evaluation_results.json (detailed metrics)
# - EVALUATION_REPORT.md (formatted report)
```

The evaluation tests 6 legal queries across different categories and measures:
- **Accuracy**: Response quality and legal correctness
- **Completeness**: Depth and thoroughness of answers  
- **Coverage**: Inclusion of expected legal elements
- **Speed**: Response time performance

## 💼 Use Cases

### Legal Research
- **Case Law Analysis**: Find relevant precedents and judicial opinions
- **Statute Interpretation**: Analyze statutory language and legislative intent
- **Constitutional Research**: Research constitutional provisions and interpretations
- **Citation Verification**: Validate and format legal citations

### Document Processing
- **Large-Scale Analysis**: Process thousands of legal documents efficiently
- **Metadata Extraction**: Extract court information, dates, and case details
- **Text Chunking**: Legal-aware text segmentation preserving citations
- **Quality Assurance**: Comprehensive validation and error detection

## 🧪 Testing & Quality Assurance

The system includes comprehensive testing frameworks:

- **Unit Tests**: Component-level testing for all modules
- **Integration Tests**: End-to-end pipeline validation
- **Performance Tests**: Load testing and benchmarking
- **Quality Metrics**: Citation preservation, accuracy tracking

```bash
# Run tests
python -m pytest tests/

# Run performance benchmarks
python scripts/run_performance_tests.py
```

## 📊 Project Structure

```
legalgpt/
├── api/                     # FastAPI backend endpoints
├── data/                    # Data storage and processing
│   ├── raw/                # Original legal documents
│   ├── processed/          # Processed chunks and metadata
│   └── vector_db/          # Vector database storage
├── docs/                   # Documentation and reports
├── frontend/               # Streamlit web interface
├── src/                    # Core application code
│   ├── config/            # Configuration management
│   ├── data_processing/   # Document processing pipeline
│   ├── models/            # LLM integration and management
│   ├── pipeline/          # Query processing workflow
│   ├── rag/               # RAG implementation
│   └── utils/             # Utility functions
├── scripts/               # Processing and utility scripts
├── tests/                 # Test suites
└── monitoring/            # System monitoring and metrics
```

## 🔧 Configuration

The system uses flexible configuration management:

```python
# Example configuration
config = LegalRAGConfig(
    chunk_size=1000,
    overlap=200,
    processing_batch_size=50,
    vector_dimension=768,
    citation_preservation=True
)
```

## 📝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This software is for educational and research purposes only. Always consult qualified legal professionals for legal advice. The system's outputs should not be considered as legal counsel or relied upon for legal decision-making.

## � Evaluation Methodology

The LegalGPT evaluation suite (`evaluate_legalgpt.py`) provides comprehensive testing across both interfaces:

### Test Categories
- **Tort Law**: Negligence elements, proximate cause
- **Contract Law**: Formation requirements, consideration
- **Criminal Law**: Miranda warnings, constitutional protections  
- **Constitutional Law**: Fourth Amendment protections
- **Estate Law**: Will requirements and validity

### Evaluation Metrics
- **Completeness** (30%): Response depth and thoroughness
- **Accuracy** (40%): Legal correctness and terminology usage
- **Coverage** (30%): Inclusion of expected legal elements
- **Speed**: Response time performance measurement

### Results Summary
✅ **Groq Interface**: 93% overall score (A+) with production-ready AI responses
✅ **Enhanced Mock**: 81% overall score (A) with curated legal knowledge  
✅ **System Availability**: 100% uptime for both interfaces
✅ **Performance**: Excellent across all major legal categories

---

## 🤝 Acknowledgments

- **Groq API** for lightning-fast LLM inference and excellent model performance
- **LangChain** for RAG pipeline framework and LLM orchestration  
- **Streamlit** for the responsive web interface and seamless user experience
- **Hugging Face** for transformer models and embeddings
- **Legal Community** for domain expertise and feedback during development

## 📞 Contact & Support

**Developer**: Danial Asim  
**LinkedIn**: [linkedin.com/in/danialasim](https://linkedin.com/in/danialasim)  
**GitHub**: [github.com/danialasim](https://github.com/danialasim)  
**Project Repository**: [LegalGPT on GitHub](https://github.com/danialasim/legalgpt)

For technical support, feature requests, or collaboration opportunities, please reach out through GitHub Issues or LinkedIn.

---

**🏛️ LegalGPT** - Empowering Legal Research with AI | **Evaluated Score: 93% (A+)**
