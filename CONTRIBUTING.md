# Contributing to LegalGPT

Thank you for your interest in contributing to LegalGPT! This document provides guidelines for contributing to the project.

## 🏆 Project Status

**Current Performance**: A+ Grade (93% Overall Score)
- **Groq Interface**: 93% accuracy, production-ready
- **Enhanced Mock**: 81% accuracy, offline learning
- **Evaluation Coverage**: 6 legal categories tested

## 🚀 Quick Start for Contributors

### Prerequisites

- Python 3.8+
- Git
- Basic understanding of AI/ML and legal concepts

### Development Setup

```bash
# 1. Fork and clone the repository
git clone https://github.com/yourusername/legalgpt.git
cd legalgpt

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install development dependencies
pip install -r requirements.txt
pip install -e ".[dev]"

# 4. Install pre-commit hooks
pre-commit install

# 5. Set up environment
cp .env.example .env
# Add your GROQ_API_KEY to .env
```

### Running the Application

```bash
# Test original interface
python frontend/launch_app.py

# Test Groq interface  
python frontend/launch_groq_app.py

# Run evaluation suite
python evaluation/evaluate_legalgpt.py
```

## 📋 How to Contribute

### 1. Types of Contributions

- **🐛 Bug Fixes**: Fix issues in existing functionality
- **✨ Features**: Add new capabilities (RAG improvements, UI enhancements)
- **📚 Documentation**: Improve docs, add examples
- **🧪 Testing**: Add test cases, improve evaluation
- **🎨 UI/UX**: Enhance Streamlit interfaces
- **⚡ Performance**: Optimize response times, accuracy

### 2. Contribution Process

1. **Check Issues**: Look for existing issues or create a new one
2. **Fork & Branch**: Create a feature branch from `main`
3. **Develop**: Make your changes following our guidelines
4. **Test**: Ensure all tests pass and maintain A+ performance
5. **Document**: Update relevant documentation
6. **Submit**: Create a pull request with clear description

### 3. Development Guidelines

#### Code Style
- **Python**: Follow PEP 8, use Black for formatting
- **Comments**: Clear, concise comments for complex logic
- **Docstrings**: Use Google-style docstrings
- **Type Hints**: Add type hints for function parameters

#### Testing Requirements
```bash
# Run all tests
python -m pytest tests/

# Run evaluation suite (must maintain A+ grade)
python evaluation/evaluate_legalgpt.py

# Check code quality
black src/ frontend/ evaluation/
flake8 src/ frontend/ evaluation/
```

#### Performance Standards
- **Accuracy**: Maintain >90% accuracy for new features
- **Response Time**: Keep <2s average response time
- **Evaluation**: All changes must pass evaluation suite

### 4. Specific Contribution Areas

#### 🧠 AI/ML Improvements
- **RAG Pipeline**: Enhance document retrieval accuracy
- **Model Integration**: Add support for new models
- **Prompt Engineering**: Improve legal query processing
- **Vector Search**: Optimize similarity search

#### 🎨 Frontend Enhancement
- **Streamlit UI**: Improve user experience
- **Session Management**: Better state handling
- **Visualization**: Add charts, metrics displays
- **Responsive Design**: Mobile-friendly interfaces

#### 📊 Evaluation & Testing
- **Test Cases**: Add legal query test cases
- **Metrics**: Implement new evaluation metrics
- **Benchmarking**: Performance comparison tools
- **Quality Assurance**: Automated testing

#### 📚 Legal Knowledge
- **Domain Expertise**: Improve legal accuracy
- **Citation Formats**: Better legal citation handling
- **Legal Categories**: Add new legal areas
- **Content Curation**: Enhance mock responses

## 🔧 Project Structure for Contributors

```
src/                     # Core application logic
├── models/             # LLM integrations (add new models here)
├── rag/               # RAG pipeline (improve retrieval here)
├── data_processing/   # Document processing (optimize here)
└── utils/             # Utility functions

frontend/               # User interfaces
├── legal_research_app.py    # Original interface
├── groq_legal_app.py       # Groq interface  
└── rag_integration.py      # RAG integration

evaluation/            # Testing and evaluation
├── evaluate_legalgpt.py    # Main evaluation suite
└── *.md                   # Performance reports

tools/                 # Development utilities
docs/                  # Documentation
tests/                 # Unit tests
```

## 📝 Pull Request Guidelines

### PR Title Format
- `feat: Add new legal category support`
- `fix: Resolve Groq API timeout issue`
- `docs: Update installation instructions`
- `test: Add contract law test cases`

### PR Description Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature  
- [ ] Documentation update
- [ ] Performance improvement

## Testing
- [ ] Evaluation suite passes (A+ grade maintained)
- [ ] Unit tests pass
- [ ] Manual testing completed

## Performance Impact
- Accuracy: X% (was Y%)
- Response Time: X.Xs (was Y.Ys)
- Evaluation Score: X% (was Y%)

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Tests added/updated
```

## 🏆 Contributor Recognition

Contributors will be recognized in:
- **README.md**: Contributor list
- **CHANGELOG.md**: Release notes
- **GitHub**: Contributor graphs
- **Project**: Special mentions for major contributions

## 🤝 Code of Conduct

### Our Standards
- **Respectful**: Be considerate and respectful
- **Inclusive**: Welcome diverse perspectives
- **Professional**: Maintain professional communication
- **Constructive**: Provide helpful feedback

### Legal Considerations
- **Accuracy**: Legal information should be accurate
- **Disclaimers**: Include appropriate legal disclaimers
- **Ethics**: Follow AI ethics guidelines
- **Privacy**: Respect user privacy and data

## 🛟 Getting Help

### Development Support
- **Issues**: Create GitHub issues for bugs/features
- **Discussions**: Use GitHub Discussions for questions
- **Documentation**: Check docs/ folder
- **Evaluation**: Run evaluation suite for guidance

### Contact
- **Project Lead**: Danial Asim
- **GitHub**: [@danialasim](https://github.com/danialasim)
- **LinkedIn**: [linkedin.com/in/danialasim](https://linkedin.com/in/danialasim)

## 📊 Current Priorities

1. **🎯 Maintain A+ Performance**: Keep evaluation scores high
2. **⚡ Performance Optimization**: Reduce response times
3. **📚 Legal Coverage**: Add more legal categories
4. **🔧 API Integration**: Improve Groq integration
5. **📱 UI Enhancement**: Better user experience

---

**Thank you for contributing to LegalGPT!** 🏛️

Together, we're building the future of AI-powered legal research with proven A+ performance.
