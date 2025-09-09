# 🚀 LegalGPT Groq Integration - Setup Guide

## 🎯 Overview

This integration adds baseline (non-fine-tuned) Llama model capabilities to LegalGPT using Groq's lightning-fast inference API. This provides an alternative to your existing fine-tuned model pipeline.

## 📦 New Components Added

### 1. **Groq API Integration** (`src/models/groq_integration.py`)
- **GroqLegalLLM**: Main class for Groq API interaction
- **GroqConfig**: Configuration management
- **Multiple Model Support**: Llama 3 8B, 70B, Mixtral, Gemma
- **Legal-Specific Prompting**: Optimized for legal research
- **Automatic Disclaimers**: Legal compliance features

### 2. **Vector Database Interface** (`src/models/vector_query.py`)
- **LegalVectorDB**: Simplified vector database interface
- **Mock Legal Data**: 8 sample legal documents for testing
- **Context Retrieval**: RAG-style context generation
- **Search Functionality**: Text-based document search

### 3. **New Streamlit Interface** (`frontend/groq_legal_app.py`)
- **Dedicated Groq UI**: Separate interface for baseline models
- **Model Selection**: Choose between available Groq models
- **Real-time Settings**: Adjustable temperature, tokens, etc.
- **Vector DB Integration**: Optional context retrieval
- **Professional UI**: Legal-themed interface

### 4. **Supporting Files**
- **Launch Script**: `frontend/launch_groq_app.py`
- **Environment Config**: `.env.groq`
- **Test Suite**: `test_groq_integration.py`
- **Updated Requirements**: Added `groq>=0.4.1`

## 🛠️ Installation & Setup

### 1. **Install Groq Package**
```bash
pip install groq
```

### 2. **Set Environment Variables**
Create a `.env.groq` file with your API key:
```bash
GROQ_API_KEY=your_groq_api_key_here
```

### 3. **Test the Integration**
```bash
python test_groq_integration.py
```

### 4. **Launch the Groq Interface**
```bash
# Option 1: Launch script
python frontend/launch_groq_app.py

# Option 2: Direct launch
streamlit run frontend/groq_legal_app.py --server.port 8502
```

## 🎯 Available Models

1. **llama-3.1-8b-instant** (Default)
   - Fast responses
   - Good for general legal queries
   - Low latency

2. **llama-3.1-70b-versatile**
   - Higher quality responses
   - Better reasoning
   - Slower than 8B

3. **mixtral-8x7b-32768**
   - Large context window (32K tokens)
   - Good for long documents
   - Excellent reasoning

4. **gemma-7b-it**
   - Google's instruction-tuned model
   - Good performance-speed balance

## 🔧 Configuration

### Environment Variables
```bash
# Required
GROQ_API_KEY=your_groq_api_key_here

# Optional
GROQ_DEFAULT_MODEL=llama-3.1-8b-instant
GROQ_MAX_TOKENS=1000
GROQ_TEMPERATURE=0.1
```

### Model Parameters
- **Temperature**: 0.0-1.0 (creativity level)
- **Max Tokens**: Response length limit
- **Top P**: Nucleus sampling parameter
- **Stream**: Real-time response streaming

## 🎨 User Interface

### Main Features
1. **Model Selection Dropdown**
   - Choose from available Groq models
   - Real-time model switching

2. **Settings Panel**
   - Adjustable temperature
   - Max tokens control
   - Vector database toggle

3. **Legal Query Interface**
   - Multi-line text input
   - Query history
   - Copy response button

4. **Vector Database Integration**
   - Toggle context retrieval
   - Search legal documents
   - RAG-enhanced responses

## 📊 Performance Characteristics

### Speed Comparison
- **Groq API**: ~0.5-2 seconds
- **Local Models**: 10-30 seconds
- **Fine-tuned Models**: 5-15 seconds

### Quality Comparison
- **Fine-tuned**: Highest accuracy for legal domain
- **Groq LLama 70B**: Very good general performance
- **Groq LLama 8B**: Good speed-quality balance

## 🧪 Testing

### Quick Test
```bash
python test_groq_integration.py
```

### Expected Output
```
🚀 Testing Groq Integration...
✅ API connection successful
✅ Model response received
✅ Vector database working
✅ All tests passed!
```

## 🔍 Troubleshooting

### Common Issues

1. **API Key Not Found**
   ```bash
   export GROQ_API_KEY="your_key_here"
   ```

2. **Import Errors**
   ```bash
   pip install groq streamlit
   ```

3. **Rate Limiting**
   - Check your Groq API limits
   - Reduce request frequency

4. **Model Not Available**
   - Check available models in Groq console
   - Update model names in config

### Debug Mode
```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🚀 Usage Examples

### Basic Query
```python
from src.models.groq_integration import GroqLegalLLM

llm = GroqLegalLLM()
response = llm.query("What is contract law?")
print(response)
```

### With Vector Context
```python
from src.models.groq_integration import GroqLegalLLM
from src.models.vector_query import LegalVectorDB

llm = GroqLegalLLM()
vector_db = LegalVectorDB()

context = vector_db.search("contract law", top_k=3)
response = llm.query_with_context("What is contract law?", context)
print(response)
```

### Custom Configuration
```python
config = GroqConfig(
    model="llama-3.1-70b-versatile",
    temperature=0.3,
    max_tokens=2000
)

llm = GroqLegalLLM(config=config)
response = llm.query("Explain tort law")
```

## 📈 Integration Benefits

### 1. **Speed**
- 10-20x faster than local inference
- Real-time response streaming
- No GPU requirements

### 2. **Scalability**
- No hardware limitations
- Auto-scaling API
- Pay-per-use model

### 3. **Flexibility**
- Multiple model options
- Easy model switching
- No model management overhead

### 4. **Quality**
- State-of-the-art base models
- Regular model updates
- Consistent performance

## 🔗 Related Files

- **Core Integration**: `src/models/groq_integration.py`
- **Vector Database**: `src/models/vector_query.py`
- **Streamlit App**: `frontend/groq_legal_app.py`
- **Launch Script**: `frontend/launch_groq_app.py`
- **Test Suite**: `test_groq_integration.py`
- **Environment**: `.env.groq`

## 📋 Next Steps

1. **Get Groq API Key**: [Groq Console](https://console.groq.com)
2. **Set Environment Variables**: Configure `.env.groq`
3. **Test Integration**: Run `test_groq_integration.py`
4. **Launch Interface**: Use `launch_groq_app.py`
5. **Explore Models**: Try different model options

---

*This integration provides a powerful baseline model alternative to complement your existing fine-tuned LegalGPT pipeline.*
