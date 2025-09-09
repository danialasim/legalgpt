"""
Groq API Integration for LegalGPT
Provides baseline LLM capabilities using Groq's hosted Llama models
"""

import os
import logging
from typing import Dict, List, Any, Optional
import json
import time
from dataclasses import dataclass

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    print("Warning: groq package not installed. Install with: pip install groq")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GroqConfig:
    """Configuration for Groq LLM integration"""
    
    def __init__(self, api_key: str = None, model: str = "llama-3.1-8b-instant"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model
        self.max_tokens = 4096
        self.temperature = 0.1
        self.top_p = 0.95
        
        # Available models (Production models as of December 2024)
        self.available_models = [
            "llama-3.1-8b-instant",     # Fast, good for general queries
            "llama-3.3-70b-versatile",  # More capable, larger context
            "openai/gpt-oss-120b",      # OpenAI's open-weight model
            "openai/gpt-oss-20b"        # Smaller OpenAI model
        ]


class GroqLegalLLM:
    """
    Groq API integration for legal queries using baseline Llama models
    Provides non-fine-tuned LLM capabilities for legal research
    """
    
    def __init__(self, config: Optional[GroqConfig] = None):
        """Initialize Groq LLM with configuration"""
        if not GROQ_AVAILABLE:
            raise ImportError("Groq package not available. Install with: pip install groq")
        
        # Use provided config or create default
        self.config = config or GroqConfig(
            api_key=os.getenv("GROQ_API_KEY", ""),
            model="llama-3.1-8b-instant"
        )
        
        if not self.config.api_key:
            raise ValueError("GROQ_API_KEY is required. Set it in environment or config.")
        
        # Initialize Groq client
        self.client = Groq(api_key=self.config.api_key)
        
        # Available models for legal use (updated current models)
        self.available_models = {
            "llama-3.1-8b-instant": "Llama 3.1 8B (Instant, Fast for general queries)",
            "llama-3.3-70b-versatile": "Llama 3.3 70B (Versatile, Better for complex analysis)",
            "openai/gpt-oss-120b": "GPT-OSS 120B (OpenAI's open-weight model)",
            "openai/gpt-oss-20b": "GPT-OSS 20B (Smaller OpenAI model)"
        }
        
        logger.info(f"Groq LLM initialized with model: {self.config.model}")
    
    def generate_response(
        self, 
        query: str, 
        context: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate a response using Groq API
        
        Args:
            query: User question
            context: Retrieved context from vector database
            system_prompt: Custom system prompt for legal guidance
            
        Returns:
            Dictionary with response and metadata
        """
        try:
            start_time = time.time()
            
            # Build messages for Groq API
            messages = []
            
            # Add system prompt
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            else:
                messages.append({
                    "role": "system", 
                    "content": self._get_default_legal_system_prompt()
                })
            
            # Add context if provided
            if context:
                context_message = f"Relevant Legal Context:\n{context}\n\nBased on the above context, please answer the following question:"
                messages.append({"role": "user", "content": context_message})
            
            # Add user query
            messages.append({"role": "user", "content": query})
            
            # Call Groq API
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p
            )
            
            processing_time = time.time() - start_time
            
            # Extract response
            answer = response.choices[0].message.content
            
            # Add legal disclaimer
            answer_with_disclaimer = self._add_legal_disclaimer(answer)
            
            return {
                "answer": answer_with_disclaimer,
                "model": self.config.model,
                "processing_time": processing_time,
                "tokens_used": response.usage.total_tokens if hasattr(response, 'usage') else None,
                "status": "success",
                "timestamp": time.time()
            }
            
        except Exception as e:
            logger.error(f"Error generating response with Groq: {e}")
            return {
                "answer": f"Sorry, I encountered an error: {str(e)}",
                "model": self.config.model,
                "processing_time": 0,
                "tokens_used": 0,
                "status": "error",
                "error": str(e),
                "timestamp": time.time()
            }
    
    def _get_default_legal_system_prompt(self) -> str:
        """Get default system prompt for legal queries"""
        return """You are a helpful legal research assistant. You provide informative responses about legal topics based on the context provided. 

IMPORTANT GUIDELINES:
1. Always base your responses on the provided legal context when available
2. Clearly distinguish between facts and legal interpretations
3. Cite relevant cases, statutes, or regulations when mentioned in the context
4. If the context doesn't contain sufficient information, clearly state this limitation
5. Avoid giving specific legal advice - focus on explaining legal concepts and precedents
6. Use clear, professional language appropriate for legal research

Remember: Your responses are for informational and educational purposes only and should not be considered as legal advice."""

    def _add_legal_disclaimer(self, answer: str) -> str:
        """Add appropriate legal disclaimer to responses"""
        disclaimer = "\n\n⚖️ **Legal Disclaimer:** This response is for informational and educational purposes only and does not constitute legal advice. Always consult with a qualified attorney for specific legal matters."
        return answer + disclaimer
    
    def get_available_models(self) -> Dict[str, str]:
        """Get list of available Groq models for legal use"""
        return self.available_models
    
    def switch_model(self, model_name: str) -> bool:
        """Switch to a different Groq model"""
        if model_name in self.available_models:
            self.config.model = model_name
            logger.info(f"Switched to model: {model_name}")
            return True
        else:
            logger.warning(f"Model {model_name} not available")
            return False
    
    def test_connection(self) -> bool:
        """Test connection to Groq API"""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            logger.info("Groq API connection successful")
            return True
        except Exception as e:
            logger.error(f"Groq API connection failed: {e}")
            return False


# Convenience function for easy initialization
def create_groq_llm(api_key: Optional[str] = None, model_name: str = "llama-3.1-8b-instant") -> GroqLegalLLM:
    """
    Create a Groq LLM instance with simple configuration
    
    Args:
        api_key: Groq API key (uses environment variable if not provided)
        model_name: Model to use for generation
        
    Returns:
        Configured GroqLegalLLM instance
    """
    config = GroqConfig(
        api_key=api_key or os.getenv("GROQ_API_KEY", ""),
        model=model_name
    )
    return GroqLegalLLM(config)
