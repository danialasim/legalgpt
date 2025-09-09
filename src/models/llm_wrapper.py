"""
Custom LLM Wrapper for Fine-tuned Llama 3.1
Integrates fine-tuned legal model with LangChain
"""

import torch
from typing import Any, Dict, List, Optional, Union
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    pipeline
)
from peft import PeftModel
import logging

logger = logging.getLogger(__name__)


class LegalLlamaLLM(LLM):
    """
    Custom LangChain LLM wrapper for fine-tuned Llama 3.1 legal model
    Supports both base model and LoRA fine-tuned versions
    """
    
    # LangChain required properties
    model_name: str = "legal-llama-3.1-8b"
    temperature: float = 0.1
    max_new_tokens: int = 512
    top_p: float = 0.9
    do_sample: bool = True
    
    # Custom properties
    base_model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    finetuned_model_path: Optional[str] = None
    device: str = "auto"
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    torch_dtype: str = "float16"
    
    # Internal attributes
    tokenizer: Any = None
    model: Any = None
    pipeline: Any = None
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._load_model()
    
    @property
    def _llm_type(self) -> str:
        """Return type of LLM for LangChain"""
        return "legal_llama"
    
    def _load_model(self):
        """Load the fine-tuned Llama model and tokenizer"""
        try:
            logger.info(f"Loading Legal Llama model: {self.base_model_name}")
            
            # Configure quantization if requested
            quantization_config = None
            if self.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=getattr(torch, self.torch_dtype),
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                logger.info("Using 4-bit quantization")
            elif self.load_in_8bit:
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                logger.info("Using 8-bit quantization")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
                padding_side="left"
            )
            
            # Add pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load base model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                quantization_config=quantization_config,
                device_map=self.device,
                torch_dtype=getattr(torch, self.torch_dtype),
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # Load fine-tuned adapters if available
            if self.finetuned_model_path:
                logger.info(f"Loading fine-tuned adapters from: {self.finetuned_model_path}")
                try:
                    self.model = PeftModel.from_pretrained(
                        self.model, 
                        self.finetuned_model_path,
                        torch_dtype=getattr(torch, self.torch_dtype)
                    )
                    logger.info("Fine-tuned adapters loaded successfully")
                except Exception as e:
                    logger.warning(f"Could not load fine-tuned adapters: {e}")
                    logger.info("Continuing with base model")
            
            # Create text generation pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device_map=self.device,
                torch_dtype=getattr(torch, self.torch_dtype),
                trust_remote_code=True,
                return_full_text=False,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            logger.info("Legal Llama model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Generate response for given prompt"""
        try:
            # Prepare legal prompt format
            formatted_prompt = self._format_legal_prompt(prompt)
            
            # Generate response
            outputs = self.pipeline(
                formatted_prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.do_sample,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )
            
            # Extract generated text
            generated_text = outputs[0]['generated_text']
            
            # Apply stop sequences if provided
            if stop:
                for stop_seq in stop:
                    if stop_seq in generated_text:
                        generated_text = generated_text.split(stop_seq)[0]
            
            # Clean and format response
            response = self._clean_response(generated_text)
            
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error: Could not generate response - {str(e)}"
    
    def _format_legal_prompt(self, prompt: str) -> str:
        """Format prompt for legal domain"""
        # Legal-specific prompt template
        system_message = """You are a legal research assistant trained on legal documents and case law. 
Provide accurate, well-cited responses based on legal precedent and statutory authority. 
Always include relevant citations when making legal assertions."""
        
        # Use Llama 3.1 instruction format
        formatted_prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_message}<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        return formatted_prompt
    
    def _clean_response(self, response: str) -> str:
        """Clean and format model response"""
        # Remove special tokens
        response = response.replace("<|begin_of_text|>", "")
        response = response.replace("<|end_of_text|>", "")
        response = response.replace("<|eot_id|>", "")
        
        # Clean up whitespace
        response = response.strip()
        
        # Remove incomplete sentences at the end
        sentences = response.split('. ')
        if len(sentences) > 1 and not sentences[-1].endswith('.'):
            response = '. '.join(sentences[:-1]) + '.'
        
        return response
    
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        """Get parameters that identify this LLM for caching"""
        return {
            "model_name": self.model_name,
            "base_model_name": self.base_model_name,
            "finetuned_model_path": self.finetuned_model_path,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "top_p": self.top_p,
            "do_sample": self.do_sample,
        }


class LegalLlamaConfig:
    """Configuration helper for Legal Llama model"""
    
    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """Get default configuration for legal model"""
        return {
            "base_model_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "finetuned_model_path": "data/models/ledgar_finetuned",
            "temperature": 0.1,
            "max_new_tokens": 512,
            "top_p": 0.9,
            "do_sample": True,
            "load_in_4bit": True,
            "torch_dtype": "float16",
            "device": "auto"
        }
    
    @staticmethod
    def create_legal_llm(config_overrides: Optional[Dict[str, Any]] = None) -> LegalLlamaLLM:
        """Create configured Legal Llama LLM instance"""
        config = LegalLlamaConfig.get_default_config()
        if config_overrides:
            config.update(config_overrides)
        
        return LegalLlamaLLM(**config)


# Convenience function for quick model creation
def create_legal_llm(
    finetuned_model_path: Optional[str] = None,
    temperature: float = 0.1,
    max_new_tokens: int = 512,
    **kwargs
) -> LegalLlamaLLM:
    """
    Convenience function to create Legal Llama LLM
    
    Args:
        finetuned_model_path: Path to fine-tuned model adapters
        temperature: Sampling temperature
        max_new_tokens: Maximum tokens to generate
        **kwargs: Additional configuration parameters
    
    Returns:
        Configured LegalLlamaLLM instance
    """
    config = {
        "finetuned_model_path": finetuned_model_path,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        **kwargs
    }
    
    return LegalLlamaLLM(**config)
