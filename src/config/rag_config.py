"""
LegalRAG Configuration Management
Handles all configuration for the Legal RAG system including paths, models, and processing parameters.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import json


class LegalRAGConfig:
    """
    Configuration management for Legal RAG system
    Handles data processing, model configuration, and system parameters
    """
    
    def __init__(self, base_path: Optional[str] = None):
        # Base paths
        self.base_path = Path(base_path) if base_path else Path(__file__).parent.parent.parent
        self.data_dir = self.base_path / "data"
        self.raw_data_dir = self.data_dir / "raw"
        self.processed_data_dir = self.data_dir / "processed"
        
        # CourtListener data paths
        self.courtlistener_raw_path = self.raw_data_dir / "courtlistener" / "courtlistener_federal_opinions_2018_2025.jsonl"
        self.ledgar_raw_path = self.raw_data_dir / "ledgar" / "LEDGAR_2016-2019_clean.jsonl"
        
        # Processing configuration
        self.processing = ProcessingConfig()
        
        # Model configuration
        self.models = ModelConfig()
        
        # RAG configuration
        self.rag = RAGConfig()
        
        # Vector database configuration
        self.vector_db = VectorDBConfig()
        
    def enable_test_mode(self, limit: int = 100):
        """Enable test mode with document limit"""
        self.processing.test_mode = True
        self.processing.max_documents = limit
        
    def disable_test_mode(self):
        """Disable test mode to process all documents"""
        self.processing.test_mode = False
        self.processing.max_documents = None
        
    def get_input_path(self) -> str:
        """Get the input path for CourtListener data"""
        return str(self.courtlistener_raw_path)
        
    def get_output_path(self) -> str:
        """Get the output path for processed chunks"""
        return str(self.processed_data_dir / "chunks" / "processed_chunks.jsonl")
        
    def get_metadata_path(self) -> str:
        """Get the path for processing metadata"""
        return str(self.processed_data_dir / "metadata" / "processing_metadata.json")
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            "base_path": str(self.base_path),
            "data_paths": {
                "courtlistener_raw": str(self.courtlistener_raw_path),
                "ledgar_raw": str(self.ledgar_raw_path),
                "processed_output": self.get_output_path(),
                "metadata_output": self.get_metadata_path()
            },
            "processing": self.processing.to_dict(),
            "models": self.models.to_dict(),
            "rag": self.rag.to_dict(),
            "vector_db": self.vector_db.to_dict()
        }


class ProcessingConfig:
    """Configuration for document processing pipeline"""
    
    def __init__(self):
        # Processing mode
        self.test_mode = True
        self.max_documents = 100
        
        # Chunking parameters
        self.chunk_size = 800  # tokens
        self.chunk_overlap = 150  # tokens
        self.preserve_citations = True
        
        # Tiered processing
        self.enable_tiered_processing = True
        self.tier1_metadata_threshold = 0.8  # Complete metadata requirement
        
        # Quality filters
        self.min_text_length = 100  # characters
        self.max_text_length = 50000  # characters
        self.filter_corrupted = True
        
        # Output configuration
        self.processed_data_path = "data/processed/chunks"
        self.metadata_path = "data/processed/metadata"
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_mode": self.test_mode,
            "max_documents": self.max_documents,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "preserve_citations": self.preserve_citations,
            "enable_tiered_processing": self.enable_tiered_processing,
            "tier1_metadata_threshold": self.tier1_metadata_threshold,
            "min_text_length": self.min_text_length,
            "max_text_length": self.max_text_length,
            "filter_corrupted": self.filter_corrupted
        }


class ModelConfig:
    """Configuration for language models and embeddings"""
    
    def __init__(self):
        # Base LLM configuration
        self.base_model_name = "meta-llama/Llama-2-7b-chat-hf"
        self.finetuned_model_path = "data/models/ledgar_finetuned"
        
        # Embedding configuration
        self.embedding_model_name = "BAAI/bge-large-en-v1.5"
        self.embedding_dimension = 1024
        
        # Generation parameters
        self.max_new_tokens = 512
        self.temperature = 0.1
        self.top_p = 0.9
        self.do_sample = True
        
        # Hardware configuration
        self.device = "auto"  # auto-detect GPU/CPU
        self.torch_dtype = "float16"
        self.load_in_8bit = False
        self.load_in_4bit = True
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_model_name": self.base_model_name,
            "finetuned_model_path": self.finetuned_model_path,
            "embedding_model_name": self.embedding_model_name,
            "embedding_dimension": self.embedding_dimension,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "do_sample": self.do_sample,
            "device": self.device,
            "torch_dtype": self.torch_dtype,
            "load_in_8bit": self.load_in_8bit,
            "load_in_4bit": self.load_in_4bit
        }


class RAGConfig:
    """Configuration for RAG system parameters"""
    
    def __init__(self):
        # Retrieval parameters
        self.top_k_retrieval = 5
        self.similarity_threshold = 0.7
        self.enable_reranking = True
        self.reranker_top_k = 10
        
        # Context configuration
        self.max_context_length = 4000  # tokens
        self.context_overlap_strategy = "sliding_window"
        
        # Citation configuration
        self.include_citations = True
        self.citation_format = "legal_standard"
        self.max_citations_per_response = 5
        
        # Query processing
        self.enable_query_expansion = True
        self.legal_term_expansion = True
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_k_retrieval": self.top_k_retrieval,
            "similarity_threshold": self.similarity_threshold,
            "enable_reranking": self.enable_reranking,
            "reranker_top_k": self.reranker_top_k,
            "max_context_length": self.max_context_length,
            "context_overlap_strategy": self.context_overlap_strategy,
            "include_citations": self.include_citations,
            "citation_format": self.citation_format,
            "max_citations_per_response": self.max_citations_per_response,
            "enable_query_expansion": self.enable_query_expansion,
            "legal_term_expansion": self.legal_term_expansion
        }


class VectorDBConfig:
    """Configuration for vector database and indexing"""
    
    def __init__(self):
        # Database type and paths
        self.db_type = "faiss"  # faiss, chroma, pinecone
        self.index_path = "data/vector_db"
        self.tier1_index_name = "tier1_citations"
        self.tier2_index_name = "tier2_content"
        
        # Indexing parameters
        self.index_type = "IVF"  # IVF, HNSW
        self.nlist = 1024  # for IVF
        self.nprobe = 64   # for search
        
        # Metadata filtering
        self.enable_metadata_filtering = True
        self.filterable_fields = [
            "court", "date_filed", "jurisdiction", 
            "opinion_type", "case_name", "tier"
        ]
        
        # Performance optimization
        self.batch_size = 1000
        self.enable_gpu_index = False  # Enable if GPU available
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "db_type": self.db_type,
            "index_path": self.index_path,
            "tier1_index_name": self.tier1_index_name,
            "tier2_index_name": self.tier2_index_name,
            "index_type": self.index_type,
            "nlist": self.nlist,
            "nprobe": self.nprobe,
            "enable_metadata_filtering": self.enable_metadata_filtering,
            "filterable_fields": self.filterable_fields,
            "batch_size": self.batch_size,
            "enable_gpu_index": self.enable_gpu_index
        }


# Global configuration instance
config = LegalRAGConfig()
