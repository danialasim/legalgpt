"""
Advanced RAG (Retrieval-Augmented Generation) System for Legal Documents

This module provides sophisticated retrieval capabilities including:
- Hybrid retrieval (dense + sparse BM25)
- Tiered query routing
- Cross-encoder reranking
- Advanced metadata filtering
"""

from .hybrid_retriever import HybridRetriever, BM25Retriever
from .query_router import QueryRouter, QueryType
from .reranker import CrossEncoderReranker
from .metadata_filter import AdvancedMetadataFilter, DateRange, JurisdictionFilter
from .rag_pipeline import AdvancedRAGPipeline

__all__ = [
    'HybridRetriever',
    'BM25Retriever', 
    'QueryRouter',
    'QueryType',
    'CrossEncoderReranker',
    'AdvancedMetadataFilter',
    'DateRange',
    'JurisdictionFilter',
    'AdvancedRAGPipeline'
]
