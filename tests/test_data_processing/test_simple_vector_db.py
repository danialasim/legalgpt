#!/usr/bin/env python3
"""
Alternative vector database implementation using simpler embeddings
"""

import sys
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib

sys.path.insert(0, str(Path(__file__).parent / "src"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleEmbeddings:
    """
    Simple embedding class using basic transformers
    """
    
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.dimension = 768  # DistilBERT dimension
        
        self._load_model()
    
    def _load_model(self):
        """Load tokenizer and model"""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            logger.info(f"Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            
            # Set to eval mode
            self.model.eval()
            
            logger.info(f"✅ {self.model_name} loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Encode texts to embeddings
        
        Args:
            texts: List of text strings
            normalize: Whether to normalize embeddings
            
        Returns:
            Numpy array of embeddings
        """
        import torch
        
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                inputs = self.tokenizer(
                    text, 
                    padding=True, 
                    truncation=True, 
                    max_length=512,
                    return_tensors="pt"
                )
                
                # Get embeddings
                outputs = self.model(**inputs)
                
                # Use mean pooling of last hidden state
                hidden_state = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                
                # Mean pooling
                masked_hidden = hidden_state * attention_mask.unsqueeze(-1)
                summed = torch.sum(masked_hidden, dim=1)
                counts = torch.sum(attention_mask, dim=1, keepdim=True)
                embedding = summed / counts
                
                embeddings.append(embedding.squeeze().numpy())
        
        embeddings = np.array(embeddings)
        
        # Normalize if requested
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return embeddings


class SimpleVectorStore:
    """
    Simple vector store using FAISS
    """
    
    def __init__(self, dimension: int):
        import faiss
        
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.metadata = {}
        self.id_counter = 0
        
        logger.info(f"Created vector store with dimension {dimension}")
    
    def add_documents(self, embeddings: np.ndarray, metadata_list: List[Dict[str, Any]]) -> List[int]:
        """Add documents to the store"""
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        
        # Generate IDs
        doc_ids = list(range(self.id_counter, self.id_counter + len(embeddings)))
        self.id_counter += len(embeddings)
        
        # Store metadata
        for doc_id, metadata in zip(doc_ids, metadata_list):
            self.metadata[doc_id] = metadata
        
        # Add to index
        self.index.add(embeddings)
        
        logger.info(f"Added {len(embeddings)} documents to vector store")
        return doc_ids
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # Valid index
                metadata = self.metadata.get(idx, {})
                result = {
                    "id": int(idx),
                    "score": float(score),
                    **metadata
                }
                results.append(result)
        
        return results


def test_simple_vector_db():
    """Test the simple vector database"""
    
    logger.info("🚀 Testing Simple Vector Database")
    
    try:
        # Test 1: Create embeddings
        embedder = SimpleEmbeddings()
        
        # Test texts
        documents = [
            {
                "text": "Supreme Court constitutional law privacy rights",
                "title": "Constitutional Privacy Case",
                "court": "supreme_court"
            },
            {
                "text": "Contract dispute breach of agreement",
                "title": "Contract Breach Case", 
                "court": "district_court"
            },
            {
                "text": "Trademark infringement intellectual property",
                "title": "Trademark Case",
                "court": "circuit_court"
            },
            {
                "text": "Fourth Amendment search and seizure",
                "title": "Search and Seizure Case",
                "court": "supreme_court"
            }
        ]
        
        texts = [doc["text"] for doc in documents]
        
        logger.info("Generating embeddings...")
        embeddings = embedder.encode(texts)
        logger.info(f"✅ Generated embeddings: {embeddings.shape}")
        
        # Test 2: Create vector store
        vector_store = SimpleVectorStore(embedder.dimension)
        
        # Add documents
        doc_ids = vector_store.add_documents(embeddings, documents)
        logger.info(f"✅ Added {len(doc_ids)} documents")
        
        # Test 3: Search
        queries = [
            "constitutional privacy law",
            "contract breach dispute",
            "Fourth Amendment rights"
        ]
        
        logger.info("\n🔍 Testing search functionality:")
        
        for i, query in enumerate(queries, 1):
            logger.info(f"\nQuery {i}: '{query}'")
            
            # Generate query embedding
            query_embedding = embedder.encode([query])[0]
            
            # Search
            results = vector_store.search(query_embedding, k=3)
            
            for j, result in enumerate(results, 1):
                logger.info(f"  Result {j}: {result['title']} (Score: {result['score']:.3f})")
        
        logger.info("\n🎉 Simple vector database test successful!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_simple_vector_db()
    sys.exit(0 if success else 1)
