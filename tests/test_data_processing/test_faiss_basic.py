#!/usr/bin/env python3
"""
Simple FAISS test to debug segmentation fault
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("Testing basic imports...")

try:
    import numpy as np
    print("✅ NumPy imported successfully")
except Exception as e:
    print(f"❌ NumPy import failed: {e}")
    sys.exit(1)

try:
    import faiss
    print("✅ FAISS imported successfully")
except Exception as e:
    print(f"❌ FAISS import failed: {e}")
    sys.exit(1)

try:
    print("Testing basic FAISS index creation...")
    index = faiss.IndexFlatIP(128)
    print(f"✅ Created basic FAISS index with dimension 128")
except Exception as e:
    print(f"❌ FAISS index creation failed: {e}")
    sys.exit(1)

try:
    print("Testing FAISS with dummy data...")
    # Create some dummy vectors
    vectors = np.random.rand(5, 128).astype(np.float32)
    print(f"Created dummy vectors: {vectors.shape}")
    
    # Add to index
    index.add(vectors)
    print(f"✅ Added vectors to index: {index.ntotal} vectors")
    
    # Search
    query = np.random.rand(1, 128).astype(np.float32)
    scores, indices = index.search(query, 3)
    print(f"✅ Search completed: found {len(indices[0])} results")
    
except Exception as e:
    print(f"❌ FAISS operations failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("Testing sentence transformers...")
    from sentence_transformers import SentenceTransformer
    print("✅ SentenceTransformer imported successfully")
    
    # Don't load model yet to avoid segfault
    print("✅ Basic imports successful")
    
except Exception as e:
    print(f"❌ SentenceTransformer import failed: {e}")
    sys.exit(1)

print("\n🎉 All basic tests passed!")
