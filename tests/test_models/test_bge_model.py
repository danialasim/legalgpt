#!/usr/bin/env python3
"""
Test BGE model loading to debug segmentation fault
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("Testing BGE model loading...")

try:
    from sentence_transformers import SentenceTransformer
    print("✅ SentenceTransformer imported")
    
    print("Loading BGE model (this may take a moment)...")
    # Try a smaller model first
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    print("✅ BGE small model loaded successfully")
    
    # Test encoding
    print("Testing text encoding...")
    texts = ["This is a test sentence", "Another test sentence"]
    embeddings = model.encode(texts)
    print(f"✅ Encoded {len(texts)} texts to embeddings shape {embeddings.shape}")
    
except Exception as e:
    print(f"❌ BGE model test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n🎉 BGE model test passed!")
