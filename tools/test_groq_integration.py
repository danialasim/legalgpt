"""
Test script for Groq integration
Validates Groq API connection and functionality
"""

import os
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))

def test_groq_integration():
    """Test Groq API integration"""
    print("🧪 Testing Groq Integration...")
    print("=" * 50)
    
    try:
        from models.groq_integration import GroqLegalLLM, GroqConfig
        print("✅ Groq integration modules imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("💡 Install groq package: pip install groq")
        return False
    
    # Test API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not found in environment")
        print("💡 Set your API key: export GROQ_API_KEY='your_key_here'")
        return False
    
    print(f"✅ API key found: {api_key[:20]}...")
    
    try:
        # Initialize Groq LLM
        config = GroqConfig(api_key=api_key)
        groq_llm = GroqLegalLLM(config)
        print("✅ Groq LLM initialized successfully")
        
        # Test connection
        if groq_llm.test_connection():
            print("✅ Groq API connection successful")
        else:
            print("❌ Groq API connection failed")
            return False
        
        # Test simple query
        print("\n🔍 Testing simple legal query...")
        response = groq_llm.generate_response("What is negligence in tort law?")
        
        if response["status"] == "success":
            print("✅ Query successful")
            print(f"📊 Processing time: {response['processing_time']:.3f}s")
            print(f"🎯 Model used: {response['model']}")
            print(f"📝 Response length: {len(response['answer'])} chars")
            print("\n📋 Sample response:")
            print("-" * 30)
            print(response['answer'][:200] + "..." if len(response['answer']) > 200 else response['answer'])
        else:
            print(f"❌ Query failed: {response.get('error', 'Unknown error')}")
            return False
        
        print("\n✅ All Groq integration tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False

def test_vector_db_integration():
    """Test vector database integration"""
    print("\n🧪 Testing Vector Database Integration...")
    print("=" * 50)
    
    try:
        from models.vector_query import LegalVectorDB
        print("✅ Vector DB modules imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    try:
        # Initialize vector DB
        vector_db = LegalVectorDB()
        print("✅ Vector database initialized")
        
        # Get database stats
        stats = vector_db.get_database_stats()
        print(f"📊 Documents available: {stats['total_documents']}")
        print(f"📊 Document types: {', '.join(stats['document_types'])}")
        
        # Test search
        print("\n🔍 Testing vector search...")
        results = vector_db.search("negligence tort law", top_k=2)
        
        if results:
            print(f"✅ Search successful - found {len(results)} results")
            for i, result in enumerate(results):
                print(f"  Result {i+1}: Score {result['score']:.2f} - {result['metadata']['source']}")
        else:
            print("⚠️ No search results found")
        
        # Test context generation
        print("\n🔍 Testing context generation...")
        context = vector_db.get_context_for_query("What is negligence?")
        if context and "No relevant" not in context:
            print("✅ Context generation successful")
            print(f"📝 Context length: {len(context)} chars")
        else:
            print("⚠️ Context generation returned no results")
        
        print("\n✅ Vector database tests completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error during vector DB testing: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 LegalGPT Groq Integration Test Suite")
    print("=" * 60)
    
    # Load environment variables
    env_file = project_root / ".env.groq"
    if env_file.exists():
        print(f"📁 Loading environment from {env_file}")
        with open(env_file, 'r') as f:
            for line in f:
                if line.strip() and not line.startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value
        print("✅ Environment variables loaded")
    else:
        print("⚠️ .env.groq file not found - using system environment")
    
    # Run tests
    groq_success = test_groq_integration()
    vector_success = test_vector_db_integration()
    
    print("\n" + "=" * 60)
    print("📋 TEST SUMMARY")
    print("=" * 60)
    print(f"Groq Integration: {'✅ PASSED' if groq_success else '❌ FAILED'}")
    print(f"Vector Database: {'✅ PASSED' if vector_success else '❌ FAILED'}")
    
    if groq_success and vector_success:
        print("\n🎉 All tests passed! Your Groq integration is ready to use.")
        print("\n🚀 Next steps:")
        print("1. Run the Groq interface: python frontend/launch_groq_app.py")
        print("2. Or use the main interface: python frontend/launch_app.py")
    else:
        print("\n🔧 Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
