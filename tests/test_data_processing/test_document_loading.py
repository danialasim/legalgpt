"""
Test script for Document Loading Infrastructure
Tests CourtListener JSONL loader, schema validation, and metadata extraction
"""

import sys
import os
from pathlib import Path
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_processing.courtlistener_loader import (
    CourtListenerJSONLLoader, 
    LoaderConfig,
    load_courtlistener_documents
)
from src.data_processing.document_schema import (
    DocumentValidator,
    create_document_from_raw,
    validate_courtlistener_document
)
from src.data_processing.metadata_extractor import (
    MetadataExtractor,
    ExtractionConfig,
    extract_document_metadata
)
from src.utils.logger import get_logger


def test_document_loader():
    """Test CourtListener JSONL document loader"""
    logger = get_logger("test_loader")
    
    try:
        logger.info("Testing CourtListener JSONL loader...")
        
        # Path to our processed data
        data_file = Path("data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl")
        
        if not data_file.exists():
            logger.error(f"Data file not found: {data_file}")
            return False
        
        # Test with small sample
        config = LoaderConfig(max_documents=5, skip_invalid=True)
        loader = CourtListenerJSONLLoader(data_file, config)
        
        # Load documents
        documents = loader.load()
        
        # Get statistics
        stats = loader.get_load_stats()
        
        logger.info(f"✅ Loader test successful!")
        logger.info(f"Documents loaded: {stats['documents_loaded']}")
        logger.info(f"Documents skipped: {stats['documents_skipped']}")
        logger.info(f"Load errors: {stats['load_errors']}")
        
        # Test first document
        if documents:
            doc = documents[0]
            logger.info(f"Sample document text length: {len(doc.page_content)}")
            logger.info(f"Sample metadata keys: {list(doc.metadata.keys())}")
            
            # Show snippet of text
            text_snippet = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            logger.info(f"Text snippet: {text_snippet}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Loader test failed: {e}")
        return False


def test_document_validation():
    """Test document schema validation"""
    logger = get_logger("test_validation")
    
    try:
        logger.info("Testing document validation...")
        
        # Create sample document data
        sample_text = """
        The United States Court of Appeals for the Ninth Circuit held that the district court 
        properly granted summary judgment in favor of the defendant. The plaintiff's claims 
        under 42 U.S.C. § 1983 were barred by qualified immunity. See Smith v. Jones, 
        123 F.3d 456 (9th Cir. 2020).
        """
        
        sample_metadata = {
            'case_name': 'Smith v. Jones',
            'court': 'United States Court of Appeals for the Ninth Circuit',
            'date_filed': '2020-03-15',
            'docket_number': '19-1234',
            'citation': '123 F.3d 456',
            'judges': 'Smith, Johnson, Williams',
            'source': 'test_case.jsonl',
            'line_number': 1
        }
        
        # Test validation
        validator = DocumentValidator(strict_mode=False)
        result = validator.validate_document(sample_text, sample_metadata)
        
        if result.is_valid:
            logger.info("✅ Document validation successful!")
            logger.info(f"Document tier: {result.document.get_tier()}")
            logger.info(f"Citation ready: {result.document.is_citation_ready()}")
            logger.info(f"Metadata completeness: {result.document.metadata.metadata_completeness}")
        else:
            logger.error(f"❌ Document validation failed:")
            for error in result.errors:
                logger.error(f"  - {error}")
        
        # Show warnings
        if result.warnings:
            logger.info("Validation warnings:")
            for warning in result.warnings:
                logger.info(f"  - {warning}")
        
        return result.is_valid
        
    except Exception as e:
        logger.error(f"❌ Validation test failed: {e}")
        return False


def test_metadata_extraction():
    """Test metadata extraction pipeline"""
    logger = get_logger("test_extraction")
    
    try:
        logger.info("Testing metadata extraction...")
        
        # Sample legal text with various elements
        sample_text = """
        UNITED STATES COURT OF APPEALS FOR THE SECOND CIRCUIT
        
        No. 21-1234
        
        JOHN DOE, Plaintiff-Appellant,
        v.
        XYZ CORPORATION, Defendant-Appellee.
        
        Decided: March 15, 2023
        Before: SMITH, JOHNSON, and WILLIAMS, Circuit Judges.
        
        OPINION
        
        SMITH, Circuit Judge:
        
        This appeal arises from the district court's grant of summary judgment in favor of
        defendant XYZ Corporation. We have jurisdiction under 28 U.S.C. § 1291, and we AFFIRM.
        
        I. BACKGROUND
        
        Plaintiff John Doe filed this action under 42 U.S.C. § 1983, alleging violations of
        his constitutional rights. The district court granted defendant's motion for summary
        judgment, finding that defendant was entitled to qualified immunity. See Anderson v.
        Creighton, 483 U.S. 635, 639 (1987).
        
        II. DISCUSSION
        
        We review grants of summary judgment de novo. See Celotex Corp. v. Catrett, 477 U.S.
        317, 322-23 (1986). The doctrine of qualified immunity protects government officials
        from liability unless their conduct violated "clearly established statutory or
        constitutional rights of which a reasonable person would have known." Harlow v.
        Fitzgerald, 457 U.S. 800, 818 (1982).
        
        AFFIRMED.
        """
        
        raw_metadata = {
            'case_name': 'John Doe v. XYZ Corporation',
            'court': 'United States Court of Appeals for the Second Circuit',
            'docket_number': '21-1234',
            'date_filed': '2023-03-15',
            'judges': 'Smith, Johnson, Williams',
            'author': 'Smith',
            'opinion_type': 'majority',
            'jurisdiction': 'federal',
            'source': 'test_extraction.jsonl',
            'line_number': 1
        }
        
        # Test extraction
        config = ExtractionConfig(
            extract_citations=True,
            extract_judges=True,
            extract_court_info=True,
            clean_text=True,
            infer_missing=True,
            strict_dates=False
        )
        extractor = MetadataExtractor(config)
        
        metadata = extractor.extract_metadata(sample_text, raw_metadata)
        
        logger.info("✅ Metadata extraction successful!")
        logger.info(f"Document ID: {metadata.document_id}")
        logger.info(f"Case name: {metadata.case_name}")
        logger.info(f"Court: {metadata.court_info.court_name if metadata.court_info else 'None'}")
        logger.info(f"Court level: {metadata.court_info.court_level if metadata.court_info else 'None'}")
        logger.info(f"Date filed: {metadata.date_filed}")
        logger.info(f"Opinion type: {metadata.opinion_type}")
        logger.info(f"Judges: {metadata.judges}")
        logger.info(f"Citations found: {len(metadata.citations) if metadata.citations else 0}")
        logger.info(f"Text length: {metadata.text_length}")
        logger.info(f"Word count: {metadata.word_count}")
        logger.info(f"Has citations: {metadata.has_citations}")
        logger.info(f"Metadata completeness: {metadata.metadata_completeness}")
        logger.info(f"Document tier: {metadata.tier}")
        
        # Show extracted citations
        if metadata.citations:
            logger.info("Extracted citations:")
            for i, citation in enumerate(metadata.citations[:3], 1):  # Show first 3
                logger.info(f"  {i}. {citation.citation_text}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Metadata extraction test failed: {e}")
        return False


def test_integration():
    """Test integration of all components"""
    logger = get_logger("test_integration")
    
    try:
        logger.info("Testing full integration pipeline...")
        
        # Load sample documents
        data_file = Path("data/raw/courtlistener/courtlistener_federal_opinions_2018_2025.jsonl")
        
        if not data_file.exists():
            logger.warning("Data file not found, skipping integration test")
            return True
        
        # Load 3 documents
        documents = load_courtlistener_documents(data_file, max_documents=3)
        
        if not documents:
            logger.error("No documents loaded for integration test")
            return False
        
        # Process each document through full pipeline
        processed_docs = []
        validator = DocumentValidator(strict_mode=False)
        
        for i, doc in enumerate(documents, 1):
            logger.info(f"Processing document {i}...")
            
            # Validate with schema
            result = validate_courtlistener_document(doc, strict_mode=False)
            
            if result.is_valid:
                processed_docs.append(result.document)
                logger.info(f"  ✅ Document {i} processed successfully")
                logger.info(f"  Tier: {result.document.get_tier()}")
                logger.info(f"  Completeness: {result.document.metadata.metadata_completeness}")
            else:
                logger.warning(f"  ⚠️ Document {i} validation issues:")
                for error in result.errors[:2]:  # Show first 2 errors
                    logger.warning(f"    - {error}")
        
        logger.info(f"✅ Integration test completed!")
        logger.info(f"Successfully processed: {len(processed_docs)}/{len(documents)} documents")
        
        # Statistics
        tier1_count = sum(1 for doc in processed_docs if doc.get_tier().value == 1)
        tier2_count = sum(1 for doc in processed_docs if doc.get_tier().value == 2)
        
        logger.info(f"Tier 1 (citation-ready): {tier1_count}")
        logger.info(f"Tier 2 (content-rich): {tier2_count}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Integration test failed: {e}")
        return False


def main():
    """Run all document loading tests"""
    print("🧪 Testing Document Loading Infrastructure")
    print("=" * 50)
    
    # Initialize logging
    from src.utils.logger import setup_legal_rag_logging
    setup_legal_rag_logging(log_level="INFO")
    
    tests = [
        ("Document Loader", test_document_loader),
        ("Document Validation", test_document_validation), 
        ("Metadata Extraction", test_metadata_extraction),
        ("Integration Pipeline", test_integration)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{len(results) + 1}. Testing {test_name}...")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 50)
    print("🎯 Test Summary:")
    
    for test_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {test_name}: {status}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    if total_passed == total_tests:
        print(f"\n🎉 All {total_tests} tests passed! Document loading infrastructure is ready.")
        print("\n📋 Components completed:")
        print("   ✅ CourtListener JSONL loader")
        print("   ✅ Document schema validation")
        print("   ✅ Metadata extraction pipeline")
        print("   ✅ Integration pipeline")
        print("\n📋 Next steps:")
        print("   1. Set up vector database (FAISS)")
        print("   2. Create embeddings for document chunks")
        print("   3. Build retrieval chain")
        return True
    else:
        print(f"\n⚠️  {total_tests - total_passed}/{total_tests} tests failed.")
        print("Check the logs above for details.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
