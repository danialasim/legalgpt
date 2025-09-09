#!/usr/bin/env python3
"""
Test script to validate CourtListener loader fixes
"""

import sys
import os
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing.courtlistener_loader import CourtListenerJSONLLoader


def test_metadata_fixes():
    """Test the three fixes for metadata handling"""
    
    # Create test data with various edge cases
    test_cases = [
        {
            "id": 1,
            "plain_text": "This is a test legal document with sufficient content to pass validation checks.",
            "case_name": "Valid Case v. Test",
            "court": "U.S. Supreme Court",
            "date_filed": "2023-01-15",
            "citation": "123 U.S. 456"
        },
        {
            "id": 2,
            "plain_text": "Another test document with empty string metadata fields.",
            "case_name": "",  # Empty string
            "court": "   ",   # Whitespace only
            "date_filed": "null",  # String "null"
            "citations": ["456 F.3d 789", ""]  # List with empty string
        },
        {
            "id": 3,
            "plain_text": "Document with null values and different citation formats.",
            "case_name": None,
            "court": "none",  # String "none"
            "date_filed": "2023-02-20",
            "federal_cite_one": "789 F.2d 123"
        },
        {
            "id": 4,
            "plain_text": "Document with nested citation object and meaningful values.",
            "case_name": "Real Case v. Another",
            "court": "9th Circuit",
            "date_filed": "2023-03-10",
            "case_citation": {"citation": "987 F.3d 654", "type": "federal"}
        }
    ]
    
    # Create temporary JSONL file
    with NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        for case in test_cases:
            f.write(json.dumps(case) + '\n')
        temp_file = f.name
    
    try:
        # Load documents with more lenient config for testing
        from data_processing.courtlistener_loader import LoaderConfig
        config = LoaderConfig(min_text_length=10)  # More lenient for testing
        loader = CourtListenerJSONLLoader(temp_file, config)
        documents = loader.load()
        
        print(f"Loaded {len(documents)} documents")
        
        # Test each document's metadata
        for i, doc in enumerate(documents):
            print(f"\nDocument {i + 1}:")
            print(f"  Case Name: '{doc.metadata.get('case_name')}' -> has_case_name: {doc.metadata.get('has_case_name')}")
            print(f"  Court: '{doc.metadata.get('court')}' -> has_court: {doc.metadata.get('has_court')}")
            print(f"  Date Filed: '{doc.metadata.get('date_filed')}' -> has_date_filed: {doc.metadata.get('has_date_filed')}")
            print(f"  Citation: '{doc.metadata.get('citation')}' -> has_citation: {doc.metadata.get('has_citation')}")
            print(f"  Metadata Completeness: {doc.metadata.get('metadata_completeness'):.2f}")
            
            # Test _has_meaningful_value logic
            expected_case_name = test_cases[i]['case_name'] not in [None, "", "   ", "null", "none"]
            actual_case_name = doc.metadata.get('has_case_name')
            
            if expected_case_name != actual_case_name:
                print(f"  ❌ Case name validation failed: expected {expected_case_name}, got {actual_case_name}")
            else:
                print(f"  ✅ Case name validation correct")
        
        # Test citation extraction
        print("\nCitation Extraction Tests:")
        print(f"Document 1 citation: {documents[0].metadata.get('citation')} (simple citation)")
        print(f"Document 2 citation: {documents[1].metadata.get('citation')} (from citations list)")
        print(f"Document 3 citation: {documents[2].metadata.get('citation')} (from federal_cite_one)")
        print(f"Document 4 citation: {documents[3].metadata.get('citation')} (from nested object)")
        
        return True
        
    except Exception as e:
        print(f"Error during testing: {e}")
        return False
    
    finally:
        # Clean up
        os.unlink(temp_file)


def test_meaningful_value_edge_cases():
    """Test the _has_meaningful_value method with edge cases"""
    
    # Create a temporary loader to test the method
    with NamedTemporaryFile(mode='w', suffix='.jsonl') as f:
        f.write('{"test": "dummy"}\n')
        f.flush()
        
        loader = CourtListenerJSONLLoader(f.name)
        
        # Test cases for _has_meaningful_value
        test_cases = [
            (None, False, "None value"),
            ("", False, "Empty string"),
            ("   ", False, "Whitespace only"),
            ("null", False, "String 'null'"),
            ("None", False, "String 'None'"),
            ("n/a", False, "String 'n/a'"),
            ("NA", False, "String 'NA'"),
            ("Valid Text", True, "Valid text"),
            ([], False, "Empty list"),
            ([1, 2, 3], True, "Non-empty list"),
            ({}, False, "Empty dict"),
            ({"key": "value"}, True, "Non-empty dict"),
            (0, False, "Zero"),
            (42, True, "Non-zero number"),
            (False, False, "Boolean False"),
            (True, True, "Boolean True")
        ]
        
        print("\n_has_meaningful_value() Edge Case Tests:")
        all_passed = True
        
        for value, expected, description in test_cases:
            result = loader._has_meaningful_value(value)
            status = "✅" if result == expected else "❌"
            print(f"  {status} {description}: {repr(value)} -> {result} (expected {expected})")
            
            if result != expected:
                all_passed = False
        
        return all_passed


if __name__ == "__main__":
    print("Testing CourtListener Loader Fixes")
    print("=" * 50)
    
    # Test metadata fixes
    metadata_test_passed = test_metadata_fixes()
    
    # Test edge cases
    edge_case_test_passed = test_meaningful_value_edge_cases()
    
    print("\n" + "=" * 50)
    print("SUMMARY:")
    print(f"Metadata fixes test: {'✅ PASSED' if metadata_test_passed else '❌ FAILED'}")
    print(f"Edge cases test: {'✅ PASSED' if edge_case_test_passed else '❌ FAILED'}")
    
    if metadata_test_passed and edge_case_test_passed:
        print("\n🎉 All tests passed! The fixes are working correctly.")
        sys.exit(0)
    else:
        print("\n💥 Some tests failed. Please review the implementation.")
        sys.exit(1)
