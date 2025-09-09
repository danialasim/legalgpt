"""
Custom CourtListener JSONL Document Loader for LangChain
Handles loading and parsing of CourtListener legal document data
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Iterator, Union
from langchain.schema import Document
from langchain.document_loaders.base import BaseLoader
from dataclasses import dataclass, field
from datetime import datetime, date

# Import schema classes for structured metadata
try:
    from .document_schema import CourtInfo, LegalCitation, CourtLevel, DocumentTier
except ImportError:
    # Try absolute import as fallback
    try:
        from data_processing.document_schema import CourtInfo, LegalCitation, CourtLevel, DocumentTier
    except ImportError:
        # Final fallback for when schema is not available
        CourtInfo = None
        LegalCitation = None
        CourtLevel = None
        DocumentTier = None

logger = logging.getLogger(__name__)


@dataclass
class LoaderConfig:
    """Configuration for CourtListener document loader"""
    max_documents: Optional[int] = None
    skip_invalid: bool = True
    preserve_metadata: bool = True
    min_text_length: int = 100
    max_text_length: int = 100000
    encoding: str = 'utf-8'
    chunk_size: int = 1000  # For memory-efficient loading


class CourtListenerJSONLLoader(BaseLoader):
    """
    Custom LangChain document loader for CourtListener JSONL files
    
    Loads legal documents from JSONL format with proper metadata extraction
    and validation for RAG system integration
    """
    
    def __init__(
        self,
        file_path: Union[str, Path],
        config: Optional[LoaderConfig] = None,
        text_fields: Optional[List[str]] = None,
        metadata_fields: Optional[List[str]] = None
    ):
        """
        Initialize CourtListener JSONL loader
        
        Args:
            file_path: Path to JSONL file
            config: Loader configuration
            text_fields: Fields to extract text content from (in priority order)
            metadata_fields: Fields to extract as metadata
        """
        self.file_path = Path(file_path)
        self.config = config or LoaderConfig()
        
        # Default text fields in priority order - using actual CourtListener structure
        self.text_fields = text_fields or [
            'plain_text', 'html_with_citations', 'html_content', 'text', 'content'
        ]
        
        # Updated metadata field mapping for actual CourtListener structure
        # Most metadata is in cluster_details nested object
        self.cluster_metadata_fields = [
            'case_name', 'case_name_short', 'case_name_full', 'court', 'court_name',
            'date_filed', 'date_created', 'date_modified', 'judges', 'citations',
            'docket_id', 'docket', 'precedential_status', 'source', 'slug',
            'citation_count', 'opinion_type', 'nature_of_suit', 'posture', 
            'procedural_history', 'disposition', 'summary', 'syllabus'
        ]
        
        # Top-level metadata fields  
        self.top_level_fields = [
            'id', 'type', 'author_str', 'cluster'
        ]
        
        self.documents_loaded = 0
        self.documents_skipped = 0
        self.load_errors = 0
        
        # Validate file exists
        if not self.file_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.file_path}")
    
    def load(self) -> List[Document]:
        """
        Load all documents from the JSONL file
        
        Returns:
            List of LangChain Document objects
        """
        documents = []
        
        logger.info(f"Loading CourtListener documents from: {self.file_path}")
        logger.info(f"Max documents: {self.config.max_documents or 'unlimited'}")
        
        try:
            for document in self.lazy_load():
                documents.append(document)
                
                # Check document limit
                if (self.config.max_documents and 
                    len(documents) >= self.config.max_documents):
                    break
        
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise
        
        logger.info(f"Loaded {len(documents)} documents successfully")
        logger.info(f"Skipped {self.documents_skipped} invalid documents")
        logger.info(f"Load errors: {self.load_errors}")
        
        return documents
    
    def lazy_load(self) -> Iterator[Document]:
        """
        Lazy load documents one by one (memory efficient)
        
        Yields:
            LangChain Document objects
        """
        with open(self.file_path, 'r', encoding=self.config.encoding) as file:
            for line_num, line in enumerate(file, 1):
                try:
                    # Skip empty lines
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Enhanced JSON parsing with validation
                    data = self._parse_json_line(line, line_num)
                    if not data:
                        self.documents_skipped += 1
                        continue
                    
                    # Convert to LangChain Document
                    document = self._parse_document(data, line_num)
                    
                    if document:
                        self.documents_loaded += 1
                        yield document
                    else:
                        self.documents_skipped += 1
                        
                except json.JSONDecodeError as e:
                    self.load_errors += 1
                    error_msg = f"Invalid JSON on line {line_num}: {e}"
                    logger.warning(error_msg)
                    
                    if not self.config.skip_invalid:
                        raise ValueError(error_msg)
                        
                except Exception as e:
                    self.load_errors += 1
                    error_msg = f"Error processing line {line_num}: {e}"
                    logger.warning(error_msg)
                    
                    if not self.config.skip_invalid:
                        raise
    
    def _parse_json_line(self, line: str, line_num: int) -> Optional[Dict[str, Any]]:
        """
        Enhanced JSON parsing with error recovery
        
        Args:
            line: Raw JSON line
            line_num: Line number for error reporting
            
        Returns:
            Parsed JSON data or None if invalid
        """
        try:
            # First attempt: standard JSON parsing
            return json.loads(line)
        except json.JSONDecodeError as e:
            # Second attempt: try to fix common issues
            try:
                # Check for multiple JSON objects on one line (common corruption)
                if line.count('{"id":') > 1:
                    # Split on the second occurrence of {"id": pattern
                    parts = line.split('{"id":')
                    if len(parts) >= 2:
                        # Try to reconstruct the first complete JSON object
                        first_part = '{"id":' + parts[1]
                        
                        # Find where the first object should end by finding the next {"id": position
                        # Look for the position where the corruption occurs
                        corruption_patterns = ['{"id":', '"https://www.courtlistener.com/api/rest/v4{"id":']
                        
                        # Find the corruption point in the original line
                        corruption_pos = -1
                        for pattern in corruption_patterns:
                            pos = line.find(pattern, 50)  # Skip the first {"id":
                            if pos > 0:
                                corruption_pos = pos
                                break
                        
                        if corruption_pos > 0:
                            # Extract just the first JSON object
                            first_json = line[:corruption_pos]
                            
                            # Try to fix missing quotes at the end
                            if not first_json.endswith('"'):
                                # Find the last field that needs closing
                                if '"cluster": "' in first_json and not first_json.rstrip().endswith('"'):
                                    first_json = first_json.rstrip() + '"'
                            
                            # Ensure it ends with }
                            if not first_json.rstrip().endswith('}'):
                                first_json = first_json.rstrip() + '}'
                            
                            return json.loads(first_json)
                
                # Handle missing quotes in URL fields
                if '"https://www.courtlistener.com/api/rest/v4{' in line:
                    # Fix missing quote before the next JSON object
                    fixed_line = line.replace('"https://www.courtlistener.com/api/rest/v4{', '"https://www.courtlistener.com/api/rest/v4/clusters/UNKNOWN/"}')
                    # Remove the trailing corrupted part
                    if '{"id":' in fixed_line[100:]:  # Look for second JSON object
                        end_pos = fixed_line.find('{"id":', 100)
                        fixed_line = fixed_line[:end_pos].rstrip()
                        if not fixed_line.endswith('}'):
                            fixed_line += '}'
                    return json.loads(fixed_line)
                
                # Third attempt: try to fix truncated JSON by removing incomplete parts
                if line.endswith(',') or line.endswith('{') or line.endswith('['):
                    logger.warning(f"Line {line_num}: Appears to be truncated JSON, skipping")
                    return None
                
                # Fourth attempt: check for missing closing braces
                open_braces = line.count('{')
                close_braces = line.count('}')
                if open_braces > close_braces:
                    # Try adding missing closing braces
                    missing_braces = open_braces - close_braces
                    fixed_line = line + '}' * missing_braces
                    return json.loads(fixed_line)
                
            except (json.JSONDecodeError, ValueError):
                pass
            
            # If all recovery attempts fail, log and return None
            logger.warning(f"Line {line_num}: Unable to parse JSON after recovery attempts: {str(e)[:100]}")
            return None
    
    def _parse_document(self, data: Dict[str, Any], line_num: int) -> Optional[Document]:
        """
        Parse raw JSON data into LangChain Document
        
        Args:
            data: Raw JSON data
            line_num: Line number for tracking
            
        Returns:
            LangChain Document or None if invalid
        """
        try:
            # Extract text content
            text_content = self._extract_text_content(data)
            
            if not text_content:
                logger.debug(f"No text content found in line {line_num}")
                return None
            
            # Validate text length
            if len(text_content) < self.config.min_text_length:
                logger.debug(f"Text too short in line {line_num}: {len(text_content)} chars")
                return None
            
            if len(text_content) > self.config.max_text_length:
                logger.debug(f"Text too long in line {line_num}: {len(text_content)} chars")
                text_content = text_content[:self.config.max_text_length]
            
            # Extract metadata
            metadata = self._extract_metadata(data, line_num)
            
            # Create LangChain Document
            document = Document(
                page_content=text_content,
                metadata=metadata
            )
            
            return document
            
        except Exception as e:
            logger.error(f"Error parsing document on line {line_num}: {e}")
            return None
    
    def _extract_text_content(self, data: Dict[str, Any]) -> Optional[str]:
        """
        Extract text content from JSON data using priority fields
        
        Args:
            data: Raw JSON data
            
        Returns:
            Extracted text content or None
        """
        for field in self.text_fields:
            if field in data and data[field]:
                content = str(data[field]).strip()
                if content and len(content) > 10:  # Minimum content check
                    return self._clean_text(content)
        
        return None
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text content
        
        Args:
            text: Raw text content
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Remove HTML tags if present
        import re
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize quotes and special characters
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        text = text.replace('…', '...')
        
        # Remove control characters
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        
        return text.strip()
    
    def _has_meaningful_value(self, value: Any) -> bool:
        """
        Check if a value is meaningful (not None, empty string, or whitespace)
        
        Args:
            value: Value to check
            
        Returns:
            True if value is meaningful, False otherwise
        """
        if value is None:
            return False
        
        if isinstance(value, str):
            # Check for empty string, whitespace, or common null representations
            cleaned = value.strip().lower()
            if not cleaned or cleaned in ['none', 'null', 'n/a', 'na', '']:
                return False
            return True
        
        if isinstance(value, (list, dict)):
            # Check if collection is empty
            return bool(value)
        
        # For other types (numbers, bools), check truthiness
        return bool(value)
    
    def _normalize_field_value(self, value: Any) -> str:
        """
        Normalize field values for consistent storage
        
        Args:
            value: Field value to normalize
            
        Returns:
            Normalized string value
        """
        if isinstance(value, (dict, list)):
            # Store complex types as JSON strings for now
            return json.dumps(value)
        else:
            return str(value).strip() if value else ""
    
    def _create_court_info(self, data: Dict[str, Any], cluster_details: Dict[str, Any]) -> Optional[Any]:
        """
        Create structured CourtInfo object for schema compatibility
        
        Args:
            data: Top-level data
            cluster_details: Cluster details object
            
        Returns:
            CourtInfo object or None if schema not available
        """
        if not CourtInfo:
            return None
        
        # Extract court information
        court_name = None
        jurisdiction = None
        court_level = CourtLevel.UNKNOWN if CourtLevel else "unknown"
        
        # Check for direct court info in cluster_details
        if cluster_details.get('court'):
            court_name = cluster_details['court']
        
        # Infer court information from available data
        if not court_name:
            # Look for court info in precedential status or source
            precedential_status = cluster_details.get('precedential_status', '')
            if precedential_status == 'Published':
                # This suggests federal court
                court_name = "Federal Court"
                jurisdiction = "Federal"
                court_level = CourtLevel.SUPREME if CourtLevel else "supreme"  # Assume Supreme Court for published opinions
        
        # Try to determine court level from case patterns
        case_name = cluster_details.get('case_name', '')
        if 'v.' in case_name:
            if 'Department of' in case_name or 'United States' in case_name:
                court_level = CourtLevel.SUPREME if CourtLevel else "supreme"
                jurisdiction = "Federal"
                if not court_name:
                    court_name = "U.S. Supreme Court"
        
        if court_name or jurisdiction:
            try:
                return CourtInfo(
                    court_name=court_name,
                    jurisdiction=jurisdiction, 
                    court_level=court_level,
                    court_id=str(cluster_details.get('id', '')) if cluster_details.get('id') else None
                )
            except Exception as e:
                logger.warning(f"Failed to create CourtInfo: {e}")
                return None
        
        return None
    
    def _create_citation_objects(self, cluster_details: Dict[str, Any]) -> Optional[List[Any]]:
        """
        Create structured LegalCitation objects for schema compatibility
        
        Args:
            cluster_details: Cluster details object
            
        Returns:
            List of LegalCitation objects or None
        """
        if not LegalCitation:
            return None
        
        citations_raw = cluster_details.get('citations')
        if not citations_raw:
            return None
        
        try:
            # Parse citations list
            if isinstance(citations_raw, str):
                citations_data = json.loads(citations_raw)
            elif isinstance(citations_raw, list):
                citations_data = citations_raw
            else:
                return None
            
            # Create LegalCitation objects
            citation_objects = []
            for citation in citations_data:
                if isinstance(citation, dict):
                    volume = str(citation.get('volume', ''))
                    reporter = citation.get('reporter', '')
                    page = str(citation.get('page', ''))
                    
                    if volume and reporter and page:
                        citation_text = f"{volume} {reporter} {page}"
                        
                        try:
                            citation_obj = LegalCitation(
                                citation_text=citation_text,
                                volume=volume,
                                reporter=reporter,
                                page=page,
                                year=None  # Year not available in this format
                            )
                            citation_objects.append(citation_obj)
                        except Exception:
                            # If LegalCitation creation fails, skip this citation
                            continue
            
            return citation_objects if citation_objects else None
            
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
    
    def _create_date_object(self, date_string: Any) -> Optional[date]:
        """
        Create date object from string for schema compatibility
        
        Args:
            date_string: Date string or object
            
        Returns:
            date object or None
        """
        if not date_string:
            return None
        
        try:
            if isinstance(date_string, date):
                return date_string
            elif isinstance(date_string, str):
                # Handle ISO format dates
                if 'T' in date_string:
                    # Full datetime string
                    return datetime.fromisoformat(date_string.split('T')[0]).date()
                else:
                    # Date-only string
                    return datetime.fromisoformat(date_string).date()
        except (ValueError, TypeError):
            return None
        
        return None
    
    def _create_document_id(self, data: Dict[str, Any], line_num: int) -> str:
        """
        Create proper document ID for schema compatibility
        
        Args:
            data: Raw JSON data
            line_num: Line number
            
        Returns:
            Document ID string
        """
        # Try to use actual document ID from data
        doc_id = data.get('id')
        if doc_id:
            return str(doc_id)
        
        # Fallback to cluster ID
        cluster_details = data.get('cluster_details', {})
        cluster_id = cluster_details.get('id')
        if cluster_id:
            return f"cluster_{cluster_id}"
        
        # Final fallback to line number
        return f"line_{line_num}"
    
    def _normalize_metadata_for_schema(self, metadata: Dict[str, Any], cluster_details: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize metadata fields for schema compatibility
        
        Args:
            metadata: Existing metadata dictionary
            cluster_details: Cluster details object
            
        Returns:
            Normalized metadata dictionary
        """
        # Prefer full case name over short name
        if not metadata.get('case_name') and cluster_details.get('case_name'):
            metadata['case_name'] = cluster_details['case_name']
        elif not metadata.get('case_name') and cluster_details.get('case_name_short'):
            metadata['case_name'] = cluster_details['case_name_short']
        
        # Normalize docket information
        if not metadata.get('docket_number'):
            docket_id = cluster_details.get('docket_id')
            if docket_id:
                metadata['docket_number'] = str(docket_id)
        
        # Ensure judges is a list for schema compatibility
        judges = cluster_details.get('judges')
        if judges and isinstance(judges, str):
            # Split comma-separated judges
            metadata['judges'] = [judge.strip() for judge in judges.split(',') if judge.strip()]
        elif judges:
            metadata['judges'] = judges
        
        return metadata
    
    def _infer_court_info(self, data: Dict[str, Any], cluster_details: Dict[str, Any]) -> Optional[str]:
        """
        Legacy method - now superseded by _create_court_info
        Kept for backward compatibility
        
        Args:
            data: Top-level data
            cluster_details: Cluster details object
            
        Returns:
            Court information string or None
        """
        court_info = self._create_court_info(data, cluster_details)
        return court_info.court_name if court_info else None
    
    def _extract_courtlistener_citations(self, cluster_details: Dict[str, Any]) -> Optional[str]:
        """
        Legacy method - now superseded by _create_citation_objects
        Kept for backward compatibility
        
        Args:
            cluster_details: Cluster details object
            
        Returns:
            Formatted citation string or None
        """
        citation_objects = self._create_citation_objects(cluster_details)
        if citation_objects:
            return '; '.join(citation.citation_text for citation in citation_objects)
        return None
    
    def _normalize_key_fields(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Legacy method - now superseded by _normalize_metadata_for_schema
        Kept for backward compatibility
        
        Args:
            metadata: Raw metadata dictionary
            
        Returns:
            Normalized metadata dictionary
        """
        # This is now handled by _normalize_metadata_for_schema
        return metadata
    
    def _classify_document_tier(self, metadata: Dict[str, Any], text: str) -> int:
        """
        Legacy method - tier classification now done in _extract_metadata
        Kept for backward compatibility
        
        Args:
            metadata: Document metadata
            text: Document text content
            
        Returns:
            Tier classification (1 or 2)
        """
        # Use the new schema-compatible tier classification
        if metadata.get('metadata_completeness', 0) >= 0.6 and metadata.get('citations'):
            return 1
        return 2
    
    def _extract_citation_fields(self, data: Dict[str, Any]) -> Optional[str]:
        """
        Legacy citation extraction method - kept for compatibility
        
        Args:
            data: Raw JSON data
            
        Returns:
            Citation string or None
        """
        # This method is now superseded by _extract_courtlistener_citations
        # but kept for backward compatibility
        cluster_details = data.get('cluster_details', {})
        return self._extract_courtlistener_citations(cluster_details)
    
    def _extract_metadata(self, data: Dict[str, Any], line_num: int) -> Dict[str, Any]:
        """
        Extract metadata from CourtListener JSON data with structured objects for schema compatibility
        
        Args:
            data: Raw JSON data with CourtListener structure
            line_num: Line number for source tracking
            
        Returns:
            Metadata dictionary with structured objects compatible with document schema
        """
        metadata = {}
        
        # Extract top-level fields
        for field in self.top_level_fields:
            if field in data and self._has_meaningful_value(data[field]):
                metadata[field] = self._normalize_field_value(data[field])
        
        # Extract cluster_details fields (where most metadata lives)
        cluster_details = data.get('cluster_details', {})
        if isinstance(cluster_details, dict):
            for field in self.cluster_metadata_fields:
                if field in cluster_details and self._has_meaningful_value(cluster_details[field]):
                    metadata[field] = self._normalize_field_value(cluster_details[field])
        
        # Create structured objects for schema compatibility
        
        # 1. Create CourtInfo object
        court_info = self._create_court_info(data, cluster_details)
        if court_info:
            metadata['court_info'] = court_info
        
        # 2. Create LegalCitation objects
        citations = self._create_citation_objects(cluster_details)
        if citations:
            metadata['citations'] = citations
        
        # 3. Create date objects
        date_filed = self._create_date_object(cluster_details.get('date_filed'))
        if date_filed:
            metadata['date_filed'] = date_filed
        
        # 4. Create proper document_id
        metadata['document_id'] = self._create_document_id(data, line_num)
        
        # 5. Normalize key fields for schema compatibility
        metadata = self._normalize_metadata_for_schema(metadata, cluster_details)
        
        # Add loader-specific metadata
        metadata.update({
            'source': str(self.file_path),
            'source_type': 'courtlistener_jsonl',
            'line_number': line_num,
            'loaded_at': datetime.now(),  # Use datetime object, not ISO string
            'loader_version': '2.1'  # Updated version for schema compatibility
        })
        
        # Add boolean flags for backwards compatibility
        metadata['has_case_name'] = self._has_meaningful_value(metadata.get('case_name'))
        metadata['has_court'] = court_info is not None
        metadata['has_date_filed'] = date_filed is not None
        metadata['has_citation'] = bool(citations)
        metadata['has_judges'] = self._has_meaningful_value(metadata.get('judges'))
        metadata['has_docket'] = self._has_meaningful_value(metadata.get('docket_number'))
        
        # Schema-compatible completeness calculation
        # This now matches the schema's expectations exactly
        required_fields = ['case_name', 'court_info', 'date_filed', 'citations']
        completeness = sum(1 for field in required_fields 
                          if metadata.get(field) is not None)
        metadata['metadata_completeness'] = completeness / len(required_fields)
        
        # Schema-compatible tier classification  
        if metadata['metadata_completeness'] >= 0.6 and metadata.get('citations'):
            metadata['tier'] = 1 if DocumentTier else 1  # Use enum if available
        else:
            metadata['tier'] = 2 if DocumentTier else 2
        
        metadata['is_citation_ready'] = metadata['tier'] == 1
        
        return metadata
    
    def get_load_stats(self) -> Dict[str, Any]:
        """
        Get loading statistics
        
        Returns:
            Statistics dictionary
        """
        return {
            'documents_loaded': self.documents_loaded,
            'documents_skipped': self.documents_skipped,
            'load_errors': self.load_errors,
            'file_path': str(self.file_path),
            'config': self.config.__dict__
        }


def load_courtlistener_documents(
    file_path: Union[str, Path],
    max_documents: Optional[int] = None,
    skip_invalid: bool = True,
    **kwargs
) -> List[Document]:
    """
    Convenience function to load CourtListener documents
    
    Args:
        file_path: Path to JSONL file
        max_documents: Maximum number of documents to load
        skip_invalid: Whether to skip invalid documents
        **kwargs: Additional loader configuration
        
    Returns:
        List of LangChain Document objects
    """
    config = LoaderConfig(
        max_documents=max_documents,
        skip_invalid=skip_invalid,
        **kwargs
    )
    
    loader = CourtListenerJSONLLoader(file_path, config)
    documents = loader.load()
    
    return documents


def create_sample_loader(
    file_path: Union[str, Path],
    sample_size: int = 10
) -> CourtListenerJSONLLoader:
    """
    Create a loader configured for sampling documents
    
    Args:
        file_path: Path to JSONL file
        sample_size: Number of documents to sample
        
    Returns:
        Configured CourtListenerJSONLLoader
    """
    config = LoaderConfig(
        max_documents=sample_size,
        skip_invalid=True,
        min_text_length=50,  # More lenient for sampling
        preserve_metadata=True
    )
    
    return CourtListenerJSONLLoader(file_path, config)
