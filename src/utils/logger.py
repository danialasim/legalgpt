"""
Centralized Logging Configuration for Legal RAG System
Provides structured logging for all components with legal-specific features
"""

import logging
import logging.handlers
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from enum import Enum


class LogLevel(Enum):
    """Supported log levels"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LegalRAGLogger:
    """
    Centralized logger for Legal RAG system with structured logging
    Supports file rotation, structured JSON logging, and legal-specific context
    """
    
    def __init__(
        self,
        name: str = "legal_rag",
        log_level: Union[str, LogLevel] = LogLevel.INFO,
        log_file: Optional[str] = None,
        log_dir: Optional[str] = None,
        enable_console: bool = True,
        enable_file: bool = True,
        enable_json: bool = False,
        max_file_size: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5
    ):
        """
        Initialize the Legal RAG logger
        
        Args:
            name: Logger name
            log_level: Logging level
            log_file: Specific log file path
            log_dir: Directory for log files
            enable_console: Enable console logging
            enable_file: Enable file logging
            enable_json: Enable JSON structured logging
            max_file_size: Maximum log file size before rotation
            backup_count: Number of backup files to keep
        """
        self.name = name
        self.log_level = log_level if isinstance(log_level, LogLevel) else LogLevel(log_level)
        self.enable_console = enable_console
        self.enable_file = enable_file
        self.enable_json = enable_json
        self.max_file_size = max_file_size
        self.backup_count = backup_count
        
        # Set up log directory and file paths
        self.log_dir = Path(log_dir) if log_dir else Path("monitoring/logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if log_file:
            self.log_file = Path(log_file)
        else:
            self.log_file = self.log_dir / f"{name}.log"
        
        self.json_log_file = self.log_dir / f"{name}_structured.json"
        
        # Create and configure logger
        self.logger = self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """Set up the logger with appropriate handlers and formatters"""
        logger = logging.getLogger(self.name)
        logger.setLevel(getattr(logging, self.log_level.value))
        
        # Clear existing handlers to avoid duplicates
        logger.handlers.clear()
        
        # Console handler
        if self.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, self.log_level.value))
            console_formatter = self._get_console_formatter()
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
        
        # File handler with rotation
        if self.enable_file:
            file_handler = logging.handlers.RotatingFileHandler(
                self.log_file,
                maxBytes=self.max_file_size,
                backupCount=self.backup_count,
                encoding='utf-8'
            )
            file_handler.setLevel(getattr(logging, self.log_level.value))
            file_formatter = self._get_file_formatter()
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        
        # JSON structured logging handler
        if self.enable_json:
            json_handler = logging.handlers.RotatingFileHandler(
                self.json_log_file,
                maxBytes=self.max_file_size,
                backupCount=self.backup_count,
                encoding='utf-8'
            )
            json_handler.setLevel(getattr(logging, self.log_level.value))
            json_formatter = JSONFormatter()
            json_handler.setFormatter(json_formatter)
            logger.addHandler(json_handler)
        
        return logger
    
    def _get_console_formatter(self) -> logging.Formatter:
        """Get formatter for console output"""
        format_string = (
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
        )
        return logging.Formatter(
            format_string,
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    def _get_file_formatter(self) -> logging.Formatter:
        """Get formatter for file output"""
        format_string = (
            "%(asctime)s | %(name)s | %(levelname)s | %(funcName)s:%(lineno)d | %(message)s"
        )
        return logging.Formatter(
            format_string,
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    def get_logger(self) -> logging.Logger:
        """Get the configured logger instance"""
        return self.logger
    
    # Convenience methods for different log levels
    def debug(self, message: str, **kwargs):
        """Log debug message with optional structured data"""
        self._log_with_context(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message with optional structured data"""
        self._log_with_context(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with optional structured data"""
        self._log_with_context(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with optional structured data"""
        self._log_with_context(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with optional structured data"""
        self._log_with_context(logging.CRITICAL, message, **kwargs)
    
    def _log_with_context(self, level: int, message: str, **kwargs):
        """Log message with additional context data"""
        if kwargs:
            context_str = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
            full_message = f"{message} | {context_str}"
        else:
            full_message = message
        
        self.logger.log(level, full_message)
    
    # Legal-specific logging methods
    def log_query(self, query: str, user_id: Optional[str] = None, session_id: Optional[str] = None):
        """Log user query with legal context"""
        self.info(
            "Legal query received",
            query_length=len(query),
            user_id=user_id,
            session_id=session_id,
            timestamp=datetime.now().isoformat()
        )
    
    def log_retrieval(
        self, 
        query: str, 
        num_results: int, 
        retrieval_time: float,
        tier: Optional[int] = None
    ):
        """Log retrieval operation"""
        self.info(
            "Document retrieval completed",
            query_length=len(query),
            num_results=num_results,
            retrieval_time=round(retrieval_time, 3),
            tier=tier
        )
    
    def log_generation(
        self, 
        prompt_length: int, 
        response_length: int, 
        generation_time: float,
        model_name: Optional[str] = None
    ):
        """Log response generation"""
        self.info(
            "Response generation completed",
            prompt_length=prompt_length,
            response_length=response_length,
            generation_time=round(generation_time, 3),
            model_name=model_name
        )
    
    def log_citation(self, num_citations: int, citation_sources: Optional[List[str]] = None):
        """Log citation information"""
        self.info(
            "Citations processed",
            num_citations=num_citations,
            has_sources=citation_sources is not None,
            source_count=len(citation_sources) if citation_sources else 0
        )
    
    def log_error_with_context(
        self, 
        error: Exception, 
        context: Optional[Dict[str, Any]] = None,
        user_query: Optional[str] = None
    ):
        """Log error with rich context for debugging"""
        error_context = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": datetime.now().isoformat()
        }
        
        if context:
            error_context.update(context)
        
        if user_query:
            error_context["user_query"] = user_query[:100] + "..." if len(user_query) > 100 else user_query
        
        self.error("System error occurred", **error_context)


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record):
        """Format log record as JSON"""
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry, ensure_ascii=False)


# Global logger instances
_loggers: Dict[str, LegalRAGLogger] = {}


def get_logger(
    name: str = "legal_rag",
    log_level: Union[str, LogLevel] = LogLevel.INFO,
    **kwargs
) -> LegalRAGLogger:
    """
    Get or create a logger instance
    
    Args:
        name: Logger name
        log_level: Logging level
        **kwargs: Additional logger configuration
        
    Returns:
        LegalRAGLogger instance
    """
    if name not in _loggers:
        _loggers[name] = LegalRAGLogger(
            name=name,
            log_level=log_level,
            **kwargs
        )
    
    return _loggers[name]


def setup_legal_rag_logging(
    log_level: Union[str, LogLevel] = LogLevel.INFO,
    log_dir: Optional[str] = None,
    enable_json: bool = True
) -> LegalRAGLogger:
    """
    Set up logging for the entire Legal RAG system
    
    Args:
        log_level: Global log level
        log_dir: Directory for log files
        enable_json: Enable structured JSON logging
        
    Returns:
        Main system logger
    """
    # Create main system logger
    main_logger = get_logger(
        name="legal_rag_system",
        log_level=log_level,
        log_dir=log_dir,
        enable_json=enable_json
    )
    
    # Create component-specific loggers
    component_loggers = [
        "legal_rag.data_processing",
        "legal_rag.vector_db",
        "legal_rag.retrieval",
        "legal_rag.generation",
        "legal_rag.api",
        "legal_rag.evaluation"
    ]
    
    for component in component_loggers:
        get_logger(
            name=component,
            log_level=log_level,
            log_dir=log_dir,
            enable_json=enable_json
        )
    
    main_logger.info("Legal RAG logging system initialized")
    return main_logger


# Convenience function for quick logger access
def log_info(message: str, logger_name: str = "legal_rag", **kwargs):
    """Quick info logging"""
    logger = get_logger(logger_name)
    logger.info(message, **kwargs)


def log_error(message: str, logger_name: str = "legal_rag", **kwargs):
    """Quick error logging"""
    logger = get_logger(logger_name)
    logger.error(message, **kwargs)


# Initialize default logger on import
default_logger = setup_legal_rag_logging()
