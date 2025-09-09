#!/usr/bin/env python3
"""
Error Handling and Fallback Mechanisms for Legal RAG System

Comprehensive error handling with intelligent fallback strategies:
- Cascading error recovery
- Component-specific fallbacks
- Graceful degradation
- Error classification and routing
"""

import logging
import asyncio
import time
import traceback
from typing import Dict, List, Optional, Any, Tuple, Union, Callable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import json
import sys
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

class ErrorSeverity(Enum):
    """Error severity levels."""
    CRITICAL = "critical"      # System-breaking errors
    HIGH = "high"             # Major functionality affected
    MEDIUM = "medium"         # Some functionality affected
    LOW = "low"              # Minor issues
    WARNING = "warning"       # Potential issues

class ErrorCategory(Enum):
    """Error categories for classification."""
    RETRIEVAL_ERROR = "retrieval_error"
    GENERATION_ERROR = "generation_error"
    SAFETY_ERROR = "safety_error"
    VALIDATION_ERROR = "validation_error"
    TIMEOUT_ERROR = "timeout_error"
    RESOURCE_ERROR = "resource_error"
    CONFIGURATION_ERROR = "configuration_error"
    NETWORK_ERROR = "network_error"
    DATA_ERROR = "data_error"
    UNKNOWN_ERROR = "unknown_error"

class FallbackStrategy(Enum):
    """Fallback strategy types."""
    RETRY = "retry"                    # Retry with same parameters
    RETRY_MODIFIED = "retry_modified"  # Retry with modified parameters
    ALTERNATIVE_METHOD = "alternative_method"  # Use alternative method
    SIMPLIFIED_RESPONSE = "simplified_response"  # Return simplified response
    CACHED_RESPONSE = "cached_response"  # Use cached response if available
    TEMPLATE_RESPONSE = "template_response"  # Use template response
    GRACEFUL_FAILURE = "graceful_failure"  # Fail gracefully with explanation

class ComponentStatus(Enum):
    """Component operational status."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILING = "failing"
    UNAVAILABLE = "unavailable"
    RECOVERING = "recovering"

@dataclass
class ErrorInfo:
    """Comprehensive error information."""
    error_id: str
    category: ErrorCategory
    severity: ErrorSeverity
    component: str
    message: str
    details: str
    timestamp: datetime
    
    # Context information
    query: Optional[str] = None
    stage: Optional[str] = None
    request_id: Optional[str] = None
    
    # Technical details
    exception_type: str = ""
    stack_trace: str = ""
    system_state: Dict[str, Any] = field(default_factory=dict)
    
    # Recovery information
    recovery_attempted: bool = False
    fallback_used: Optional[FallbackStrategy] = None
    resolution_time: Optional[float] = None

@dataclass
class FallbackResult:
    """Result of fallback execution."""
    success: bool
    strategy_used: FallbackStrategy
    result: Any = None
    message: str = ""
    processing_time: float = 0.0
    additional_errors: List[str] = field(default_factory=list)

@dataclass
class ComponentHealth:
    """Health status of a system component."""
    component_name: str
    status: ComponentStatus
    last_check: datetime
    error_count: int = 0
    success_count: int = 0
    avg_response_time: float = 0.0
    last_error: Optional[ErrorInfo] = None
    recovery_attempts: int = 0

class ErrorClassifier:
    """Classifies errors into categories and severity levels."""
    
    def __init__(self):
        """Initialize error classifier."""
        self.error_patterns = {
            ErrorCategory.RETRIEVAL_ERROR: {
                "patterns": [
                    "vector database", "retrieval", "search", "index", "embedding",
                    "faiss", "chroma", "pinecone", "weaviate", "no results found"
                ],
                "severity_indicators": {
                    ErrorSeverity.CRITICAL: ["database connection", "index corrupted"],
                    ErrorSeverity.HIGH: ["search failed", "no results", "timeout"],
                    ErrorSeverity.MEDIUM: ["low relevance", "partial results"],
                    ErrorSeverity.LOW: ["slow response", "cache miss"]
                }
            },
            
            ErrorCategory.GENERATION_ERROR: {
                "patterns": [
                    "model", "inference", "generation", "token", "llama", "gpt",
                    "transformer", "out of memory", "cuda", "gpu"
                ],
                "severity_indicators": {
                    ErrorSeverity.CRITICAL: ["model not loaded", "cuda out of memory"],
                    ErrorSeverity.HIGH: ["generation failed", "invalid response"],
                    ErrorSeverity.MEDIUM: ["quality below threshold", "partial generation"],
                    ErrorSeverity.LOW: ["slow generation", "token limit"]
                }
            },
            
            ErrorCategory.SAFETY_ERROR: {
                "patterns": [
                    "safety", "filter", "compliance", "inappropriate", "violation",
                    "disclaimer", "ethical", "legal advice"
                ],
                "severity_indicators": {
                    ErrorSeverity.CRITICAL: ["safety system down", "filter bypass"],
                    ErrorSeverity.HIGH: ["content violation", "ethical concern"],
                    ErrorSeverity.MEDIUM: ["missing disclaimer", "policy warning"],
                    ErrorSeverity.LOW: ["minor compliance issue"]
                }
            },
            
            ErrorCategory.TIMEOUT_ERROR: {
                "patterns": [
                    "timeout", "deadline", "exceeded", "took too long", "time limit",
                    "asyncio.TimeoutError", "concurrent.futures.TimeoutError"
                ],
                "severity_indicators": {
                    ErrorSeverity.HIGH: ["system timeout", "critical timeout"],
                    ErrorSeverity.MEDIUM: ["component timeout", "slow response"],
                    ErrorSeverity.LOW: ["minor delay", "queue timeout"]
                }
            },
            
            ErrorCategory.RESOURCE_ERROR: {
                "patterns": [
                    "memory", "disk", "cpu", "resource", "limit", "quota",
                    "out of space", "insufficient", "capacity"
                ],
                "severity_indicators": {
                    ErrorSeverity.CRITICAL: ["out of memory", "disk full"],
                    ErrorSeverity.HIGH: ["resource exhausted", "capacity exceeded"],
                    ErrorSeverity.MEDIUM: ["high usage", "near limit"],
                    ErrorSeverity.LOW: ["resource warning"]
                }
            },
            
            ErrorCategory.NETWORK_ERROR: {
                "patterns": [
                    "connection", "network", "http", "api", "request", "response",
                    "ssl", "certificate", "dns", "unreachable"
                ],
                "severity_indicators": {
                    ErrorSeverity.HIGH: ["connection refused", "network unreachable"],
                    ErrorSeverity.MEDIUM: ["connection timeout", "ssl error"],
                    ErrorSeverity.LOW: ["slow connection", "intermittent"]
                }
            }
        }
    
    def classify_error(self, error: Exception, context: Dict[str, Any] = None) -> Tuple[ErrorCategory, ErrorSeverity]:
        """
        Classify an error by category and severity.
        
        Args:
            error: The exception to classify
            context: Additional context information
            
        Returns:
            Tuple of (category, severity)
        """
        error_msg = str(error).lower()
        error_type = type(error).__name__.lower()
        
        # Check each category for matches
        for category, config in self.error_patterns.items():
            # Check if error matches category patterns
            if any(pattern in error_msg or pattern in error_type for pattern in config["patterns"]):
                # Determine severity within category
                for severity, indicators in config["severity_indicators"].items():
                    if any(indicator in error_msg for indicator in indicators):
                        return category, severity
                
                # Default severity for matched category
                return category, ErrorSeverity.MEDIUM
        
        # Check for common exception types
        if "timeout" in error_type:
            return ErrorCategory.TIMEOUT_ERROR, ErrorSeverity.MEDIUM
        elif "memory" in error_type or "resource" in error_type:
            return ErrorCategory.RESOURCE_ERROR, ErrorSeverity.HIGH
        elif "connection" in error_type or "network" in error_type:
            return ErrorCategory.NETWORK_ERROR, ErrorSeverity.MEDIUM
        
        return ErrorCategory.UNKNOWN_ERROR, ErrorSeverity.MEDIUM

class FallbackManager:
    """Manages fallback strategies for different error types."""
    
    def __init__(self):
        """Initialize fallback manager."""
        self.fallback_strategies = {
            ErrorCategory.RETRIEVAL_ERROR: [
                FallbackStrategy.RETRY_MODIFIED,
                FallbackStrategy.ALTERNATIVE_METHOD,
                FallbackStrategy.CACHED_RESPONSE,
                FallbackStrategy.SIMPLIFIED_RESPONSE
            ],
            
            ErrorCategory.GENERATION_ERROR: [
                FallbackStrategy.RETRY,
                FallbackStrategy.ALTERNATIVE_METHOD,
                FallbackStrategy.TEMPLATE_RESPONSE,
                FallbackStrategy.SIMPLIFIED_RESPONSE
            ],
            
            ErrorCategory.SAFETY_ERROR: [
                FallbackStrategy.TEMPLATE_RESPONSE,
                FallbackStrategy.GRACEFUL_FAILURE
            ],
            
            ErrorCategory.TIMEOUT_ERROR: [
                FallbackStrategy.RETRY_MODIFIED,
                FallbackStrategy.CACHED_RESPONSE,
                FallbackStrategy.SIMPLIFIED_RESPONSE
            ],
            
            ErrorCategory.RESOURCE_ERROR: [
                FallbackStrategy.RETRY_MODIFIED,
                FallbackStrategy.SIMPLIFIED_RESPONSE,
                FallbackStrategy.GRACEFUL_FAILURE
            ],
            
            ErrorCategory.NETWORK_ERROR: [
                FallbackStrategy.RETRY,
                FallbackStrategy.CACHED_RESPONSE,
                FallbackStrategy.GRACEFUL_FAILURE
            ]
        }
        
        self.template_responses = {
            "retrieval_failure": "I'm currently unable to access our legal document database. Please try your query again, or contact support if the issue persists.",
            
            "generation_failure": "I apologize, but I'm experiencing technical difficulties generating a response. Please try rephrasing your question or contact support.",
            
            "safety_concern": "For safety and compliance reasons, I cannot provide a response to this query. Please consult with a qualified legal professional.",
            
            "timeout": "Your query is taking longer than expected to process. Please try a more specific question or try again later.",
            
            "resource_limit": "Our system is currently experiencing high demand. Please try again in a few minutes.",
            
            "general_error": "I apologize, but I'm unable to process your request at this time. Please try again or contact support."
        }
        
        # Simple cache for fallback responses
        self.response_cache = {}
        self.cache_ttl = 300  # 5 minutes
    
    async def execute_fallback(
        self,
        error_info: ErrorInfo,
        original_function: Callable,
        *args,
        **kwargs
    ) -> FallbackResult:
        """
        Execute appropriate fallback strategy.
        
        Args:
            error_info: Information about the error
            original_function: The function that failed
            *args, **kwargs: Original function arguments
            
        Returns:
            FallbackResult with outcome
        """
        strategies = self.fallback_strategies.get(
            error_info.category,
            [FallbackStrategy.GRACEFUL_FAILURE]
        )
        
        for strategy in strategies:
            try:
                start_time = time.time()
                result = await self._execute_strategy(
                    strategy, error_info, original_function, *args, **kwargs
                )
                processing_time = time.time() - start_time
                
                if result is not None:
                    return FallbackResult(
                        success=True,
                        strategy_used=strategy,
                        result=result,
                        message=f"Fallback successful using {strategy.value}",
                        processing_time=processing_time
                    )
                    
            except Exception as fallback_error:
                logger.warning(f"Fallback strategy {strategy.value} failed: {fallback_error}")
                continue
        
        # All strategies failed
        return FallbackResult(
            success=False,
            strategy_used=FallbackStrategy.GRACEFUL_FAILURE,
            result=self.template_responses["general_error"],
            message="All fallback strategies failed",
            processing_time=0.0
        )
    
    async def _execute_strategy(
        self,
        strategy: FallbackStrategy,
        error_info: ErrorInfo,
        original_function: Callable,
        *args,
        **kwargs
    ) -> Any:
        """Execute a specific fallback strategy."""
        
        if strategy == FallbackStrategy.RETRY:
            # Simple retry with same parameters
            await asyncio.sleep(0.5)  # Brief delay
            return await original_function(*args, **kwargs)
        
        elif strategy == FallbackStrategy.RETRY_MODIFIED:
            # Retry with modified parameters
            modified_kwargs = kwargs.copy()
            
            # Reduce complexity for different error types
            if error_info.category == ErrorCategory.TIMEOUT_ERROR:
                modified_kwargs.update({
                    "timeout": kwargs.get("timeout", 30) * 0.5,
                    "max_tokens": min(kwargs.get("max_tokens", 1000), 500)
                })
            elif error_info.category == ErrorCategory.RESOURCE_ERROR:
                modified_kwargs.update({
                    "batch_size": max(kwargs.get("batch_size", 10) // 2, 1),
                    "max_documents": min(kwargs.get("max_documents", 10), 5)
                })
            
            await asyncio.sleep(1.0)  # Longer delay for modified retry
            return await original_function(*args, **modified_kwargs)
        
        elif strategy == FallbackStrategy.ALTERNATIVE_METHOD:
            # Use alternative method (simplified approach)
            if error_info.category == ErrorCategory.RETRIEVAL_ERROR:
                return await self._alternative_retrieval(error_info, *args, **kwargs)
            elif error_info.category == ErrorCategory.GENERATION_ERROR:
                return await self._alternative_generation(error_info, *args, **kwargs)
        
        elif strategy == FallbackStrategy.CACHED_RESPONSE:
            # Try to return cached response
            cache_key = self._generate_cache_key(error_info.query or str(args))
            cached_response = self._get_cached_response(cache_key)
            if cached_response:
                return cached_response
        
        elif strategy == FallbackStrategy.TEMPLATE_RESPONSE:
            # Return appropriate template response
            template_key = self._get_template_key(error_info.category)
            return self.template_responses.get(template_key, self.template_responses["general_error"])
        
        elif strategy == FallbackStrategy.SIMPLIFIED_RESPONSE:
            # Return simplified response based on query
            return await self._generate_simplified_response(error_info)
        
        elif strategy == FallbackStrategy.GRACEFUL_FAILURE:
            # Graceful failure with explanation
            return f"I apologize, but I encountered a {error_info.category.value} and cannot process your request. Please try again or contact support."
        
        return None
    
    async def _alternative_retrieval(self, error_info: ErrorInfo, *args, **kwargs) -> str:
        """Alternative retrieval method using keyword matching."""
        query = error_info.query or (args[0] if args else "")
        
        # Simple keyword-based response
        keywords = query.lower().split()
        legal_keywords = ["law", "legal", "court", "case", "statute", "regulation"]
        
        if any(kw in keywords for kw in legal_keywords):
            return f"Based on keyword analysis of '{query}', this appears to be a legal inquiry. However, I'm currently unable to access our full document database. Please try again or consult legal resources directly."
        
        return None
    
    async def _alternative_generation(self, error_info: ErrorInfo, *args, **kwargs) -> str:
        """Alternative generation method using templates."""
        query = error_info.query or (args[0] if args else "")
        
        # Template-based response
        return f"I understand you're asking about: {query}. While I'm experiencing technical difficulties with my main response system, I recommend consulting with a qualified legal professional for specific advice on this matter."
    
    def _generate_cache_key(self, query: str) -> str:
        """Generate cache key for query."""
        import hashlib
        return hashlib.md5(query.encode()).hexdigest()
    
    def _get_cached_response(self, cache_key: str) -> Optional[str]:
        """Get cached response if available and not expired."""
        if cache_key in self.response_cache:
            cached_item = self.response_cache[cache_key]
            if datetime.now() - cached_item["timestamp"] < timedelta(seconds=self.cache_ttl):
                return cached_item["response"]
            else:
                # Remove expired cache entry
                del self.response_cache[cache_key]
        return None
    
    def _cache_response(self, cache_key: str, response: str):
        """Cache a response."""
        self.response_cache[cache_key] = {
            "response": response,
            "timestamp": datetime.now()
        }
        
        # Simple cache cleanup (remove oldest if too many)
        if len(self.response_cache) > 100:
            oldest_key = min(self.response_cache.keys(), 
                           key=lambda k: self.response_cache[k]["timestamp"])
            del self.response_cache[oldest_key]
    
    def _get_template_key(self, category: ErrorCategory) -> str:
        """Get template key for error category."""
        template_mapping = {
            ErrorCategory.RETRIEVAL_ERROR: "retrieval_failure",
            ErrorCategory.GENERATION_ERROR: "generation_failure",
            ErrorCategory.SAFETY_ERROR: "safety_concern",
            ErrorCategory.TIMEOUT_ERROR: "timeout",
            ErrorCategory.RESOURCE_ERROR: "resource_limit"
        }
        return template_mapping.get(category, "general_error")
    
    async def _generate_simplified_response(self, error_info: ErrorInfo) -> str:
        """Generate a simplified response based on the query."""
        query = error_info.query or ""
        
        # Very basic response generation
        if "what is" in query.lower() or "define" in query.lower():
            return f"I understand you're looking for a definition or explanation. While I'm experiencing technical difficulties, I recommend checking legal dictionaries or consulting with a legal professional for accurate information."
        
        elif "how to" in query.lower() or "process" in query.lower():
            return f"I see you're asking about a legal process. Due to current technical limitations, I recommend consulting with a qualified attorney who can guide you through the specific procedures."
        
        else:
            return f"I apologize, but I'm currently unable to provide a detailed response to your legal question. Please consider consulting with a qualified legal professional for assistance."

class CircuitBreaker:
    """Circuit breaker pattern for component reliability."""
    
    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 60.0):
        """
        Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Time to wait before attempting recovery
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "closed"  # closed, open, half-open
    
    @asynccontextmanager
    async def call(self, component_name: str):
        """Execute a call with circuit breaker protection."""
        if self.state == "open":
            if (datetime.now() - self.last_failure_time).total_seconds() > self.recovery_timeout:
                self.state = "half-open"
                logger.info(f"Circuit breaker for {component_name} entering half-open state")
            else:
                raise Exception(f"Circuit breaker open for {component_name}")
        
        try:
            yield
            # Success
            if self.state == "half-open":
                self.state = "closed"
                self.failure_count = 0
                logger.info(f"Circuit breaker for {component_name} closed (recovered)")
        
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = datetime.now()
            
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
                logger.warning(f"Circuit breaker for {component_name} opened after {self.failure_count} failures")
            
            raise e

class ErrorHandler:
    """Main error handling coordinator."""
    
    def __init__(self, enable_circuit_breaker: bool = True):
        """Initialize error handler."""
        self.classifier = ErrorClassifier()
        self.fallback_manager = FallbackManager()
        self.enable_circuit_breaker = enable_circuit_breaker
        
        # Component health tracking
        self.component_health: Dict[str, ComponentHealth] = {}
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        
        # Error tracking
        self.error_history: List[ErrorInfo] = []
        self.error_stats = {
            "total_errors": 0,
            "errors_by_category": {},
            "errors_by_severity": {},
            "errors_by_component": {},
            "recovery_success_rate": 0.0
        }
    
    async def handle_error(
        self,
        error: Exception,
        component: str,
        stage: str = "",
        query: str = "",
        request_id: str = "",
        original_function: Optional[Callable] = None,
        *args,
        **kwargs
    ) -> Tuple[bool, Any]:
        """
        Handle an error with comprehensive recovery strategies.
        
        Args:
            error: The exception that occurred
            component: Component where error occurred
            stage: Processing stage
            query: Original query
            request_id: Request identifier
            original_function: Function that failed (for retry)
            *args, **kwargs: Original function arguments
            
        Returns:
            Tuple of (recovery_successful, result)
        """
        start_time = time.time()
        
        # Classify error
        category, severity = self.classifier.classify_error(error)
        
        # Create error info
        error_info = ErrorInfo(
            error_id=f"err_{int(time.time())}_{id(error) % 10000}",
            category=category,
            severity=severity,
            component=component,
            message=str(error),
            details=traceback.format_exc(),
            timestamp=datetime.now(),
            query=query,
            stage=stage,
            request_id=request_id,
            exception_type=type(error).__name__,
            stack_trace=traceback.format_exc()
        )
        
        logger.error(
            f"Error in {component}.{stage}: {category.value}/{severity.value} - {str(error)}"
        )
        
        # Update component health
        self._update_component_health(component, error_info)
        
        # Track error
        self._track_error(error_info)
        
        # Attempt recovery if function provided
        recovery_successful = False
        result = None
        
        if original_function and severity != ErrorSeverity.CRITICAL:
            try:
                fallback_result = await self.fallback_manager.execute_fallback(
                    error_info, original_function, *args, **kwargs
                )
                
                if fallback_result.success:
                    recovery_successful = True
                    result = fallback_result.result
                    error_info.recovery_attempted = True
                    error_info.fallback_used = fallback_result.strategy_used
                    
                    logger.info(
                        f"✅ Recovery successful for {error_info.error_id} using {fallback_result.strategy_used.value}"
                    )
                else:
                    result = fallback_result.result  # Error message
                    logger.warning(f"❌ Recovery failed for {error_info.error_id}")
                    
            except Exception as recovery_error:
                logger.error(f"Recovery attempt failed: {recovery_error}")
                result = "I apologize, but I'm unable to process your request due to technical difficulties."
        
        # Calculate resolution time
        error_info.resolution_time = time.time() - start_time
        
        # Add to error history
        self.error_history.append(error_info)
        
        # Limit error history size
        if len(self.error_history) > 1000:
            self.error_history = self.error_history[-500:]
        
        return recovery_successful, result
    
    def _update_component_health(self, component: str, error_info: ErrorInfo):
        """Update component health status."""
        if component not in self.component_health:
            self.component_health[component] = ComponentHealth(
                component_name=component,
                status=ComponentStatus.HEALTHY,
                last_check=datetime.now()
            )
        
        health = self.component_health[component]
        health.error_count += 1
        health.last_error = error_info
        health.last_check = datetime.now()
        
        # Update status based on error frequency
        total_operations = health.error_count + health.success_count
        if total_operations > 0:
            error_rate = health.error_count / total_operations
            
            if error_rate > 0.5:
                health.status = ComponentStatus.FAILING
            elif error_rate > 0.2:
                health.status = ComponentStatus.DEGRADED
            elif error_rate > 0.1:
                health.status = ComponentStatus.RECOVERING
            else:
                health.status = ComponentStatus.HEALTHY
    
    def _track_error(self, error_info: ErrorInfo):
        """Track error statistics."""
        self.error_stats["total_errors"] += 1
        
        # Track by category
        category = error_info.category.value
        self.error_stats["errors_by_category"][category] = (
            self.error_stats["errors_by_category"].get(category, 0) + 1
        )
        
        # Track by severity
        severity = error_info.severity.value
        self.error_stats["errors_by_severity"][severity] = (
            self.error_stats["errors_by_severity"].get(severity, 0) + 1
        )
        
        # Track by component
        component = error_info.component
        self.error_stats["errors_by_component"][component] = (
            self.error_stats["errors_by_component"].get(component, 0) + 1
        )
    
    def get_component_health(self, component: str = None) -> Dict[str, Any]:
        """Get health status for component(s)."""
        if component:
            return self.component_health.get(component, {})
        else:
            return {
                comp: {
                    "status": health.status.value,
                    "error_count": health.error_count,
                    "success_count": health.success_count,
                    "last_check": health.last_check.isoformat(),
                    "last_error": health.last_error.error_id if health.last_error else None
                }
                for comp, health in self.component_health.items()
            }
    
    def reset_component_health(self):
        """Reset component health status (useful after test scenarios)."""
        for component_name in self.component_health:
            health = self.component_health[component_name]
            # Reset to healthy state but keep some history
            health.status = ComponentStatus.HEALTHY
            health.error_count = 0
            health.last_check = datetime.now()
            health.last_error = None
            
        logger.info("🔄 Component health status reset")
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get comprehensive error statistics."""
        stats = self.error_stats.copy()
        
        # Calculate recovery success rate
        total_recoveries = len([err for err in self.error_history if err.recovery_attempted])
        successful_recoveries = len([err for err in self.error_history if err.fallback_used])
        
        if total_recoveries > 0:
            stats["recovery_success_rate"] = successful_recoveries / total_recoveries
        
        # Recent error trends
        recent_errors = [
            err for err in self.error_history 
            if (datetime.now() - err.timestamp).total_seconds() < 3600  # Last hour
        ]
        
        stats["recent_error_count"] = len(recent_errors)
        stats["recent_error_rate"] = len(recent_errors) / max(1, len(self.error_history))
        
        return stats

# Testing and demonstration
async def test_error_handler():
    """Test the error handling system."""
    print("\n🎯 ERROR HANDLING SYSTEM TEST")
    print("=" * 50)
    
    error_handler = ErrorHandler()
    
    # Simulate various error scenarios
    test_scenarios = [
        {
            "error": Exception("Vector database connection failed"),
            "component": "retrieval_engine",
            "stage": "search",
            "description": "Retrieval error simulation"
        },
        {
            "error": TimeoutError("Model inference timeout after 30 seconds"),
            "component": "llm_generator",
            "stage": "generation",
            "description": "Timeout error simulation"
        },
        {
            "error": MemoryError("CUDA out of memory"),
            "component": "model_inference",
            "stage": "generation",
            "description": "Resource error simulation"
        },
        {
            "error": ValueError("Safety filter detected inappropriate content"),
            "component": "safety_filter",
            "stage": "filtering",
            "description": "Safety error simulation"
        }
    ]
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n🔍 Test {i}: {scenario['description']}")
        print(f"Error: {scenario['error']}")
        
        # Mock function for fallback testing
        async def mock_function(*args, **kwargs):
            return f"Mock response for test {i}"
        
        try:
            recovery_successful, result = await error_handler.handle_error(
                error=scenario["error"],
                component=scenario["component"],
                stage=scenario["stage"],
                query=f"test query {i}",
                request_id=f"req_{i}",
                original_function=mock_function
            )
            
            print(f"\n📊 Error Handling Results:")
            print(f"   Recovery successful: {recovery_successful}")
            print(f"   Result: {result}")
            
        except Exception as e:
            print(f"❌ Error handling failed: {e}")
    
    # Display system health
    print(f"\n🏥 Component Health Status:")
    health_status = error_handler.get_component_health()
    for component, health in health_status.items():
        print(f"   {component}: {health['status']} (errors: {health['error_count']})")
    
    # Display error statistics
    print(f"\n📈 Error Statistics:")
    stats = error_handler.get_error_statistics()
    print(f"   Total errors: {stats['total_errors']}")
    print(f"   Recovery success rate: {stats['recovery_success_rate']:.2%}")
    print(f"   Recent errors: {stats['recent_error_count']}")
    print(f"   Errors by category: {stats['errors_by_category']}")
    
    print("\n✅ Error handling system testing completed!")

if __name__ == "__main__":
    asyncio.run(test_error_handler())
