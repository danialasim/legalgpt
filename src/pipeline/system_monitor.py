#!/usr/bin/env python3
"""
System Monitoring and Logging for Legal RAG System

Comprehensive monitoring and logging system:
- Real-time system metrics
- Performance monitoring
- Query analytics
- Component health tracking
- Alert management
"""

import logging
import asyncio
import time
import json
import os
import psutil
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime, timedelta
from pathlib import Path
import threading
from collections import deque, defaultdict
import statistics

logger = logging.getLogger(__name__)

class MetricType(Enum):
    """Types of metrics to track."""
    COUNTER = "counter"         # Monotonically increasing values
    GAUGE = "gauge"            # Current value at a point in time
    HISTOGRAM = "histogram"     # Distribution of values
    TIMER = "timer"            # Duration measurements
    RATE = "rate"              # Rate of events per time unit

class AlertLevel(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

class ComponentType(Enum):
    """System component types."""
    RAG_PIPELINE = "rag_pipeline"
    LLM_GENERATION = "llm_generation"
    SAFETY_FILTER = "safety_filter"
    QUERY_PROCESSOR = "query_processor"
    VECTOR_DB = "vector_db"
    API_GATEWAY = "api_gateway"
    INTEGRATION_MANAGER = "integration_manager"

@dataclass
class Metric:
    """Individual metric data point."""
    name: str
    type: MetricType
    value: float
    timestamp: datetime = field(default_factory=datetime.now)
    labels: Dict[str, str] = field(default_factory=dict)
    component: Optional[str] = None

@dataclass
class Alert:
    """System alert information."""
    alert_id: str
    level: AlertLevel
    component: str
    metric: str
    message: str
    value: float
    threshold: float
    timestamp: datetime = field(default_factory=datetime.now)
    resolved: bool = False
    resolution_time: Optional[datetime] = None

@dataclass
class PerformanceMetrics:
    """System performance metrics."""
    # System metrics
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    disk_usage: float = 0.0
    network_io: Dict[str, float] = field(default_factory=dict)
    
    # Application metrics
    active_requests: int = 0
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_response_time: float = 0.0
    
    # Component metrics
    component_status: Dict[str, str] = field(default_factory=dict)
    component_response_times: Dict[str, float] = field(default_factory=dict)
    component_error_rates: Dict[str, float] = field(default_factory=dict)
    
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class QueryAnalytics:
    """Query analytics and insights."""
    # Query patterns
    total_queries: int = 0
    unique_queries: int = 0
    repeat_queries: int = 0
    
    # Query characteristics
    avg_query_length: float = 0.0
    domain_distribution: Dict[str, int] = field(default_factory=dict)
    complexity_distribution: Dict[str, int] = field(default_factory=dict)
    type_distribution: Dict[str, int] = field(default_factory=dict)
    
    # Response characteristics
    avg_response_length: float = 0.0
    avg_confidence_score: float = 0.0
    avg_safety_score: float = 0.0
    
    # Performance metrics
    avg_processing_time: float = 0.0
    avg_retrieval_time: float = 0.0
    avg_generation_time: float = 0.0
    
    # Quality metrics
    high_confidence_rate: float = 0.0
    fallback_usage_rate: float = 0.0
    error_rate: float = 0.0
    
    timestamp: datetime = field(default_factory=datetime.now)

class MetricsCollector:
    """Collects and aggregates system metrics."""
    
    def __init__(self, max_metrics: int = 10000):
        """Initialize metrics collector."""
        self.max_metrics = max_metrics
        self.metrics: deque = deque(maxlen=max_metrics)
        self.metric_aggregates: Dict[str, Dict] = defaultdict(dict)
        self.lock = threading.Lock()
    
    def record_metric(
        self,
        name: str,
        value: float,
        metric_type: MetricType = MetricType.GAUGE,
        labels: Dict[str, str] = None,
        component: str = None
    ):
        """Record a metric data point."""
        metric = Metric(
            name=name,
            type=metric_type,
            value=value,
            labels=labels or {},
            component=component
        )
        
        with self.lock:
            self.metrics.append(metric)
            self._update_aggregates(metric)
    
    def _update_aggregates(self, metric: Metric):
        """Update metric aggregates."""
        key = f"{metric.component or 'system'}.{metric.name}"
        
        if key not in self.metric_aggregates:
            self.metric_aggregates[key] = {
                "count": 0,
                "sum": 0.0,
                "min": float('inf'),
                "max": float('-inf'),
                "values": deque(maxlen=100)  # Keep last 100 values
            }
        
        agg = self.metric_aggregates[key]
        agg["count"] += 1
        agg["sum"] += metric.value
        agg["min"] = min(agg["min"], metric.value)
        agg["max"] = max(agg["max"], metric.value)
        agg["values"].append(metric.value)
    
    def get_metric_summary(self, name: str, component: str = None) -> Dict[str, Any]:
        """Get summary statistics for a metric."""
        key = f"{component or 'system'}.{name}"
        
        if key not in self.metric_aggregates:
            return {}
        
        agg = self.metric_aggregates[key]
        values = list(agg["values"])
        
        summary = {
            "count": agg["count"],
            "min": agg["min"],
            "max": agg["max"],
            "avg": agg["sum"] / agg["count"] if agg["count"] > 0 else 0,
        }
        
        if len(values) > 1:
            summary.update({
                "median": statistics.median(values),
                "std_dev": statistics.stdev(values),
                "p95": self._percentile(values, 95),
                "p99": self._percentile(values, 99)
            })
        
        return summary
    
    def _percentile(self, values: List[float], percentile: int) -> float:
        """Calculate percentile value."""
        if not values:
            return 0.0
        
        sorted_values = sorted(values)
        index = int((percentile / 100) * len(sorted_values))
        return sorted_values[min(index, len(sorted_values) - 1)]
    
    def get_recent_metrics(self, minutes: int = 5) -> List[Metric]:
        """Get metrics from the last N minutes."""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        with self.lock:
            return [
                metric for metric in self.metrics 
                if metric.timestamp >= cutoff_time
            ]

class SystemMonitor:
    """Monitors system resources and performance."""
    
    def __init__(self, collection_interval: float = 30.0):
        """Initialize system monitor."""
        self.collection_interval = collection_interval
        self.metrics_collector = MetricsCollector()
        self.running = False
        self.monitor_thread = None
        
        # Performance history
        self.performance_history: deque = deque(maxlen=1000)
        
        # Component monitoring
        self.component_monitors: Dict[str, Callable] = {}
    
    def start_monitoring(self):
        """Start system monitoring."""
        if self.running:
            return
        
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("🔍 System monitoring started")
    
    def stop_monitoring(self):
        """Stop system monitoring."""
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5.0)
        logger.info("⏹️ System monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop."""
        while self.running:
            try:
                # Collect system metrics
                self._collect_system_metrics()
                
                # Collect component metrics
                self._collect_component_metrics()
                
                # Create performance snapshot
                self._create_performance_snapshot()
                
                time.sleep(self.collection_interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(self.collection_interval)
    
    def _collect_system_metrics(self):
        """Collect system resource metrics."""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            self.metrics_collector.record_metric(
                "cpu_usage_percent", cpu_percent, MetricType.GAUGE
            )
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            self.metrics_collector.record_metric(
                "memory_usage_percent", memory_percent, MetricType.GAUGE
            )
            self.metrics_collector.record_metric(
                "memory_available_gb", memory.available / (1024**3), MetricType.GAUGE
            )
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent
            self.metrics_collector.record_metric(
                "disk_usage_percent", disk_percent, MetricType.GAUGE
            )
            
            # Network I/O
            net_io = psutil.net_io_counters()
            self.metrics_collector.record_metric(
                "network_bytes_sent", net_io.bytes_sent, MetricType.COUNTER
            )
            self.metrics_collector.record_metric(
                "network_bytes_recv", net_io.bytes_recv, MetricType.COUNTER
            )
            
            # Process information
            current_process = psutil.Process()
            self.metrics_collector.record_metric(
                "process_cpu_percent", current_process.cpu_percent(), MetricType.GAUGE
            )
            self.metrics_collector.record_metric(
                "process_memory_mb", current_process.memory_info().rss / (1024**2), MetricType.GAUGE
            )
            
        except Exception as e:
            logger.error(f"Error collecting system metrics: {e}")
    
    def _collect_component_metrics(self):
        """Collect component-specific metrics."""
        for component_name, monitor_func in self.component_monitors.items():
            try:
                metrics = monitor_func()
                for metric_name, value in metrics.items():
                    self.metrics_collector.record_metric(
                        metric_name, value, MetricType.GAUGE, component=component_name
                    )
            except Exception as e:
                logger.error(f"Error collecting metrics for {component_name}: {e}")
    
    def _create_performance_snapshot(self):
        """Create a performance snapshot."""
        try:
            # Get current system metrics
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            net_io = psutil.net_io_counters()
            
            # Create performance metrics object
            perf_metrics = PerformanceMetrics(
                cpu_usage=cpu_percent,
                memory_usage=memory.percent,
                disk_usage=disk.percent,
                network_io={
                    "bytes_sent": net_io.bytes_sent,
                    "bytes_recv": net_io.bytes_recv
                }
            )
            
            # Add to history
            self.performance_history.append(perf_metrics)
            
        except Exception as e:
            logger.error(f"Error creating performance snapshot: {e}")
    
    def register_component_monitor(self, component_name: str, monitor_func: Callable):
        """Register a component-specific monitoring function."""
        self.component_monitors[component_name] = monitor_func
        logger.info(f"📊 Registered monitor for component: {component_name}")
    
    def get_performance_summary(self, minutes: int = 60) -> Dict[str, Any]:
        """Get performance summary for the last N minutes."""
        cutoff_time = datetime.now() - timedelta(minutes=minutes)
        
        recent_metrics = [
            perf for perf in self.performance_history 
            if perf.timestamp >= cutoff_time
        ]
        
        if not recent_metrics:
            return {}
        
        return {
            "period_minutes": minutes,
            "sample_count": len(recent_metrics),
            "cpu_usage": {
                "avg": statistics.mean([m.cpu_usage for m in recent_metrics]),
                "max": max([m.cpu_usage for m in recent_metrics]),
                "min": min([m.cpu_usage for m in recent_metrics])
            },
            "memory_usage": {
                "avg": statistics.mean([m.memory_usage for m in recent_metrics]),
                "max": max([m.memory_usage for m in recent_metrics]),
                "min": min([m.memory_usage for m in recent_metrics])
            },
            "disk_usage": {
                "avg": statistics.mean([m.disk_usage for m in recent_metrics]),
                "max": max([m.disk_usage for m in recent_metrics]),
                "min": min([m.disk_usage for m in recent_metrics])
            }
        }

class AlertManager:
    """Manages system alerts and notifications."""
    
    def __init__(self):
        """Initialize alert manager."""
        self.alerts: List[Alert] = []
        self.alert_rules: Dict[str, Dict] = {}
        self.notification_handlers: List[Callable] = []
        
        # Default alert thresholds
        self.default_thresholds = {
            "cpu_usage_percent": {"warning": 70, "critical": 90},
            "memory_usage_percent": {"warning": 80, "critical": 95},
            "disk_usage_percent": {"warning": 85, "critical": 95},
            "error_rate": {"warning": 0.05, "critical": 0.1},
            "response_time": {"warning": 5.0, "critical": 10.0}
        }
    
    def add_alert_rule(
        self,
        metric_name: str,
        component: str,
        warning_threshold: float,
        critical_threshold: float,
        condition: str = "greater_than"
    ):
        """Add an alert rule."""
        rule_key = f"{component}.{metric_name}"
        self.alert_rules[rule_key] = {
            "metric_name": metric_name,
            "component": component,
            "warning_threshold": warning_threshold,
            "critical_threshold": critical_threshold,
            "condition": condition
        }
        logger.info(f"📢 Added alert rule: {rule_key}")
    
    def check_alerts(self, metrics_collector: MetricsCollector):
        """Check metrics against alert rules."""
        current_time = datetime.now()
        
        # Check default system thresholds
        for metric_name, thresholds in self.default_thresholds.items():
            summary = metrics_collector.get_metric_summary(metric_name)
            if summary and "avg" in summary:
                self._check_threshold(
                    metric_name, "system", summary["avg"], 
                    thresholds.get("warning", float('inf')),
                    thresholds.get("critical", float('inf')),
                    current_time
                )
        
        # Check custom alert rules
        for rule_key, rule in self.alert_rules.items():
            summary = metrics_collector.get_metric_summary(
                rule["metric_name"], rule["component"]
            )
            if summary and "avg" in summary:
                self._check_threshold(
                    rule["metric_name"], rule["component"], summary["avg"],
                    rule["warning_threshold"], rule["critical_threshold"],
                    current_time
                )
    
    def _check_threshold(
        self,
        metric_name: str,
        component: str,
        value: float,
        warning_threshold: float,
        critical_threshold: float,
        timestamp: datetime
    ):
        """Check if a metric value exceeds thresholds."""
        alert_level = None
        threshold = None
        
        if value >= critical_threshold:
            alert_level = AlertLevel.CRITICAL
            threshold = critical_threshold
        elif value >= warning_threshold:
            alert_level = AlertLevel.WARNING
            threshold = warning_threshold
        
        if alert_level:
            # Check if we already have an active alert for this
            existing_alert = self._find_active_alert(metric_name, component)
            
            if not existing_alert:
                # Create new alert
                alert = Alert(
                    alert_id=f"alert_{int(time.time())}_{len(self.alerts)}",
                    level=alert_level,
                    component=component,
                    metric=metric_name,
                    message=f"{metric_name} in {component} exceeded {alert_level.value} threshold",
                    value=value,
                    threshold=threshold,
                    timestamp=timestamp
                )
                
                self.alerts.append(alert)
                self._notify_alert(alert)
                
                logger.warning(
                    f"🚨 {alert_level.value.upper()} ALERT: {component}.{metric_name} = {value:.2f} "
                    f"(threshold: {threshold:.2f})"
                )
        else:
            # Check if we should resolve any existing alerts
            existing_alert = self._find_active_alert(metric_name, component)
            if existing_alert:
                existing_alert.resolved = True
                existing_alert.resolution_time = timestamp
                
                logger.info(
                    f"✅ ALERT RESOLVED: {component}.{metric_name} = {value:.2f}"
                )
    
    def _find_active_alert(self, metric_name: str, component: str) -> Optional[Alert]:
        """Find active alert for metric and component."""
        for alert in self.alerts:
            if (alert.metric == metric_name and 
                alert.component == component and 
                not alert.resolved):
                return alert
        return None
    
    def _notify_alert(self, alert: Alert):
        """Send alert notifications."""
        for handler in self.notification_handlers:
            try:
                handler(alert)
            except Exception as e:
                logger.error(f"Error in notification handler: {e}")
    
    def add_notification_handler(self, handler: Callable):
        """Add a notification handler."""
        self.notification_handlers.append(handler)
    
    def get_active_alerts(self) -> List[Alert]:
        """Get all active alerts."""
        return [alert for alert in self.alerts if not alert.resolved]
    
    def get_alert_summary(self) -> Dict[str, Any]:
        """Get alert summary statistics."""
        active_alerts = self.get_active_alerts()
        total_alerts = len(self.alerts)
        
        return {
            "total_alerts": total_alerts,
            "active_alerts": len(active_alerts),
            "resolved_alerts": total_alerts - len(active_alerts),
            "alerts_by_level": {
                level.value: len([a for a in active_alerts if a.level == level])
                for level in AlertLevel
            },
            "alerts_by_component": {
                component: len([a for a in active_alerts if a.component == component])
                for component in set(a.component for a in active_alerts)
            }
        }

class QueryLogger:
    """Specialized logger for query analytics."""
    
    def __init__(self, log_file: Optional[str] = None):
        """Initialize query logger."""
        self.log_file = log_file
        self.query_log: List[Dict] = []
        self.analytics = QueryAnalytics()
        self.query_cache = set()  # For tracking unique queries
        
        if log_file:
            self._ensure_log_directory(log_file)
    
    def _ensure_log_directory(self, log_file: str):
        """Ensure log directory exists."""
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    
    def log_query(
        self,
        query: str,
        response: str,
        processing_time: float,
        retrieval_time: float = 0.0,
        generation_time: float = 0.0,
        confidence_score: float = 0.0,
        safety_score: float = 0.0,
        domain: str = "",
        complexity: str = "",
        query_type: str = "",
        success: bool = True,
        fallback_used: bool = False,
        **kwargs
    ):
        """Log a query and response."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response_length": len(response),
            "processing_time": processing_time,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "confidence_score": confidence_score,
            "safety_score": safety_score,
            "domain": domain,
            "complexity": complexity,
            "query_type": query_type,
            "success": success,
            "fallback_used": fallback_used,
            **kwargs
        }
        
        self.query_log.append(log_entry)
        self._update_analytics(log_entry)
        
        # Write to file if configured
        if self.log_file:
            self._write_log_entry(log_entry)
        
        # Limit memory usage
        if len(self.query_log) > 10000:
            self.query_log = self.query_log[-5000:]
    
    def _write_log_entry(self, log_entry: Dict):
        """Write log entry to file."""
        try:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            logger.error(f"Failed to write query log: {e}")
    
    def _update_analytics(self, log_entry: Dict):
        """Update query analytics."""
        # Basic counts
        self.analytics.total_queries += 1
        
        query = log_entry["query"]
        query_hash = hash(query)
        
        if query_hash not in self.query_cache:
            self.analytics.unique_queries += 1
            self.query_cache.add(query_hash)
        else:
            self.analytics.repeat_queries += 1
        
        # Update distributions
        domain = log_entry.get("domain", "unknown")
        self.analytics.domain_distribution[domain] = (
            self.analytics.domain_distribution.get(domain, 0) + 1
        )
        
        complexity = log_entry.get("complexity", "unknown")
        self.analytics.complexity_distribution[complexity] = (
            self.analytics.complexity_distribution.get(complexity, 0) + 1
        )
        
        query_type = log_entry.get("query_type", "unknown")
        self.analytics.type_distribution[query_type] = (
            self.analytics.type_distribution.get(query_type, 0) + 1
        )
        
        # Update averages (running average)
        total = self.analytics.total_queries
        
        self.analytics.avg_query_length = (
            (self.analytics.avg_query_length * (total - 1) + len(query)) / total
        )
        
        self.analytics.avg_response_length = (
            (self.analytics.avg_response_length * (total - 1) + log_entry["response_length"]) / total
        )
        
        self.analytics.avg_processing_time = (
            (self.analytics.avg_processing_time * (total - 1) + log_entry["processing_time"]) / total
        )
        
        self.analytics.avg_retrieval_time = (
            (self.analytics.avg_retrieval_time * (total - 1) + log_entry["retrieval_time"]) / total
        )
        
        self.analytics.avg_generation_time = (
            (self.analytics.avg_generation_time * (total - 1) + log_entry["generation_time"]) / total
        )
        
        self.analytics.avg_confidence_score = (
            (self.analytics.avg_confidence_score * (total - 1) + log_entry["confidence_score"]) / total
        )
        
        self.analytics.avg_safety_score = (
            (self.analytics.avg_safety_score * (total - 1) + log_entry["safety_score"]) / total
        )
        
        # Update rates
        successful_queries = sum(1 for entry in self.query_log if entry.get("success", True))
        fallback_queries = sum(1 for entry in self.query_log if entry.get("fallback_used", False))
        high_confidence_queries = sum(1 for entry in self.query_log if entry.get("confidence_score", 0) >= 0.8)
        
        self.analytics.error_rate = 1.0 - (successful_queries / total)
        self.analytics.fallback_usage_rate = fallback_queries / total
        self.analytics.high_confidence_rate = high_confidence_queries / total
    
    def get_analytics_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get analytics summary for the last N hours."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        # Filter recent entries
        recent_entries = [
            entry for entry in self.query_log
            if datetime.fromisoformat(entry["timestamp"]) >= cutoff_time
        ]
        
        if not recent_entries:
            return {"period_hours": hours, "total_queries": 0}
        
        # Calculate recent statistics
        total_recent = len(recent_entries)
        successful_recent = sum(1 for entry in recent_entries if entry.get("success", True))
        fallback_recent = sum(1 for entry in recent_entries if entry.get("fallback_used", False))
        
        return {
            "period_hours": hours,
            "total_queries": total_recent,
            "success_rate": successful_recent / total_recent,
            "fallback_rate": fallback_recent / total_recent,
            "avg_processing_time": statistics.mean([e["processing_time"] for e in recent_entries]),
            "avg_confidence": statistics.mean([e.get("confidence_score", 0) for e in recent_entries]),
            "domain_distribution": self._calculate_distribution(recent_entries, "domain"),
            "complexity_distribution": self._calculate_distribution(recent_entries, "complexity"),
            "query_type_distribution": self._calculate_distribution(recent_entries, "query_type")
        }
    
    def _calculate_distribution(self, entries: List[Dict], field: str) -> Dict[str, float]:
        """Calculate distribution percentages for a field."""
        counts = defaultdict(int)
        for entry in entries:
            value = entry.get(field, "unknown")
            counts[value] += 1
        
        total = len(entries)
        return {key: count / total for key, count in counts.items()}

class ComprehensiveMonitor:
    """Main monitoring system that integrates all monitoring components."""
    
    def __init__(
        self,
        monitoring_interval: float = 30.0,
        log_file: Optional[str] = None,
        enable_alerts: bool = True
    ):
        """Initialize comprehensive monitoring system."""
        self.monitoring_interval = monitoring_interval
        self.enable_alerts = enable_alerts
        
        # Initialize components
        self.system_monitor = SystemMonitor(monitoring_interval)
        self.alert_manager = AlertManager() if enable_alerts else None
        self.query_logger = QueryLogger(log_file)
        
        # Monitoring state
        self.running = False
        self.alert_check_thread = None
        
        logger.info("🔍 Comprehensive monitoring system initialized")
    
    def start(self):
        """Start all monitoring components."""
        if self.running:
            return
        
        self.running = True
        
        # Start system monitoring
        self.system_monitor.start_monitoring()
        
        # Start alert checking
        if self.alert_manager:
            self.alert_check_thread = threading.Thread(
                target=self._alert_check_loop, daemon=True
            )
            self.alert_check_thread.start()
        
        logger.info("🚀 Comprehensive monitoring started")
    
    def stop(self):
        """Stop all monitoring components."""
        self.running = False
        
        # Stop system monitoring
        self.system_monitor.stop_monitoring()
        
        # Stop alert checking
        if self.alert_check_thread:
            self.alert_check_thread.join(timeout=5.0)
        
        logger.info("⏹️ Comprehensive monitoring stopped")
    
    def _alert_check_loop(self):
        """Alert checking loop."""
        while self.running:
            try:
                if self.alert_manager:
                    self.alert_manager.check_alerts(self.system_monitor.metrics_collector)
                time.sleep(60)  # Check alerts every minute
            except Exception as e:
                logger.error(f"Error in alert checking: {e}")
                time.sleep(60)
    
    def record_metric(self, name: str, value: float, component: str = None, **kwargs):
        """Record a metric."""
        self.system_monitor.metrics_collector.record_metric(
            name, value, component=component, **kwargs
        )
    
    def log_query(self, **kwargs):
        """Log a query."""
        self.query_logger.log_query(**kwargs)
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health report."""
        health_report = {
            "timestamp": datetime.now().isoformat(),
            "monitoring_active": self.running,
            "system_performance": self.system_monitor.get_performance_summary(60),
            "query_analytics": self.query_logger.get_analytics_summary(24)
        }
        
        if self.alert_manager:
            health_report["alerts"] = self.alert_manager.get_alert_summary()
            health_report["active_alerts"] = [
                {
                    "level": alert.level.value,
                    "component": alert.component,
                    "metric": alert.metric,
                    "message": alert.message,
                    "value": alert.value,
                    "threshold": alert.threshold
                }
                for alert in self.alert_manager.get_active_alerts()
            ]
        
        return health_report

# Testing and demonstration
async def test_monitoring_system():
    """Test the monitoring system."""
    print("\n🎯 MONITORING SYSTEM TEST")
    print("=" * 50)
    
    # Initialize monitoring
    monitor = ComprehensiveMonitor(
        monitoring_interval=5.0,
        log_file="monitoring/logs/query_log.jsonl",
        enable_alerts=True
    )
    
    try:
        # Start monitoring
        monitor.start()
        print("✅ Monitoring system started")
        
        # Simulate some metrics and queries
        for i in range(5):
            # Record some metrics
            monitor.record_metric(f"test_metric_{i}", i * 10.5, component="test_component")
            
            # Log a query
            monitor.log_query(
                query=f"Test query {i}",
                response=f"Test response {i}" * 20,
                processing_time=0.5 + i * 0.1,
                retrieval_time=0.2,
                generation_time=0.3,
                confidence_score=0.8 + i * 0.02,
                safety_score=0.9,
                domain="test",
                complexity="simple",
                query_type="factual",
                success=True,
                fallback_used=False
            )
            
            await asyncio.sleep(1)
        
        # Wait for some monitoring data
        await asyncio.sleep(6)
        
        # Get health report
        health_report = monitor.get_system_health()
        
        print(f"\n📊 System Health Report:")
        print(f"   Monitoring active: {health_report['monitoring_active']}")
        
        if "system_performance" in health_report:
            perf = health_report["system_performance"]
            print(f"   CPU usage: {perf.get('cpu_usage', {}).get('avg', 0):.1f}%")
            print(f"   Memory usage: {perf.get('memory_usage', {}).get('avg', 0):.1f}%")
        
        if "query_analytics" in health_report:
            analytics = health_report["query_analytics"]
            print(f"   Total queries: {analytics.get('total_queries', 0)}")
            print(f"   Success rate: {analytics.get('success_rate', 0):.2%}")
            print(f"   Avg processing time: {analytics.get('avg_processing_time', 0):.3f}s")
        
        if "alerts" in health_report:
            alerts = health_report["alerts"]
            print(f"   Active alerts: {alerts.get('active_alerts', 0)}")
        
        print("\n✅ Monitoring system test completed!")
        
    finally:
        # Stop monitoring
        monitor.stop()
        print("⏹️ Monitoring system stopped")

if __name__ == "__main__":
    asyncio.run(test_monitoring_system())
