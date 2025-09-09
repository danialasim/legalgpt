#!/usr/bin/env python3
"""
Performance Profiler for Legal RAG System

Comprehensive performance monitoring and profiling system that tracks:
- Response times and latency
- Memory and CPU usage
- Throughput metrics
- Resource utilization
- System bottlenecks
"""

import time
import psutil
import threading
import logging
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import statistics
import json
from pathlib import Path
import functools

logger = logging.getLogger(__name__)

@dataclass
class PerformanceSnapshot:
    """Single point-in-time performance measurement."""
    timestamp: datetime
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    disk_io_read_mb: float
    disk_io_write_mb: float
    network_sent_mb: float
    network_recv_mb: float
    gpu_memory_mb: Optional[float] = None
    gpu_utilization: Optional[float] = None

@dataclass
class FunctionProfile:
    """Performance profile for a specific function."""
    function_name: str
    call_count: int = 0
    total_time: float = 0.0
    min_time: float = float('inf')
    max_time: float = 0.0
    avg_time: float = 0.0
    last_call_time: float = 0.0
    memory_usage_mb: float = 0.0
    error_count: int = 0

@dataclass
class SystemProfile:
    """Complete system performance profile."""
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_seconds: float = 0.0
    snapshots: List[PerformanceSnapshot] = field(default_factory=list)
    function_profiles: Dict[str, FunctionProfile] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    peak_cpu_percent: float = 0.0
    average_memory_mb: float = 0.0
    average_cpu_percent: float = 0.0
    total_operations: int = 0
    operations_per_second: float = 0.0

class PerformanceProfiler:
    """Advanced performance profiling and monitoring system."""
    
    def __init__(self, 
                 sample_interval: float = 1.0,
                 enable_gpu_monitoring: bool = False,
                 profile_functions: bool = True):
        """Initialize the performance profiler."""
        self.sample_interval = sample_interval
        self.enable_gpu_monitoring = enable_gpu_monitoring
        self.profile_functions = profile_functions
        
        # Performance tracking
        self.is_profiling = False
        self.snapshots: List[PerformanceSnapshot] = []
        self.function_profiles: Dict[str, FunctionProfile] = {}
        self.start_time: Optional[datetime] = None
        self.monitoring_thread: Optional[threading.Thread] = None
        
        # Baseline measurements
        self.baseline_cpu = psutil.cpu_percent()
        self.baseline_memory = psutil.virtual_memory().used / 1024 / 1024
        
        # GPU monitoring setup
        self.gpu_available = False
        if enable_gpu_monitoring:
            try:
                import GPUtil
                self.gpu_util = GPUtil
                self.gpu_available = True
                logger.info("🎮 GPU monitoring enabled")
            except ImportError:
                logger.warning("📊 GPU monitoring disabled (GPUtil not available)")
        
        logger.info("📊 Performance Profiler initialized")
    
    def start_profiling(self, profile_name: str = "system_profile"):
        """Start performance profiling."""
        if self.is_profiling:
            logger.warning("Profiling already active")
            return
        
        self.profile_name = profile_name
        self.start_time = datetime.now()
        self.is_profiling = True
        self.snapshots.clear()
        self.function_profiles.clear()
        
        # Start monitoring thread
        self.monitoring_thread = threading.Thread(
            target=self._monitor_system_performance,
            daemon=True
        )
        self.monitoring_thread.start()
        
        logger.info(f"📊 Performance profiling started: {profile_name}")
    
    def stop_profiling(self) -> SystemProfile:
        """Stop profiling and return results."""
        if not self.is_profiling:
            logger.warning("No active profiling session")
            return SystemProfile(start_time=datetime.now())
        
        self.is_profiling = False
        end_time = datetime.now()
        
        # Wait for monitoring thread to finish
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=2.0)
        
        # Calculate summary statistics
        duration = (end_time - self.start_time).total_seconds()
        
        if self.snapshots:
            peak_memory = max(s.memory_mb for s in self.snapshots)
            peak_cpu = max(s.cpu_percent for s in self.snapshots)
            avg_memory = statistics.mean([s.memory_mb for s in self.snapshots])
            avg_cpu = statistics.mean([s.cpu_percent for s in self.snapshots])
        else:
            peak_memory = peak_cpu = avg_memory = avg_cpu = 0.0
        
        total_operations = sum(f.call_count for f in self.function_profiles.values())
        ops_per_second = total_operations / duration if duration > 0 else 0
        
        profile = SystemProfile(
            start_time=self.start_time,
            end_time=end_time,
            duration_seconds=duration,
            snapshots=self.snapshots.copy(),
            function_profiles=self.function_profiles.copy(),
            peak_memory_mb=peak_memory,
            peak_cpu_percent=peak_cpu,
            average_memory_mb=avg_memory,
            average_cpu_percent=avg_cpu,
            total_operations=total_operations,
            operations_per_second=ops_per_second
        )
        
        logger.info(f"📊 Performance profiling stopped. Duration: {duration:.2f}s, Operations: {total_operations}")
        return profile
    
    def profile_function(self, func_name: Optional[str] = None):
        """Decorator to profile function execution."""
        def decorator(func: Callable) -> Callable:
            name = func_name or f"{func.__module__}.{func.__name__}"
            
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                return await self._profile_execution(name, func, args, kwargs, is_async=True)
            
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                return self._profile_execution_sync(name, func, args, kwargs)
            
            # Return appropriate wrapper based on function type
            if hasattr(func, '__code__') and func.__code__.co_flags & 0x80:  # CO_COROUTINE
                return async_wrapper
            else:
                return sync_wrapper
        
        return decorator
    
    async def _profile_execution(self, name: str, func: Callable, args: tuple, kwargs: dict, is_async: bool = False):
        """Profile async function execution."""
        if not self.profile_functions:
            if is_async:
                return await func(*args, **kwargs)
            else:
                return func(*args, **kwargs)
        
        start_time = time.time()
        start_memory = psutil.virtual_memory().used / 1024 / 1024
        
        try:
            if is_async:
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            execution_time = time.time() - start_time
            memory_used = (psutil.virtual_memory().used / 1024 / 1024) - start_memory
            
            self._update_function_profile(name, execution_time, memory_used, success=True)
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            self._update_function_profile(name, execution_time, 0, success=False)
            raise e
    
    def _profile_execution_sync(self, name: str, func: Callable, args: tuple, kwargs: dict):
        """Profile synchronous function execution."""
        if not self.profile_functions:
            return func(*args, **kwargs)
        
        start_time = time.time()
        start_memory = psutil.virtual_memory().used / 1024 / 1024
        
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            memory_used = (psutil.virtual_memory().used / 1024 / 1024) - start_memory
            
            self._update_function_profile(name, execution_time, memory_used, success=True)
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            self._update_function_profile(name, execution_time, 0, success=False)
            raise e
    
    def _update_function_profile(self, name: str, execution_time: float, memory_used: float, success: bool):
        """Update function performance profile."""
        if name not in self.function_profiles:
            self.function_profiles[name] = FunctionProfile(function_name=name)
        
        profile = self.function_profiles[name]
        profile.call_count += 1
        profile.total_time += execution_time
        profile.last_call_time = execution_time
        profile.memory_usage_mb += memory_used
        
        if execution_time < profile.min_time:
            profile.min_time = execution_time
        if execution_time > profile.max_time:
            profile.max_time = execution_time
        
        profile.avg_time = profile.total_time / profile.call_count
        
        if not success:
            profile.error_count += 1
    
    def _monitor_system_performance(self):
        """Background thread to monitor system performance."""
        last_disk_io = psutil.disk_io_counters()
        last_network_io = psutil.net_io_counters()
        
        while self.is_profiling:
            try:
                # Basic system metrics
                cpu_percent = psutil.cpu_percent()
                memory = psutil.virtual_memory()
                
                # Disk I/O
                disk_io = psutil.disk_io_counters()
                disk_read_mb = (disk_io.read_bytes - last_disk_io.read_bytes) / 1024 / 1024
                disk_write_mb = (disk_io.write_bytes - last_disk_io.write_bytes) / 1024 / 1024
                last_disk_io = disk_io
                
                # Network I/O
                network_io = psutil.net_io_counters()
                net_sent_mb = (network_io.bytes_sent - last_network_io.bytes_sent) / 1024 / 1024
                net_recv_mb = (network_io.bytes_recv - last_network_io.bytes_recv) / 1024 / 1024
                last_network_io = network_io
                
                # GPU metrics (if available)
                gpu_memory_mb = None
                gpu_utilization = None
                if self.gpu_available:
                    try:
                        gpus = self.gpu_util.getGPUs()
                        if gpus:
                            gpu = gpus[0]  # Use first GPU
                            gpu_memory_mb = gpu.memoryUsed
                            gpu_utilization = gpu.load * 100
                    except Exception:
                        pass  # GPU monitoring failed
                
                # Create snapshot
                snapshot = PerformanceSnapshot(
                    timestamp=datetime.now(),
                    cpu_percent=cpu_percent,
                    memory_mb=memory.used / 1024 / 1024,
                    memory_percent=memory.percent,
                    disk_io_read_mb=disk_read_mb,
                    disk_io_write_mb=disk_write_mb,
                    network_sent_mb=net_sent_mb,
                    network_recv_mb=net_recv_mb,
                    gpu_memory_mb=gpu_memory_mb,
                    gpu_utilization=gpu_utilization
                )
                
                self.snapshots.append(snapshot)
                
                # Limit snapshot history
                if len(self.snapshots) > 1000:
                    self.snapshots = self.snapshots[-800:]  # Keep last 800 snapshots
                
            except Exception as e:
                logger.error(f"Performance monitoring error: {e}")
            
            time.sleep(self.sample_interval)
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current system performance metrics."""
        memory = psutil.virtual_memory()
        
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "cpu_percent": psutil.cpu_percent(),
            "memory_mb": memory.used / 1024 / 1024,
            "memory_percent": memory.percent,
            "available_memory_mb": memory.available / 1024 / 1024,
            "disk_usage": {
                "total_gb": psutil.disk_usage('/').total / 1024 / 1024 / 1024,
                "used_gb": psutil.disk_usage('/').used / 1024 / 1024 / 1024,
                "free_gb": psutil.disk_usage('/').free / 1024 / 1024 / 1024
            }
        }
        
        # Add GPU metrics if available
        if self.gpu_available:
            try:
                gpus = self.gpu_util.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    metrics["gpu"] = {
                        "memory_used_mb": gpu.memoryUsed,
                        "memory_total_mb": gpu.memoryTotal,
                        "utilization_percent": gpu.load * 100,
                        "temperature_c": gpu.temperature
                    }
            except Exception:
                pass
        
        return metrics
    
    def analyze_performance_bottlenecks(self, profile: SystemProfile) -> Dict[str, Any]:
        """Analyze performance profile to identify bottlenecks."""
        bottlenecks = {
            "cpu_bottleneck": False,
            "memory_bottleneck": False,
            "slow_functions": [],
            "high_error_functions": [],
            "recommendations": []
        }
        
        # CPU bottleneck detection
        if profile.average_cpu_percent > 80:
            bottlenecks["cpu_bottleneck"] = True
            bottlenecks["recommendations"].append("High CPU usage detected. Consider optimizing algorithms or scaling horizontally.")
        
        # Memory bottleneck detection
        if profile.peak_memory_mb > 1500:  # Arbitrary threshold
            bottlenecks["memory_bottleneck"] = True
            bottlenecks["recommendations"].append("High memory usage detected. Consider optimizing data structures or implementing pagination.")
        
        # Slow function identification
        for func_name, func_profile in profile.function_profiles.items():
            if func_profile.avg_time > 1.0:  # Functions taking > 1 second on average
                bottlenecks["slow_functions"].append({
                    "function": func_name,
                    "avg_time": func_profile.avg_time,
                    "max_time": func_profile.max_time,
                    "call_count": func_profile.call_count
                })
        
        # High error rate functions
        for func_name, func_profile in profile.function_profiles.items():
            error_rate = func_profile.error_count / func_profile.call_count if func_profile.call_count > 0 else 0
            if error_rate > 0.1:  # More than 10% error rate
                bottlenecks["high_error_functions"].append({
                    "function": func_name,
                    "error_rate": error_rate,
                    "error_count": func_profile.error_count,
                    "total_calls": func_profile.call_count
                })
        
        # Sort by impact
        bottlenecks["slow_functions"].sort(key=lambda x: x["avg_time"] * x["call_count"], reverse=True)
        bottlenecks["high_error_functions"].sort(key=lambda x: x["error_rate"], reverse=True)
        
        return bottlenecks
    
    def generate_performance_report(self, profile: SystemProfile, output_file: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive performance report."""
        bottlenecks = self.analyze_performance_bottlenecks(profile)
        
        report = {
            "profile_summary": {
                "duration_seconds": profile.duration_seconds,
                "total_operations": profile.total_operations,
                "operations_per_second": profile.operations_per_second,
                "peak_memory_mb": profile.peak_memory_mb,
                "peak_cpu_percent": profile.peak_cpu_percent,
                "average_memory_mb": profile.average_memory_mb,
                "average_cpu_percent": profile.average_cpu_percent
            },
            "function_performance": {
                name: {
                    "call_count": func.call_count,
                    "total_time": func.total_time,
                    "avg_time": func.avg_time,
                    "min_time": func.min_time,
                    "max_time": func.max_time,
                    "memory_usage_mb": func.memory_usage_mb,
                    "error_count": func.error_count
                }
                for name, func in profile.function_profiles.items()
            },
            "bottleneck_analysis": bottlenecks,
            "system_timeline": [
                {
                    "timestamp": snapshot.timestamp.isoformat(),
                    "cpu_percent": snapshot.cpu_percent,
                    "memory_mb": snapshot.memory_mb,
                    "gpu_utilization": snapshot.gpu_utilization
                }
                for snapshot in profile.snapshots[::10]  # Sample every 10th snapshot
            ]
        }
        
        # Save report if output file specified
        if output_file:
            try:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(output_path, 'w') as f:
                    json.dump(report, f, indent=2)
                
                logger.info(f"📄 Performance report saved to: {output_path}")
            except Exception as e:
                logger.error(f"Failed to save performance report: {e}")
        
        return report
    
    def compare_profiles(self, baseline: SystemProfile, current: SystemProfile) -> Dict[str, Any]:
        """Compare two performance profiles to identify regressions or improvements."""
        comparison = {
            "performance_change": {},
            "regression_detected": False,
            "improvement_detected": False,
            "recommendations": []
        }
        
        # Compare overall metrics
        metrics_comparison = {
            "operations_per_second": {
                "baseline": baseline.operations_per_second,
                "current": current.operations_per_second,
                "change_percent": ((current.operations_per_second - baseline.operations_per_second) / baseline.operations_per_second * 100) if baseline.operations_per_second > 0 else 0
            },
            "average_memory_mb": {
                "baseline": baseline.average_memory_mb,
                "current": current.average_memory_mb,
                "change_percent": ((current.average_memory_mb - baseline.average_memory_mb) / baseline.average_memory_mb * 100) if baseline.average_memory_mb > 0 else 0
            },
            "average_cpu_percent": {
                "baseline": baseline.average_cpu_percent,
                "current": current.average_cpu_percent,
                "change_percent": ((current.average_cpu_percent - baseline.average_cpu_percent) / baseline.average_cpu_percent * 100) if baseline.average_cpu_percent > 0 else 0
            }
        }
        
        comparison["performance_change"] = metrics_comparison
        
        # Detect regressions (significant performance decrease)
        if metrics_comparison["operations_per_second"]["change_percent"] < -10:
            comparison["regression_detected"] = True
            comparison["recommendations"].append("Throughput regression detected. Investigate recent changes.")
        
        if metrics_comparison["average_memory_mb"]["change_percent"] > 20:
            comparison["regression_detected"] = True
            comparison["recommendations"].append("Memory usage regression detected. Check for memory leaks.")
        
        # Detect improvements
        if metrics_comparison["operations_per_second"]["change_percent"] > 10:
            comparison["improvement_detected"] = True
            comparison["recommendations"].append("Throughput improvement detected. Good optimization work!")
        
        return comparison

# Example usage and testing
if __name__ == "__main__":
    async def test_performance_profiler():
        """Test the performance profiler."""
        profiler = PerformanceProfiler(sample_interval=0.1)
        
        # Start profiling
        profiler.start_profiling("test_profile")
        
        # Simulate some work
        @profiler.profile_function("test_function")
        async def test_function(duration: float):
            await asyncio.sleep(duration)
            return "completed"
        
        # Run test functions
        for i in range(5):
            await test_function(0.1)
        
        # Stop profiling
        profile = profiler.stop_profiling()
        
        # Generate report
        report = profiler.generate_performance_report(profile)
        
        print("Performance Profile Results:")
        print(f"Duration: {profile.duration_seconds:.2f}s")
        print(f"Operations: {profile.total_operations}")
        print(f"Ops/sec: {profile.operations_per_second:.2f}")
        print(f"Peak Memory: {profile.peak_memory_mb:.1f} MB")
        print(f"Peak CPU: {profile.peak_cpu_percent:.1f}%")
    
    import asyncio
    asyncio.run(test_performance_profiler())
