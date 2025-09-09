#!/usr/bin/env python3
"""
Integration Testing Suite for Complete Legal RAG System

Tests the integration of all pipeline components:
- Retrieval and generation chain integration
- Query processing workflow
- Error handling and fallback mechanisms
- System monitoring and logging
"""

import asyncio
import time
import logging
from pathlib import Path
import sys
import os

# Add src to path for proper imports
current_dir = Path(__file__).parent
src_dir = current_dir.parent
root_dir = src_dir.parent
sys.path.insert(0, str(root_dir))

from src.pipeline.integration_manager import LegalRAGIntegrationManager, IntegratedRequest, IntegrationMode
from src.pipeline.query_workflow import QueryWorkflowProcessor
from src.pipeline.error_handler import ErrorHandler
from src.pipeline.system_monitor import ComprehensiveMonitor

logger = logging.getLogger(__name__)

class IntegrationTestSuite:
    """Complete integration test suite for Legal RAG system."""
    
    def __init__(self):
        """Initialize test suite."""
        self.test_results = []
        
        # Initialize components
        self.integration_manager = None
        self.query_processor = None
        self.error_handler = None
        self.monitor = None
    
    async def setup_components(self):
        """Set up all system components for testing."""
        print("🔧 Setting up system components...")
        
        # Initialize integration manager
        self.integration_manager = LegalRAGIntegrationManager(
            mode=IntegrationMode.TESTING,
            enable_monitoring=True
        )
        
        # Initialize query processor
        self.query_processor = QueryWorkflowProcessor()
        
        # Initialize error handler
        self.error_handler = ErrorHandler(enable_circuit_breaker=True)
        
        # Initialize comprehensive monitor
        self.monitor = ComprehensiveMonitor(
            monitoring_interval=5.0,
            log_file="test_logs/integration_test.jsonl",
            enable_alerts=True
        )
        
        # Start monitoring
        self.monitor.start()
        
        print("✅ All components initialized successfully")
    
    async def test_query_processing_workflow(self):
        """Test 1: Query processing workflow."""
        print("\n📋 Test 1: Query Processing Workflow")
        print("-" * 40)
        
        test_queries = [
            "What are the constitutional protections under the First Amendment?",
            "How to file a trademark application with USPTO?",
            "Employment contract non-compete clause enforceability",
            "Criminal procedure rights during police interrogation"
        ]
        
        workflow_results = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 Processing Query {i}: {query[:50]}...")
            
            try:
                start_time = time.time()
                processed_query = await self.query_processor.process_query(query)
                processing_time = time.time() - start_time
                
                result = {
                    "query": query,
                    "type": processed_query.query_type.value,
                    "domain": processed_query.domain.value,
                    "complexity": processed_query.complexity.value,
                    "strategy": processed_query.strategy.value,
                    "tier": processed_query.routing_tier,
                    "confidence": processed_query.confidence,
                    "processing_time": processing_time,
                    "success": True
                }
                
                workflow_results.append(result)
                
                print(f"   ✅ Success: {processed_query.domain.value}/{processed_query.complexity.value}")
                print(f"   📊 Confidence: {processed_query.confidence:.2f}")
                print(f"   ⏱️ Time: {processing_time:.3f}s")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
                workflow_results.append({
                    "query": query,
                    "success": False,
                    "error": str(e)
                })
        
        self.test_results.append({
            "test_name": "query_processing_workflow",
            "results": workflow_results,
            "success_rate": sum(1 for r in workflow_results if r.get("success", False)) / len(workflow_results)
        })
        
        print(f"\n📊 Workflow Test Summary:")
        print(f"   Success Rate: {self.test_results[-1]['success_rate']:.2%}")
        print(f"   Avg Processing Time: {sum(r.get('processing_time', 0) for r in workflow_results) / len(workflow_results):.3f}s")
    
    async def test_integration_pipeline(self):
        """Test 2: End-to-end integration pipeline."""
        print("\n🔗 Test 2: Integration Pipeline")
        print("-" * 40)
        
        test_requests = [
            {
                "query": "What are my rights if fired without cause?",
                "domain": "employment",
                "description": "Employment law question"
            },
            {
                "query": "How to appeal a criminal conviction?",
                "domain": "criminal",
                "description": "Criminal procedure question"
            },
            {
                "query": "Contract interpretation rules and standards",
                "domain": "contract",
                "description": "Contract law question"
            }
        ]
        
        pipeline_results = []
        
        for i, test_case in enumerate(test_requests, 1):
            print(f"\n🔍 Pipeline Test {i}: {test_case['description']}")
            print(f"   Query: {test_case['query']}")
            
            try:
                request = IntegratedRequest(
                    query=test_case['query'],
                    legal_domain=test_case['domain'],
                    mode=IntegrationMode.TESTING,
                    max_tokens=500,
                    timeout_seconds=30
                )
                
                start_time = time.time()
                response = await self.integration_manager.process_query(request)
                total_time = time.time() - start_time
                
                result = {
                    "description": test_case['description'],
                    "query": test_case['query'],
                    "response_length": len(response.response_text),
                    "stages_completed": len(response.processing_stages),
                    "fallback_used": response.fallback_used,
                    "errors": len(response.errors),
                    "warnings": len(response.warnings),
                    "total_time": total_time,
                    "success": bool(response.response_text and len(response.response_text) > 50)  # Success if we get a reasonable response
                }
                
                pipeline_results.append(result)
                
                print(f"   ✅ Success: {result['success']}")
                print(f"   📝 Response Length: {result['response_length']} chars")
                print(f"   🔄 Stages: {result['stages_completed']}")
                print(f"   ⚠️ Warnings: {result['warnings']}")
                print(f"   ❌ Errors: {result['errors']}")
                print(f"   ⏱️ Time: {total_time:.3f}s")
                
                if response.response_text:
                    print(f"   📄 Preview: {response.response_text[:100]}...")
                
            except Exception as e:
                print(f"   ❌ Pipeline Error: {e}")
                pipeline_results.append({
                    "description": test_case['description'],
                    "success": False,
                    "error": str(e)
                })
        
        self.test_results.append({
            "test_name": "integration_pipeline",
            "results": pipeline_results,
            "success_rate": sum(1 for r in pipeline_results if r.get("success", False)) / len(pipeline_results)
        })
        
        print(f"\n📊 Pipeline Test Summary:")
        print(f"   Success Rate: {self.test_results[-1]['success_rate']:.2%}")
        print(f"   Avg Response Length: {sum(r.get('response_length', 0) for r in pipeline_results) / len(pipeline_results):.0f} chars")
    
    async def test_error_handling(self):
        """Test 3: Error handling and fallback mechanisms."""
        print("\n🛡️ Test 3: Error Handling & Fallbacks")
        print("-" * 40)
        
        error_scenarios = [
            {
                "error": ConnectionError("Database connection lost"),
                "component": "vector_db",
                "stage": "retrieval",
                "description": "Database connection error"
            },
            {
                "error": TimeoutError("Request timeout after 30 seconds"),
                "component": "llm_model",
                "stage": "generation",
                "description": "Generation timeout error"
            },
            {
                "error": MemoryError("Out of GPU memory"),
                "component": "model_inference",
                "stage": "generation",
                "description": "Resource exhaustion error"
            },
            {
                "error": ValueError("Invalid safety filter response"),
                "component": "safety_filter",
                "stage": "validation",
                "description": "Safety validation error"
            }
        ]
        
        error_results = []
        
        for i, scenario in enumerate(error_scenarios, 1):
            print(f"\n🔍 Error Test {i}: {scenario['description']}")
            
            try:
                # Mock function for fallback testing
                async def mock_function(*args, **kwargs):
                    return f"Mock recovery response for scenario {i}"
                
                recovery_successful, result = await self.error_handler.handle_error(
                    error=scenario["error"],
                    component=scenario["component"],
                    stage=scenario["stage"],
                    query=f"test query {i}",
                    request_id=f"test_req_{i}",
                    original_function=mock_function
                )
                
                error_result = {
                    "description": scenario['description'],
                    "error_type": type(scenario['error']).__name__,
                    "recovery_successful": recovery_successful,
                    "has_result": bool(result),
                    "result_preview": str(result)[:100] if result else None
                }
                
                error_results.append(error_result)
                
                print(f"   {'✅' if recovery_successful else '❌'} Recovery: {recovery_successful}")
                if result:
                    print(f"   📄 Result: {str(result)[:80]}...")
                
            except Exception as e:
                print(f"   ❌ Error handling failed: {e}")
                error_results.append({
                    "description": scenario['description'],
                    "recovery_successful": False,
                    "error": str(e)
                })
        
        recovery_rate = sum(1 for r in error_results if r.get("recovery_successful", False)) / len(error_results)
        
        self.test_results.append({
            "test_name": "error_handling",
            "results": error_results,
            "recovery_rate": recovery_rate,
            "success": recovery_rate >= 0.8  # Mark as successful if recovery rate is 80% or higher
        })
        
        print(f"\n📊 Error Handling Summary:")
        print(f"   Recovery Rate: {self.test_results[-1]['recovery_rate']:.2%}")
        
        # Check component health
        health_status = self.error_handler.get_component_health()
        print(f"   Components Monitored: {len(health_status)}")
        
        # Reset component health after error tests (these were artificial test scenarios)
        if hasattr(self.error_handler, 'reset_component_health'):
            self.error_handler.reset_component_health()
    
    async def test_system_monitoring(self):
        """Test 4: System monitoring and logging."""
        print("\n📊 Test 4: System Monitoring")
        print("-" * 40)
        
        # Record some test metrics
        for i in range(10):
            self.monitor.record_metric(f"test_metric_{i % 3}", i * 1.5, component="test_component")
            
            # Log some queries
            self.monitor.log_query(
                query=f"Test monitoring query {i}",
                response=f"Test response {i}" * 10,
                processing_time=0.1 + i * 0.05,
                retrieval_time=0.05,
                generation_time=0.05,
                confidence_score=0.7 + i * 0.02,
                safety_score=0.9,
                domain="test",
                complexity="simple",
                query_type="factual",
                success=i % 4 != 0,  # Some failures for testing
                fallback_used=i % 5 == 0
            )
            
            await asyncio.sleep(0.1)
        
        # Get system health report
        health_report = self.monitor.get_system_health()
        
        monitoring_result = {
            "monitoring_active": health_report.get("monitoring_active", False),
            "queries_logged": health_report.get("query_analytics", {}).get("total_queries", 0),
            "success_rate": health_report.get("query_analytics", {}).get("success_rate", 0),
            "avg_processing_time": health_report.get("query_analytics", {}).get("avg_processing_time", 0),
            "active_alerts": len(health_report.get("active_alerts", [])),
            "has_performance_data": bool(health_report.get("system_performance"))
        }
        
        self.test_results.append({
            "test_name": "system_monitoring",
            "results": monitoring_result,
            "success": monitoring_result["monitoring_active"] and monitoring_result["queries_logged"] > 0
        })
        
        print(f"   ✅ Monitoring Active: {monitoring_result['monitoring_active']}")
        print(f"   📝 Queries Logged: {monitoring_result['queries_logged']}")
        print(f"   📊 Success Rate: {monitoring_result['success_rate']:.2%}")
        print(f"   ⏱️ Avg Processing Time: {monitoring_result['avg_processing_time']:.3f}s")
        print(f"   🚨 Active Alerts: {monitoring_result['active_alerts']}")
        print(f"   💻 Has Performance Data: {monitoring_result['has_performance_data']}")
    
    async def run_all_tests(self):
        """Run the complete integration test suite."""
        print("🚀 LEGAL RAG SYSTEM - INTEGRATION TEST SUITE")
        print("=" * 60)
        
        try:
            # Setup
            await self.setup_components()
            
            # Run all tests
            await self.test_query_processing_workflow()
            await self.test_integration_pipeline()
            await self.test_error_handling()
            await self.test_system_monitoring()
            
            # Generate final report
            await self.generate_final_report()
            
        except Exception as e:
            print(f"\n❌ Critical error in test suite: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Cleanup
            await self.cleanup_components()
    
    async def generate_final_report(self):
        """Generate comprehensive test report."""
        print("\n📋 FINAL INTEGRATION TEST REPORT")
        print("=" * 50)
        
        total_tests = len(self.test_results)
        successful_tests = sum(1 for test in self.test_results if test.get("success", test.get("success_rate", 0) > 0.5))
        
        print(f"\n📊 Overall Test Results:")
        print(f"   Total Tests: {total_tests}")
        print(f"   Successful Tests: {successful_tests}")
        print(f"   Success Rate: {successful_tests / total_tests:.2%}")
        
        print(f"\n📈 Test Breakdown:")
        for test in self.test_results:
            test_name = test["test_name"].replace("_", " ").title()
            if "success_rate" in test:
                status = f"{test['success_rate']:.2%}"
                success_indicator = "✅" if test["success_rate"] >= 0.7 else "⚠️" if test["success_rate"] >= 0.5 else "❌"
            else:
                status = "✅ PASS" if test.get("success", False) else "❌ FAIL"
                success_indicator = "✅" if test.get("success", False) else "❌"
            
            print(f"   {success_indicator} {test_name}: {status}")
        
        # System status summary
        if self.monitor:
            health_report = self.monitor.get_system_health()
            print(f"\n💻 System Status:")
            print(f"   Monitoring: {'🟢 Active' if health_report.get('monitoring_active') else '🔴 Inactive'}")
            print(f"   Alerts: {len(health_report.get('active_alerts', []))} active")
            
            if health_report.get("query_analytics"):
                analytics = health_report["query_analytics"]
                print(f"   Queries Processed: {analytics.get('total_queries', 0)}")
                print(f"   Query Success Rate: {analytics.get('success_rate', 0):.2%}")
        
        # Component health
        if self.error_handler:
            component_health = self.error_handler.get_component_health()
            print(f"\n🏥 Component Health:")
            for component, health in component_health.items():
                status_icon = {"healthy": "🟢", "degraded": "🟡", "failing": "🔴"}.get(health.get("status", "unknown"), "⚪")
                print(f"   {status_icon} {component}: {health.get('status', 'unknown')} (errors: {health.get('error_count', 0)})")
        
        print(f"\n🎯 Integration Test Conclusion:")
        if successful_tests / total_tests >= 0.8:
            print("   ✅ EXCELLENT: System integration is highly successful!")
            print("   🚀 Ready for production deployment with monitoring.")
        elif successful_tests / total_tests >= 0.6:
            print("   ⚠️ GOOD: System integration is mostly successful.")
            print("   🔧 Some areas need attention before production.")
        else:
            print("   ❌ NEEDS WORK: System integration requires improvements.")
            print("   🛠️ Address failing components before deployment.")
    
    async def cleanup_components(self):
        """Clean up test components."""
        print("\n🧹 Cleaning up test components...")
        
        if self.monitor:
            self.monitor.stop()
        
        print("✅ Cleanup completed")

# Main execution
async def main():
    """Run the complete integration test suite."""
    test_suite = IntegrationTestSuite()
    await test_suite.run_all_tests()

if __name__ == "__main__":
    asyncio.run(main())
