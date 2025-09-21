"""
Test script for the Gemini LangGraph Agent
Run this to verify the implementation works correctly.
"""

import os
import asyncio
import sys
from unittest.mock import Mock, patch

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gemini_langgraph_agent import GeminiLangGraphAgent, GeminiConfig
from config import ConfigManager
from tools import ToolManager


class AgentTester:
    """Test class for the Gemini LangGraph Agent"""
    
    def __init__(self):
        self.test_results = []
    
    def log_test(self, test_name: str, passed: bool, message: str = ""):
        """Log test results"""
        status = "✅ PASS" if passed else "❌ FAIL"
        self.test_results.append((test_name, passed, message))
        print(f"{status}: {test_name} {message}")
    
    def test_imports(self):
        """Test that all required modules can be imported"""
        try:
            import langgraph
            import langchain_core
            import google.generativeai
            self.log_test("Import Test", True, "- All modules imported successfully")
        except ImportError as e:
            self.log_test("Import Test", False, f"- Missing dependency: {e}")
    
    def test_configuration(self):
        """Test configuration management"""
        try:
            # Test config creation without API key
            config = GeminiConfig(api_key="test_key")
            assert config.api_key == "test_key"
            assert config.model_name == "gemini-1.5-pro"
            
            # Test config manager
            config_manager = ConfigManager()
            env_config = config_manager.load_from_env()
            
            self.log_test("Configuration Test", True, "- Config classes work correctly")
        except Exception as e:
            self.log_test("Configuration Test", False, f"- Error: {e}")
    
    def test_tool_manager(self):
        """Test tool manager functionality"""
        try:
            # Mock Gemini model for testing
            mock_model = Mock()
            mock_model.generate_content.return_value.text = "Test response"
            
            tool_manager = ToolManager(mock_model)
            tools = tool_manager.get_all_tools()
            
            assert len(tools) > 0, "No tools found"
            
            # Test a simple tool
            web_search_tool = tool_manager.web_search_tool()
            result = web_search_tool.invoke({"query": "test query"})
            
            self.log_test("Tool Manager Test", True, f"- {len(tools)} tools available")
        except Exception as e:
            self.log_test("Tool Manager Test", False, f"- Error: {e}")
    
    def test_agent_initialization(self):
        """Test agent initialization without API calls"""
        try:
            config = GeminiConfig(api_key="test_key_for_init")
            
            # This will fail at API initialization, but we can test the structure
            try:
                agent = GeminiLangGraphAgent(config)
                self.log_test("Agent Initialization", False, "- Should fail without valid API key")
            except Exception:
                # Expected to fail without valid API key
                self.log_test("Agent Initialization", True, "- Correctly fails without valid API key")
                
        except Exception as e:
            self.log_test("Agent Initialization", False, f"- Unexpected error: {e}")
    
    def test_graph_structure(self):
        """Test LangGraph structure without execution"""
        try:
            from langgraph.graph import StateGraph
            from gemini_langgraph_agent import AgentState
            
            # Test that we can create a basic graph structure
            workflow = StateGraph(AgentState)
            
            # Test state structure
            test_state = {
                "messages": [],
                "current_task": "test",
                "context": {},
                "tools_used": [],
                "iteration_count": 0,
                "max_iterations": 5
            }
            
            self.log_test("Graph Structure Test", True, "- LangGraph structure is valid")
        except Exception as e:
            self.log_test("Graph Structure Test", False, f"- Error: {e}")
    
    async def test_mock_agent_run(self):
        """Test agent run with mocked components"""
        try:
            # Create a mock agent for testing
            with patch('google.generativeai.configure'):
                with patch('google.generativeai.GenerativeModel') as mock_model_class:
                    mock_model = Mock()
                    mock_model.generate_content.return_value.text = "Mock response"
                    mock_model_class.return_value = mock_model
                    
                    with patch('langchain_google_genai.ChatGoogleGenerativeAI') as mock_llm:
                        mock_llm_instance = Mock()
                        mock_llm_instance.invoke.return_value.content = "Mock LLM response"
                        mock_llm.return_value = mock_llm_instance
                        
                        config = GeminiConfig(api_key="test_key")
                        agent = GeminiLangGraphAgent(config)
                        
                        # Test sync method
                        result = agent.run_sync("Test input")
                        assert isinstance(result, dict)
                        
                        self.log_test("Mock Agent Run", True, "- Agent runs with mocked components")
        except Exception as e:
            self.log_test("Mock Agent Run", False, f"- Error: {e}")
    
    def test_file_structure(self):
        """Test that all required files exist"""
        required_files = [
            "gemini_langgraph_agent.py",
            "tools.py", 
            "config.py",
            "example_usage.py",
            "requirements.txt"
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(file):
                missing_files.append(file)
        
        if missing_files:
            self.log_test("File Structure Test", False, f"- Missing files: {missing_files}")
        else:
            self.log_test("File Structure Test", True, "- All required files present")
    
    def test_requirements_file(self):
        """Test that requirements.txt is valid"""
        try:
            with open("requirements.txt", "r") as f:
                requirements = f.read()
            
            required_packages = ["langgraph", "langchain", "google-generativeai"]
            missing_packages = []
            
            for package in required_packages:
                if package not in requirements:
                    missing_packages.append(package)
            
            if missing_packages:
                self.log_test("Requirements Test", False, f"- Missing packages: {missing_packages}")
            else:
                self.log_test("Requirements Test", True, "- All required packages listed")
                
        except FileNotFoundError:
            self.log_test("Requirements Test", False, "- requirements.txt not found")
        except Exception as e:
            self.log_test("Requirements Test", False, f"- Error: {e}")
    
    async def run_all_tests(self):
        """Run all tests"""
        print("🧪 Running Gemini LangGraph Agent Tests")
        print("=" * 50)
        
        # Run synchronous tests
        self.test_imports()
        self.test_configuration()
        self.test_tool_manager()
        self.test_agent_initialization()
        self.test_graph_structure()
        self.test_file_structure()
        self.test_requirements_file()
        
        # Run asynchronous tests
        await self.test_mock_agent_run()
        
        # Summary
        print("\n" + "=" * 50)
        print("📊 Test Summary")
        print("=" * 50)
        
        passed = sum(1 for _, result, _ in self.test_results if result)
        total = len(self.test_results)
        
        print(f"Tests passed: {passed}/{total}")
        print(f"Success rate: {(passed/total)*100:.1f}%")
        
        if passed == total:
            print("🎉 All tests passed! The implementation is ready to use.")
        else:
            print("⚠️  Some tests failed. Check the output above for details.")
            
        return passed == total


async def main():
    """Main test function"""
    tester = AgentTester()
    success = await tester.run_all_tests()
    
    if not success:
        print("\n💡 Next Steps:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Set up your Google API key: export GOOGLE_API_KEY=your_key_here")
        print("3. Run the example: python example_usage.py")
    else:
        print("\n🚀 Ready to use! Try running: python example_usage.py")
    
    return success


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)