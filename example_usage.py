"""
Example usage of the Gemini LangGraph Agent
This script demonstrates various ways to use the agent in different scenarios.
"""

import os
import asyncio
import logging
from typing import Dict, Any

from gemini_langgraph_agent import GeminiLangGraphAgent, GeminiConfig
from config import ConfigManager, DEFAULT_AGENT_CONFIG
from tools import ToolManager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentDemo:
    """Demonstration class for the Gemini LangGraph Agent"""
    
    def __init__(self):
        self.agent = None
        self.setup_agent()
    
    def setup_agent(self):
        """Initialize the agent with configuration"""
        try:
            # Load configuration from environment
            config_manager = ConfigManager()
            gemini_config = config_manager.create_gemini_config()
            
            # Create agent
            self.agent = GeminiLangGraphAgent(gemini_config)
            logger.info("Agent initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize agent: {e}")
            # Fallback configuration for demo
            api_key = input("Please enter your Google API key: ")
            gemini_config = GeminiConfig(api_key=api_key)
            self.agent = GeminiLangGraphAgent(gemini_config)
    
    async def demo_basic_conversation(self):
        """Demonstrate basic conversation capabilities"""
        print("\n=== Basic Conversation Demo ===")
        
        conversations = [
            "Hello! Can you introduce yourself?",
            "What are your main capabilities?",
            "How do you work with LangGraph?"
        ]
        
        for user_input in conversations:
            print(f"\nUser: {user_input}")
            
            result = await self.agent.run_agent(user_input)
            print(f"Agent: {result['response']}")
            print(f"Tools used: {result['tools_used']}")
            print(f"Iterations: {result['iterations']}")
    
    async def demo_text_analysis(self):
        """Demonstrate text analysis capabilities"""
        print("\n=== Text Analysis Demo ===")
        
        sample_text = """
        The new AI technology is revolutionizing how we work and communicate. 
        Companies like Google, Microsoft, and OpenAI are leading the charge in 
        developing more sophisticated language models. However, there are concerns 
        about privacy, job displacement, and the ethical implications of AI advancement.
        """
        
        user_input = f"Please analyze this text for sentiment, entities, and key topics: {sample_text}"
        
        print(f"User: Analyzing sample text...")
        result = await self.agent.run_agent(user_input, task="text_analysis")
        
        print(f"Agent: {result['response']}")
        print(f"Tools used: {result['tools_used']}")
    
    async def demo_code_generation(self):
        """Demonstrate code generation capabilities"""
        print("\n=== Code Generation Demo ===")
        
        coding_tasks = [
            "Create a Python function to implement binary search",
            "Write a JavaScript function to validate email addresses",
            "Generate a Python class for managing a simple todo list"
        ]
        
        for task in coding_tasks:
            print(f"\nUser: {task}")
            
            result = await self.agent.run_agent(task, task="code_generation")
            print(f"Agent: {result['response'][:500]}...")  # Truncate for demo
            print(f"Tools used: {result['tools_used']}")
    
    async def demo_research_and_summary(self):
        """Demonstrate research and summarization capabilities"""
        print("\n=== Research and Summary Demo ===")
        
        research_query = "Research the latest developments in quantum computing and provide a summary"
        
        print(f"User: {research_query}")
        result = await self.agent.run_agent(research_query, task="research")
        
        print(f"Agent: {result['response']}")
        print(f"Tools used: {result['tools_used']}")
    
    async def demo_memory_usage(self):
        """Demonstrate memory and context management"""
        print("\n=== Memory Usage Demo ===")
        
        memory_tasks = [
            "Remember that my favorite programming language is Python",
            "Store the fact that I'm working on an AI chatbot project",
            "What do you remember about my preferences?",
            "What projects am I working on?"
        ]
        
        for task in memory_tasks:
            print(f"\nUser: {task}")
            
            result = await self.agent.run_agent(task, task="memory_management")
            print(f"Agent: {result['response']}")
            print(f"Tools used: {result['tools_used']}")
    
    async def demo_multi_step_task(self):
        """Demonstrate complex multi-step task handling"""
        print("\n=== Multi-Step Task Demo ===")
        
        complex_task = """
        I need help with a data analysis project. Here's what I need:
        1. Analyze this dataset description: "Sales data from 2023 with columns: date, product, quantity, price, customer_id"
        2. Suggest appropriate Python libraries for analysis
        3. Generate sample code for data visualization
        4. Recommend statistical tests to perform
        """
        
        print(f"User: {complex_task}")
        
        result = await self.agent.run_agent(complex_task, task="data_analysis_project")
        print(f"Agent: {result['response']}")
        print(f"Tools used: {result['tools_used']}")
        print(f"Iterations: {result['iterations']}")
    
    async def demo_interactive_session(self):
        """Demonstrate interactive session capabilities"""
        print("\n=== Interactive Session Demo ===")
        print("Type 'quit' to exit the interactive session")
        
        session_context = {
            "session_id": "demo_session",
            "user_preferences": {},
            "conversation_topic": "general"
        }
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("Agent: Goodbye! Thanks for the conversation.")
                    break
                
                if not user_input:
                    continue
                
                result = await self.agent.run_agent(
                    user_input, 
                    context=session_context
                )
                
                print(f"Agent: {result['response']}")
                
                # Update context with conversation
                session_context = result.get('context', session_context)
                
            except KeyboardInterrupt:
                print("\nAgent: Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def demo_synchronous_usage(self):
        """Demonstrate synchronous usage of the agent"""
        print("\n=== Synchronous Usage Demo ===")
        
        sync_tasks = [
            "What's the weather like today?",
            "Explain quantum entanglement in simple terms",
            "Generate a haiku about artificial intelligence"
        ]
        
        for task in sync_tasks:
            print(f"\nUser: {task}")
            
            # Using synchronous wrapper
            result = self.agent.run_sync(task)
            print(f"Agent: {result['response']}")
            print(f"Tools used: {result['tools_used']}")
    
    async def run_all_demos(self):
        """Run all demonstration scenarios"""
        print("🤖 Gemini LangGraph Agent Demonstration")
        print("=" * 50)
        
        demos = [
            ("Basic Conversation", self.demo_basic_conversation),
            ("Text Analysis", self.demo_text_analysis),
            ("Code Generation", self.demo_code_generation),
            ("Research & Summary", self.demo_research_and_summary),
            ("Memory Usage", self.demo_memory_usage),
            ("Multi-Step Task", self.demo_multi_step_task),
        ]
        
        for demo_name, demo_func in demos:
            try:
                print(f"\n{'='*20} {demo_name} {'='*20}")
                await demo_func()
                print(f"✅ {demo_name} completed successfully")
            except Exception as e:
                print(f"❌ {demo_name} failed: {e}")
                logger.error(f"Demo {demo_name} failed", exc_info=True)
        
        # Synchronous demo
        print(f"\n{'='*20} Synchronous Usage {'='*20}")
        try:
            self.demo_synchronous_usage()
            print("✅ Synchronous Usage completed successfully")
        except Exception as e:
            print(f"❌ Synchronous Usage failed: {e}")
    
    async def run_interactive_demo(self):
        """Run interactive demonstration"""
        await self.demo_interactive_session()


async def main():
    """Main function to run demonstrations"""
    print("Gemini LangGraph Agent - Example Usage")
    print("=====================================")
    
    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  Warning: GOOGLE_API_KEY environment variable not set")
        print("You'll be prompted to enter it manually")
    
    try:
        demo = AgentDemo()
        
        # Ask user what they want to demo
        print("\nAvailable demos:")
        print("1. Run all automated demos")
        print("2. Interactive session")
        print("3. Exit")
        
        choice = input("\nSelect an option (1-3): ").strip()
        
        if choice == "1":
            await demo.run_all_demos()
        elif choice == "2":
            await demo.run_interactive_demo()
        elif choice == "3":
            print("Goodbye!")
        else:
            print("Invalid choice. Running all demos...")
            await demo.run_all_demos()
    
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"❌ Demo failed: {e}")


if __name__ == "__main__":
    # Set up environment variables if needed
    if not os.getenv("GOOGLE_API_KEY"):
        print("To run this demo, you need to set the GOOGLE_API_KEY environment variable")
        print("You can do this by:")
        print("1. Creating a .env file with: GOOGLE_API_KEY=your_api_key_here")
        print("2. Or setting it in your shell: export GOOGLE_API_KEY=your_api_key_here")
        print("3. Or you'll be prompted to enter it when running the demo")
    
    asyncio.run(main())