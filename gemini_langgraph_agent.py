"""
Google Gemini API Integration with LangGraph Agentic Mode
This module implements an agentic approach using LangGraph to interact with Google's Gemini API.
"""

import os
import json
from typing import Dict, List, Any, Optional, TypedDict, Annotated
from dataclasses import dataclass
import asyncio
from datetime import datetime

# LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langgraph.checkpoint.memory import MemorySaver

# LangChain imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Google AI imports
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold


class AgentState(TypedDict):
    """State definition for the LangGraph agent"""
    messages: Annotated[List[BaseMessage], "The conversation messages"]
    current_task: Optional[str]
    context: Dict[str, Any]
    tools_used: List[str]
    iteration_count: int
    max_iterations: int


@dataclass
class GeminiConfig:
    """Configuration for Gemini API"""
    api_key: str
    model_name: str = "gemini-1.5-pro"
    temperature: float = 0.7
    max_output_tokens: int = 2048
    top_p: float = 0.8
    top_k: int = 40


class GeminiLangGraphAgent:
    """
    Agentic implementation using Google Gemini API with LangGraph
    """
    
    def __init__(self, config: GeminiConfig):
        self.config = config
        self.setup_gemini()
        self.setup_langchain_model()
        self.setup_tools()
        self.setup_graph()
    
    def setup_gemini(self):
        """Initialize Google Gemini API"""
        genai.configure(api_key=self.config.api_key)
        
        # Configure safety settings
        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        }
        
        # Initialize the model
        self.gemini_model = genai.GenerativeModel(
            model_name=self.config.model_name,
            safety_settings=self.safety_settings
        )
    
    def setup_langchain_model(self):
        """Setup LangChain Gemini model"""
        self.llm = ChatGoogleGenerativeAI(
            model=self.config.model_name,
            google_api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            top_p=self.config.top_p,
            top_k=self.config.top_k
        )
    
    def setup_tools(self):
        """Setup tools for the agent"""
        
        @tool
        def web_search(query: str) -> str:
            """Search the web for information"""
            # Placeholder for web search functionality
            return f"Web search results for: {query}"
        
        @tool
        def analyze_text(text: str) -> Dict[str, Any]:
            """Analyze text for sentiment, entities, and key topics"""
            # Use Gemini for text analysis
            prompt = f"""
            Analyze the following text and provide:
            1. Sentiment (positive, negative, neutral)
            2. Key entities mentioned
            3. Main topics
            4. Summary
            
            Text: {text}
            
            Provide response in JSON format.
            """
            
            try:
                response = self.gemini_model.generate_content(prompt)
                return {"analysis": response.text}
            except Exception as e:
                return {"error": str(e)}
        
        @tool
        def generate_content(topic: str, content_type: str = "article") -> str:
            """Generate content on a given topic"""
            prompt = f"""
            Generate a {content_type} about {topic}.
            Make it informative, engaging, and well-structured.
            """
            
            try:
                response = self.gemini_model.generate_content(prompt)
                return response.text
            except Exception as e:
                return f"Error generating content: {str(e)}"
        
        @tool
        def code_assistant(task: str, language: str = "python") -> str:
            """Help with coding tasks"""
            prompt = f"""
            Help with this coding task in {language}:
            {task}
            
            Provide clean, well-commented code with explanations.
            """
            
            try:
                response = self.gemini_model.generate_content(prompt)
                return response.text
            except Exception as e:
                return f"Error with code assistance: {str(e)}"
        
        @tool
        def memory_store(key: str, value: str) -> str:
            """Store information in memory for later use"""
            if not hasattr(self, 'memory'):
                self.memory = {}
            self.memory[key] = {
                "value": value,
                "timestamp": datetime.now().isoformat()
            }
            return f"Stored {key} in memory"
        
        @tool
        def memory_retrieve(key: str) -> str:
            """Retrieve information from memory"""
            if not hasattr(self, 'memory'):
                return "No memory initialized"
            
            if key in self.memory:
                return f"Retrieved {key}: {self.memory[key]['value']}"
            else:
                return f"Key {key} not found in memory"
        
        self.tools = [
            web_search,
            analyze_text,
            generate_content,
            code_assistant,
            memory_store,
            memory_retrieve
        ]
        
        self.tool_executor = ToolExecutor(self.tools)
    
    def setup_graph(self):
        """Setup the LangGraph workflow"""
        
        def agent_node(state: AgentState) -> AgentState:
            """Main agent reasoning node"""
            messages = state["messages"]
            current_task = state.get("current_task", "")
            context = state.get("context", {})
            
            # Create system prompt for agentic behavior
            system_prompt = """
            You are an intelligent agent powered by Google's Gemini AI. You can:
            1. Analyze and understand complex requests
            2. Break down tasks into manageable steps
            3. Use available tools to gather information and perform actions
            4. Provide thoughtful, comprehensive responses
            5. Learn from context and maintain conversation flow
            
            Available tools: web_search, analyze_text, generate_content, code_assistant, memory_store, memory_retrieve
            
            Current task: {current_task}
            Context: {context}
            
            Think step by step and decide if you need to use any tools or if you can respond directly.
            """
            
            # Prepare messages for the LLM
            formatted_messages = [
                SystemMessage(content=system_prompt.format(
                    current_task=current_task,
                    context=json.dumps(context, indent=2)
                ))
            ] + messages
            
            # Get response from Gemini
            response = self.llm.invoke(formatted_messages)
            
            # Update state
            new_state = state.copy()
            new_state["messages"] = messages + [response]
            new_state["iteration_count"] = state.get("iteration_count", 0) + 1
            
            return new_state
        
        def tool_node(state: AgentState) -> AgentState:
            """Execute tools based on agent decisions"""
            messages = state["messages"]
            last_message = messages[-1]
            
            # Simple tool detection (in practice, you'd use function calling)
            tools_to_execute = []
            
            if "search" in last_message.content.lower():
                tools_to_execute.append(("web_search", {"query": "latest information"}))
            
            if "analyze" in last_message.content.lower():
                tools_to_execute.append(("analyze_text", {"text": last_message.content}))
            
            # Execute tools
            tool_results = []
            for tool_name, tool_args in tools_to_execute:
                try:
                    result = self.tool_executor.invoke({"tool_name": tool_name, "tool_input": tool_args})
                    tool_results.append(f"{tool_name}: {result}")
                except Exception as e:
                    tool_results.append(f"{tool_name} error: {str(e)}")
            
            # Update state
            new_state = state.copy()
            if tool_results:
                tool_message = AIMessage(content=f"Tool results: {'; '.join(tool_results)}")
                new_state["messages"] = messages + [tool_message]
                new_state["tools_used"] = state.get("tools_used", []) + [t[0] for t in tools_to_execute]
            
            return new_state
        
        def should_continue(state: AgentState) -> str:
            """Decide whether to continue or end the conversation"""
            iteration_count = state.get("iteration_count", 0)
            max_iterations = state.get("max_iterations", 10)
            
            if iteration_count >= max_iterations:
                return END
            
            last_message = state["messages"][-1] if state["messages"] else None
            
            # Simple continuation logic
            if last_message and any(keyword in last_message.content.lower() 
                                  for keyword in ["search", "analyze", "generate", "code"]):
                return "tools"
            
            return END
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", tool_node)
        
        # Set entry point
        workflow.set_entry_point("agent")
        
        # Add edges
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                END: END
            }
        )
        
        workflow.add_edge("tools", "agent")
        
        # Compile the graph
        memory = MemorySaver()
        self.graph = workflow.compile(checkpointer=memory)
    
    async def run_agent(self, user_input: str, task: str = None, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run the agent with user input"""
        
        initial_state = AgentState(
            messages=[HumanMessage(content=user_input)],
            current_task=task or user_input,
            context=context or {},
            tools_used=[],
            iteration_count=0,
            max_iterations=5
        )
        
        # Run the graph
        config = {"configurable": {"thread_id": "default"}}
        
        try:
            final_state = await self.graph.ainvoke(initial_state, config)
            
            return {
                "response": final_state["messages"][-1].content if final_state["messages"] else "No response generated",
                "tools_used": final_state.get("tools_used", []),
                "iterations": final_state.get("iteration_count", 0),
                "context": final_state.get("context", {})
            }
        
        except Exception as e:
            return {
                "error": str(e),
                "response": "An error occurred while processing your request."
            }
    
    def run_sync(self, user_input: str, task: str = None, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Synchronous wrapper for running the agent"""
        return asyncio.run(self.run_agent(user_input, task, context))


# Example usage and testing
async def main():
    """Example usage of the Gemini LangGraph Agent"""
    
    # Load API key from environment
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Please set GOOGLE_API_KEY environment variable")
        return
    
    # Create configuration
    config = GeminiConfig(api_key=api_key)
    
    # Initialize agent
    agent = GeminiLangGraphAgent(config)
    
    # Example interactions
    test_cases = [
        {
            "input": "Analyze the sentiment of this text: 'I love using AI tools for productivity!'",
            "task": "sentiment_analysis"
        },
        {
            "input": "Generate a Python function to calculate fibonacci numbers",
            "task": "code_generation"
        },
        {
            "input": "Search for the latest developments in AI and summarize them",
            "task": "research_and_summary"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Input: {test_case['input']}")
        
        result = await agent.run_agent(
            user_input=test_case["input"],
            task=test_case["task"]
        )
        
        print(f"Response: {result['response']}")
        print(f"Tools used: {result['tools_used']}")
        print(f"Iterations: {result['iterations']}")


if __name__ == "__main__":
    asyncio.run(main())