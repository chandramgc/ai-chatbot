"""
Enhanced tools for the Gemini LangGraph Agent
"""

import json
import re
import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

from langchain_core.tools import tool
import google.generativeai as genai


class ToolManager:
    """Manages all tools for the agent"""
    
    def __init__(self, gemini_model, config: Dict[str, Any] = None):
        self.gemini_model = gemini_model
        self.config = config or {}
        self.memory = {}
        self.conversation_history = []
        self.logger = logging.getLogger(__name__)
    
    def get_all_tools(self):
        """Return all available tools"""
        return [
            self.web_search_tool(),
            self.analyze_text_tool(),
            self.generate_content_tool(),
            self.code_assistant_tool(),
            self.memory_store_tool(),
            self.memory_retrieve_tool(),
            self.summarize_conversation_tool(),
            self.extract_entities_tool(),
            self.translate_text_tool(),
            self.math_calculator_tool(),
            self.json_processor_tool()
        ]
    
    def web_search_tool(self):
        """Enhanced web search tool"""
        @tool
        def web_search(query: str, max_results: int = 5) -> str:
            """
            Search the web for information on a given query.
            
            Args:
                query: The search query
                max_results: Maximum number of results to return
            
            Returns:
                Formatted search results
            """
            try:
                # Simulate web search (in production, integrate with actual search API)
                search_prompt = f"""
                Simulate a web search for: "{query}"
                
                Provide {max_results} realistic search results with:
                1. Title
                2. URL (simulated)
                3. Brief description
                4. Relevance score
                
                Format as JSON.
                """
                
                response = self.gemini_model.generate_content(search_prompt)
                return f"Web search results for '{query}':\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Web search error: {e}")
                return f"Error performing web search: {str(e)}"
        
        return web_search
    
    def analyze_text_tool(self):
        """Enhanced text analysis tool"""
        @tool
        def analyze_text(text: str, analysis_type: str = "comprehensive") -> str:
            """
            Analyze text for various linguistic and semantic features.
            
            Args:
                text: Text to analyze
                analysis_type: Type of analysis (sentiment, entities, comprehensive)
            
            Returns:
                JSON formatted analysis results
            """
            try:
                analysis_prompts = {
                    "sentiment": f"""
                    Analyze the sentiment of this text: "{text}"
                    
                    Provide:
                    1. Overall sentiment (positive/negative/neutral)
                    2. Confidence score (0-1)
                    3. Key emotional indicators
                    4. Tone analysis
                    
                    Format as JSON.
                    """,
                    
                    "entities": f"""
                    Extract named entities from this text: "{text}"
                    
                    Identify:
                    1. People (PERSON)
                    2. Organizations (ORG)
                    3. Locations (LOC)
                    4. Dates (DATE)
                    5. Other relevant entities
                    
                    Format as JSON with entity type and confidence.
                    """,
                    
                    "comprehensive": f"""
                    Perform comprehensive analysis of this text: "{text}"
                    
                    Include:
                    1. Sentiment analysis
                    2. Named entity recognition
                    3. Key topics and themes
                    4. Writing style analysis
                    5. Readability metrics
                    6. Summary
                    
                    Format as structured JSON.
                    """
                }
                
                prompt = analysis_prompts.get(analysis_type, analysis_prompts["comprehensive"])
                response = self.gemini_model.generate_content(prompt)
                
                return f"Text analysis ({analysis_type}):\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Text analysis error: {e}")
                return f"Error analyzing text: {str(e)}"
        
        return analyze_text
    
    def generate_content_tool(self):
        """Enhanced content generation tool"""
        @tool
        def generate_content(topic: str, content_type: str = "article", 
                           length: str = "medium", style: str = "informative") -> str:
            """
            Generate various types of content on a given topic.
            
            Args:
                topic: The topic to write about
                content_type: Type of content (article, blog, summary, list, etc.)
                length: Length preference (short, medium, long)
                style: Writing style (informative, casual, formal, creative)
            
            Returns:
                Generated content
            """
            try:
                length_guidelines = {
                    "short": "200-400 words",
                    "medium": "500-800 words", 
                    "long": "1000-1500 words"
                }
                
                prompt = f"""
                Generate a {content_type} about "{topic}".
                
                Requirements:
                - Length: {length_guidelines.get(length, "500-800 words")}
                - Style: {style}
                - Include relevant examples and details
                - Make it engaging and well-structured
                - Use appropriate formatting (headers, bullet points if needed)
                
                Topic: {topic}
                """
                
                response = self.gemini_model.generate_content(prompt)
                return response.text
                
            except Exception as e:
                self.logger.error(f"Content generation error: {e}")
                return f"Error generating content: {str(e)}"
        
        return generate_content
    
    def code_assistant_tool(self):
        """Enhanced code assistance tool"""
        @tool
        def code_assistant(task: str, language: str = "python", 
                         include_tests: bool = False, include_docs: bool = True) -> str:
            """
            Assist with coding tasks including code generation, debugging, and optimization.
            
            Args:
                task: Description of the coding task
                language: Programming language
                include_tests: Whether to include unit tests
                include_docs: Whether to include documentation
            
            Returns:
                Code solution with explanations
            """
            try:
                prompt = f"""
                Help with this coding task in {language}:
                {task}
                
                Requirements:
                - Provide clean, well-commented code
                - Follow best practices for {language}
                - Include error handling where appropriate
                {"- Include unit tests" if include_tests else ""}
                {"- Include comprehensive documentation" if include_docs else ""}
                - Explain the solution approach
                
                Format the response with:
                1. Solution explanation
                2. Code implementation
                3. Usage examples
                {"4. Unit tests" if include_tests else ""}
                """
                
                response = self.gemini_model.generate_content(prompt)
                return response.text
                
            except Exception as e:
                self.logger.error(f"Code assistant error: {e}")
                return f"Error with code assistance: {str(e)}"
        
        return code_assistant
    
    def memory_store_tool(self):
        """Enhanced memory storage tool"""
        @tool
        def memory_store(key: str, value: str, category: str = "general") -> str:
            """
            Store information in memory with categorization and metadata.
            
            Args:
                key: Unique identifier for the stored information
                value: Information to store
                category: Category for organization
            
            Returns:
                Confirmation message
            """
            try:
                if not hasattr(self, 'memory'):
                    self.memory = {}
                
                self.memory[key] = {
                    "value": value,
                    "category": category,
                    "timestamp": datetime.now().isoformat(),
                    "access_count": 0
                }
                
                return f"Successfully stored '{key}' in memory under category '{category}'"
                
            except Exception as e:
                self.logger.error(f"Memory store error: {e}")
                return f"Error storing in memory: {str(e)}"
        
        return memory_store
    
    def memory_retrieve_tool(self):
        """Enhanced memory retrieval tool"""
        @tool
        def memory_retrieve(key: str = None, category: str = None) -> str:
            """
            Retrieve information from memory by key or category.
            
            Args:
                key: Specific key to retrieve (optional)
                category: Category to list all items from (optional)
            
            Returns:
                Retrieved information or list of items
            """
            try:
                if not hasattr(self, 'memory') or not self.memory:
                    return "No information stored in memory"
                
                if key:
                    if key in self.memory:
                        item = self.memory[key]
                        item["access_count"] += 1
                        return f"Retrieved '{key}': {item['value']} (Category: {item['category']}, Stored: {item['timestamp']})"
                    else:
                        return f"Key '{key}' not found in memory"
                
                elif category:
                    items = [k for k, v in self.memory.items() if v.get('category') == category]
                    if items:
                        return f"Items in category '{category}': {', '.join(items)}"
                    else:
                        return f"No items found in category '{category}'"
                
                else:
                    categories = {}
                    for k, v in self.memory.items():
                        cat = v.get('category', 'general')
                        if cat not in categories:
                            categories[cat] = []
                        categories[cat].append(k)
                    
                    return f"Memory contents by category: {json.dumps(categories, indent=2)}"
                
            except Exception as e:
                self.logger.error(f"Memory retrieve error: {e}")
                return f"Error retrieving from memory: {str(e)}"
        
        return memory_retrieve
    
    def summarize_conversation_tool(self):
        """Tool to summarize conversation history"""
        @tool
        def summarize_conversation(max_messages: int = 10) -> str:
            """
            Summarize recent conversation history.
            
            Args:
                max_messages: Maximum number of recent messages to include
            
            Returns:
                Conversation summary
            """
            try:
                if not self.conversation_history:
                    return "No conversation history available"
                
                recent_messages = self.conversation_history[-max_messages:]
                conversation_text = "\n".join([f"{msg.get('role', 'unknown')}: {msg.get('content', '')}" 
                                             for msg in recent_messages])
                
                prompt = f"""
                Summarize this conversation:
                
                {conversation_text}
                
                Provide:
                1. Main topics discussed
                2. Key decisions or conclusions
                3. Action items or next steps
                4. Overall conversation flow
                """
                
                response = self.gemini_model.generate_content(prompt)
                return f"Conversation Summary:\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Conversation summary error: {e}")
                return f"Error summarizing conversation: {str(e)}"
        
        return summarize_conversation
    
    def extract_entities_tool(self):
        """Tool for advanced entity extraction"""
        @tool
        def extract_entities(text: str, entity_types: str = "all") -> str:
            """
            Extract specific types of entities from text.
            
            Args:
                text: Text to process
                entity_types: Comma-separated list of entity types or "all"
            
            Returns:
                Extracted entities in JSON format
            """
            try:
                prompt = f"""
                Extract entities from this text: "{text}"
                
                Focus on these entity types: {entity_types}
                
                Provide results in JSON format with:
                - entity_text: The actual text
                - entity_type: Classification
                - confidence: Confidence score (0-1)
                - context: Surrounding context
                """
                
                response = self.gemini_model.generate_content(prompt)
                return f"Extracted entities:\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Entity extraction error: {e}")
                return f"Error extracting entities: {str(e)}"
        
        return extract_entities
    
    def translate_text_tool(self):
        """Tool for text translation"""
        @tool
        def translate_text(text: str, target_language: str, source_language: str = "auto") -> str:
            """
            Translate text between languages.
            
            Args:
                text: Text to translate
                target_language: Target language code or name
                source_language: Source language (auto-detect if not specified)
            
            Returns:
                Translated text with metadata
            """
            try:
                prompt = f"""
                Translate this text from {source_language} to {target_language}:
                
                "{text}"
                
                Provide:
                1. Translated text
                2. Detected source language (if auto)
                3. Confidence in translation
                4. Alternative translations if applicable
                5. Cultural context notes if relevant
                """
                
                response = self.gemini_model.generate_content(prompt)
                return f"Translation result:\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Translation error: {e}")
                return f"Error translating text: {str(e)}"
        
        return translate_text
    
    def math_calculator_tool(self):
        """Tool for mathematical calculations"""
        @tool
        def math_calculator(expression: str, show_steps: bool = True) -> str:
            """
            Perform mathematical calculations and show working.
            
            Args:
                expression: Mathematical expression or word problem
                show_steps: Whether to show calculation steps
            
            Returns:
                Calculation result with steps
            """
            try:
                prompt = f"""
                Solve this mathematical problem: {expression}
                
                {"Show all calculation steps and explain the approach." if show_steps else "Provide the final answer."}
                
                If it's a word problem, first identify what needs to be calculated.
                Verify the answer and provide alternative solution methods if applicable.
                """
                
                response = self.gemini_model.generate_content(prompt)
                return f"Mathematical solution:\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"Math calculation error: {e}")
                return f"Error with calculation: {str(e)}"
        
        return math_calculator
    
    def json_processor_tool(self):
        """Tool for JSON processing and manipulation"""
        @tool
        def json_processor(json_data: str, operation: str, parameters: str = "") -> str:
            """
            Process and manipulate JSON data.
            
            Args:
                json_data: JSON string to process
                operation: Operation to perform (validate, format, extract, transform)
                parameters: Additional parameters for the operation
            
            Returns:
                Processed JSON or operation result
            """
            try:
                operations = {
                    "validate": "Check if the JSON is valid and well-formed",
                    "format": "Format and prettify the JSON",
                    "extract": f"Extract specific fields: {parameters}",
                    "transform": f"Transform the JSON structure: {parameters}",
                    "analyze": "Analyze the JSON structure and provide insights"
                }
                
                prompt = f"""
                Perform this JSON operation: {operations.get(operation, operation)}
                
                JSON data:
                {json_data}
                
                Additional parameters: {parameters}
                
                Provide the result and any relevant information about the operation.
                """
                
                response = self.gemini_model.generate_content(prompt)
                return f"JSON processing result:\n{response.text}"
                
            except Exception as e:
                self.logger.error(f"JSON processing error: {e}")
                return f"Error processing JSON: {str(e)}"
        
        return json_processor