# Gemini LangGraph Agent

A sophisticated AI agent implementation that combines Google's Gemini API with LangGraph for agentic behavior. This implementation provides a powerful framework for building intelligent agents that can reason, use tools, maintain memory, and handle complex multi-step tasks.

## Features

### 🤖 Core Capabilities
- **Agentic Reasoning**: Uses LangGraph for sophisticated decision-making and task planning
- **Google Gemini Integration**: Leverages Google's powerful Gemini AI models
- **Tool Usage**: Comprehensive set of tools for various tasks
- **Memory Management**: Persistent memory for context and conversation history
- **Multi-step Task Handling**: Can break down and execute complex tasks
- **Async/Sync Support**: Both asynchronous and synchronous operation modes

### 🛠️ Available Tools
- **Web Search**: Simulated web search capabilities
- **Text Analysis**: Sentiment analysis, entity extraction, topic modeling
- **Content Generation**: Articles, summaries, creative writing
- **Code Assistant**: Code generation, debugging, optimization
- **Memory Operations**: Store and retrieve information across conversations
- **Language Translation**: Multi-language translation support
- **Mathematical Calculator**: Solve math problems with step-by-step solutions
- **JSON Processing**: Validate, format, and manipulate JSON data

### 🏗️ Architecture
- **State Management**: Robust state handling with LangGraph
- **Tool Execution**: Integrated tool executor for seamless tool usage
- **Safety Controls**: Built-in safety settings for responsible AI usage
- **Configuration Management**: Flexible configuration system
- **Error Handling**: Comprehensive error handling and logging

## Installation

### Prerequisites
- Python 3.8 or higher
- Google API key for Gemini
- Virtual environment (recommended)

### Setup Steps

1. **Clone or download the project files**
   ```bash
   # If you have git access to the repository
   git clone <repository-url>
   cd ai-chatbot
   
   # Or if you have the files locally, navigate to the directory
   cd /path/to/ai-chatbot
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```bash
   GOOGLE_API_KEY=your_google_api_key_here
   GEMINI_MODEL=gemini-1.5-pro
   GEMINI_TEMPERATURE=0.7
   GEMINI_MAX_TOKENS=2048
   DEBUG_MODE=false
   ```

   Or set environment variables directly:
   ```bash
   export GOOGLE_API_KEY="your_google_api_key_here"
   ```

### Getting a Google API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Create a new API key
4. Copy the API key and add it to your environment variables

## Usage

### Basic Usage

```python
import asyncio
from gemini_langgraph_agent import GeminiLangGraphAgent, GeminiConfig

async def main():
    # Create configuration
    config = GeminiConfig(api_key="your_api_key_here")
    
    # Initialize agent
    agent = GeminiLangGraphAgent(config)
    
    # Run a simple query
    result = await agent.run_agent("Hello! Can you help me with a coding task?")
    print(result['response'])

# Run the example
asyncio.run(main())
```

### Synchronous Usage

```python
from gemini_langgraph_agent import GeminiLangGraphAgent, GeminiConfig

# Create and configure agent
config = GeminiConfig(api_key="your_api_key_here")
agent = GeminiLangGraphAgent(config)

# Use synchronous wrapper
result = agent.run_sync("Explain quantum computing in simple terms")
print(result['response'])
```

### Advanced Usage with Context

```python
import asyncio
from gemini_langgraph_agent import GeminiLangGraphAgent, GeminiConfig

async def advanced_example():
    config = GeminiConfig(api_key="your_api_key_here")
    agent = GeminiLangGraphAgent(config)
    
    # Provide context for better responses
    context = {
        "user_preferences": {"language": "python", "level": "intermediate"},
        "project_type": "web_development",
        "previous_topics": ["REST APIs", "database design"]
    }
    
    result = await agent.run_agent(
        user_input="Help me design a user authentication system",
        task="system_design",
        context=context
    )
    
    print(f"Response: {result['response']}")
    print(f"Tools used: {result['tools_used']}")
    print(f"Iterations: {result['iterations']}")

asyncio.run(advanced_example())
```

## Running Examples

### Run the Complete Demo
```bash
python example_usage.py
```

This will run various demonstrations including:
- Basic conversation
- Text analysis
- Code generation
- Research and summarization
- Memory usage
- Multi-step task handling

### Interactive Mode
```bash
python example_usage.py
# Select option 2 for interactive session
```

## Configuration

### Environment Variables
- `GOOGLE_API_KEY`: Your Google API key (required)
- `GEMINI_MODEL`: Model to use (default: gemini-1.5-pro)
- `GEMINI_TEMPERATURE`: Temperature for generation (default: 0.7)
- `GEMINI_MAX_TOKENS`: Maximum tokens in response (default: 2048)
- `DEBUG_MODE`: Enable debug logging (default: false)

### Programmatic Configuration
```python
from gemini_langgraph_agent import GeminiConfig
from config import AgentConfig

# Gemini API configuration
gemini_config = GeminiConfig(
    api_key="your_api_key",
    model_name="gemini-1.5-pro",
    temperature=0.7,
    max_output_tokens=2048,
    top_p=0.8,
    top_k=40
)

# Agent behavior configuration
agent_config = AgentConfig(
    max_iterations=10,
    enable_memory=True,
    enable_tools=True,
    conversation_timeout=300,
    debug_mode=False
)
```

## Project Structure

```
ai-chatbot/
├── gemini_langgraph_agent.py    # Main agent implementation
├── tools.py                     # Tool definitions and management
├── config.py                    # Configuration management
├── example_usage.py             # Usage examples and demos
├── requirements.txt             # Python dependencies
├── README_GEMINI_LANGGRAPH.md   # This documentation
└── .env                         # Environment variables (create this)
```

## Key Components

### GeminiLangGraphAgent
The main agent class that orchestrates the entire system:
- Manages Gemini API integration
- Handles LangGraph workflow
- Coordinates tool usage
- Maintains conversation state

### ToolManager
Manages all available tools and their execution:
- Web search simulation
- Text analysis and processing
- Content generation
- Code assistance
- Memory operations
- Mathematical calculations

### Configuration System
Flexible configuration management:
- Environment variable loading
- Validation and error handling
- Default configurations
- Runtime configuration updates

## Advanced Features

### Memory System
The agent includes a sophisticated memory system:
```python
# Store information
await agent.run_agent("Remember that I prefer Python for backend development")

# Retrieve information
await agent.run_agent("What programming language do I prefer for backend?")
```

### Tool Chaining
Tools can be chained together for complex tasks:
```python
# This might use multiple tools: web_search -> analyze_text -> generate_content
await agent.run_agent("Research the latest AI trends and write a summary")
```

### Context Awareness
The agent maintains context across conversations:
```python
context = {"project": "e-commerce", "role": "backend_developer"}
result = await agent.run_agent("Help me design the database schema", context=context)
```

## Safety and Limitations

### Safety Features
- Built-in content filtering
- Configurable safety thresholds
- Error handling and graceful degradation
- Rate limiting considerations

### Current Limitations
- Web search is simulated (not real web access)
- Memory is not persistent across sessions
- Tool execution is synchronous within the agent loop
- Limited to text-based interactions

## Troubleshooting

### Common Issues

1. **API Key Issues**
   ```
   Error: Missing required configuration: google_api_key
   ```
   Solution: Ensure GOOGLE_API_KEY is set in environment variables

2. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'langgraph'
   ```
   Solution: Install requirements with `pip install -r requirements.txt`

3. **Rate Limiting**
   ```
   Error: API rate limit exceeded
   ```
   Solution: Implement delays between requests or upgrade API quota

### Debug Mode
Enable debug mode for detailed logging:
```bash
export DEBUG_MODE=true
python example_usage.py
```

## Contributing

To extend the agent with new capabilities:

1. **Add New Tools**: Extend the `ToolManager` class in `tools.py`
2. **Modify Agent Behavior**: Update the graph nodes in `gemini_langgraph_agent.py`
3. **Add Configuration Options**: Extend the configuration classes in `config.py`

### Example: Adding a New Tool
```python
def new_tool(self):
    @tool
    def my_custom_tool(input_param: str) -> str:
        """Description of what the tool does"""
        # Tool implementation
        return "Tool result"
    
    return my_custom_tool
```

## License

This project is provided as-is for educational and development purposes. Please ensure compliance with Google's API terms of service when using the Gemini API.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the example usage
3. Ensure all dependencies are correctly installed
4. Verify API key configuration

## Future Enhancements

Planned improvements:
- [ ] Real web search integration
- [ ] Persistent memory storage
- [ ] Multi-modal capabilities (images, audio)
- [ ] Plugin system for custom tools
- [ ] Web interface
- [ ] Streaming responses
- [ ] Tool result caching
- [ ] Advanced conversation management