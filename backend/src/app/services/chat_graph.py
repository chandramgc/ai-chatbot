from typing import List, Dict, Any, TypedDict
from .model_factory import get_model_client
from ..config import ModelConfig

class ChatState(TypedDict):
    messages: List[Dict[str, str]]
    model_config: ModelConfig

async def agent_response(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate response using the configured model."""
    messages = state.get("messages", [])
    model_config = state.get("model_config")
    
    if not model_config:
        raise ValueError("Model configuration not found in state")
    
    model_client = get_model_client(model_config)
    response = await model_client.generate_response(messages)
    
    messages.append({"role": "assistant", "content": response})
    return {"messages": messages, "model_config": model_config}

class ChatGraph:
    """A simple chat graph implementation."""
    
    def __init__(self, initial_state: Dict[str, Any]):
        self.state = initial_state
    
    async def process_message(self, message: str) -> str:
        """Process a user message and return the assistant's response."""
        messages = self.state.get("messages", [])
        messages.append({"role": "user", "content": message})
        
        state = await agent_response(self.state)
        self.state = state
        
        return state["messages"][-1]["content"]

def get_chat_graph(config: ModelConfig) -> ChatGraph:
    """Get a configured instance of the chat graph."""
    initial_state = {
        "messages": [],
        "model_config": config
    }
    
    return ChatGraph(initial_state)
