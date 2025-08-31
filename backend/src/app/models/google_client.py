from typing import List, Dict, Any
from vertexai.language_models import ChatModel, CodeChatModel, TextGenerationModel
import vertexai
from ..config import ModelConfig
from .base_client import ModelClient

class GoogleAIClient(ModelClient):
    def __init__(self, config: ModelConfig):
        # Initialize Google Cloud credentials from the provided API key
        if config.api_base:  # If project_id is provided in api_base
            vertexai.init(project=config.api_base)
        self.model_name = config.model_name
        self.config = config
        
        # Select the appropriate model type
        if "code-" in self.model_name.lower():
            self.chat_model = CodeChatModel.from_pretrained(self.model_name)
        else:
            self.chat_model = ChatModel.from_pretrained(self.model_name)
    
    async def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        # Convert messages to Google AI chat format
        chat = self.chat_model.start_chat()
        
        # Process system message if present
        system_message = next((msg["content"] for msg in messages if msg["role"] == "system"), None)
        if system_message:
            chat.send_message(system_message, max_output_tokens=kwargs.get('max_tokens', self.config.max_tokens))
        
        # Process user-assistant conversation
        for msg in messages:
            if msg["role"] != "system":
                response = chat.send_message(
                    msg["content"],
                    temperature=kwargs.get('temperature', self.config.temperature),
                    max_output_tokens=kwargs.get('max_tokens', self.config.max_tokens),
                    **self.config.extra_params
                )
        
        return response.text
    
    async def get_embedding(self, text: str) -> List[float]:
        # Google AI uses a different service for embeddings
        raise NotImplementedError("Embedding not supported for Google AI models directly. Use TextEmbedding API separately.")
