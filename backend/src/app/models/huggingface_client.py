from typing import List, Dict, Any
from huggingface_hub import InferenceClient
from ..config import ModelConfig
from .base_client import ModelClient

class HuggingFaceClient(ModelClient):
    def __init__(self, config: ModelConfig):
        self.client = InferenceClient(token=config.api_key)
        self.model_name = config.model_name
        self.config = config
    
    async def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        # Convert chat messages to HuggingFace format
        prompt = self._convert_messages_to_prompt(messages)
        
        # Use text-generation endpoint
        response = await self.client.text_generation(
            prompt,
            model=self.model_name,
            temperature=kwargs.get('temperature', self.config.temperature),
            max_new_tokens=kwargs.get('max_tokens', self.config.max_tokens),
            **self.config.extra_params
        )
        
        return response
    
    async def get_embedding(self, text: str) -> List[float]:
        # Use the feature-extraction endpoint
        embeddings = await self.client.feature_extraction(
            text,
            model=self.config.extra_params.get('embedding_model', 'sentence-transformers/all-mpnet-base-v2')
        )
        return embeddings.tolist()
    
    def _convert_messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to HuggingFace's expected format."""
        formatted_messages = []
        for msg in messages:
            role = msg['role']
            content = msg['content']
            if role == 'system':
                formatted_messages.append(f"<|system|>{content}")
            elif role == 'user':
                formatted_messages.append(f"<|user|>{content}")
            elif role == 'assistant':
                formatted_messages.append(f"<|assistant|>{content}")
        formatted_messages.append("<|assistant|>")  # Add assistant token for response
        return "\n".join(formatted_messages)
