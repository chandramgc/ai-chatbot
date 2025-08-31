from typing import List, Dict, Any
from anthropic import AsyncAnthropic
from ..config import ModelConfig
from .base_client import ModelClient

class AnthropicClient(ModelClient):
    def __init__(self, config: ModelConfig):
        self.client = AsyncAnthropic(api_key=config.api_key)
        self.model_name = config.model_name
        self.config = config
    
    async def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        # Convert chat format to Anthropic's format
        prompt = self._convert_messages_to_prompt(messages)
        
        response = await self.client.messages.create(
            model=self.model_name,
            max_tokens=kwargs.get('max_tokens', self.config.max_tokens),
            temperature=kwargs.get('temperature', self.config.temperature),
            messages=[{"role": "user", "content": prompt}],
            **self.config.extra_params
        )
        return response.content[0].text
    
    async def get_embedding(self, text: str) -> List[float]:
        raise NotImplementedError("Embedding not supported for Anthropic models")
    
    def _convert_messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert chat messages to Anthropic's expected format."""
        converted_messages = []
        for msg in messages:
            role = msg['role']
            content = msg['content']
            if role == 'system':
                converted_messages.append(f"System: {content}")
            elif role == 'user':
                converted_messages.append(f"Human: {content}")
            elif role == 'assistant':
                converted_messages.append(f"Assistant: {content}")
        return "\n".join(converted_messages)
