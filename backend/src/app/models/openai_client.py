from typing import List, Dict, Any
from openai import AsyncOpenAI
from ..config import ModelConfig
from .base_client import ModelClient

class OpenAIClient(ModelClient):
    def __init__(self, config: ModelConfig):
        self.client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.api_base or "https://api.openai.com/v1"
        )
        self.model_name = config.model_name
        self.config = config
    
    async def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=kwargs.get('temperature', self.config.temperature),
            max_tokens=kwargs.get('max_tokens', self.config.max_tokens),
            **self.config.extra_params
        )
        return response.choices[0].message.content
    
    async def get_embedding(self, text: str) -> List[float]:
        response = await self.client.embeddings.create(
            model="text-embedding-3-large",
            input=text
        )
        return response.data[0].embedding
