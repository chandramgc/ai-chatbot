from typing import Dict, Type
from ..config import ModelConfig, ModelProvider
from .base_client import ModelClient
from .openai_client import OpenAIClient
from .anthropic_client import AnthropicClient
from .google_client import GoogleAIClient
from .huggingface_client import HuggingFaceClient

# Registry of model providers to their client implementations
MODEL_CLIENTS: Dict[ModelProvider, Type[ModelClient]] = {
    ModelProvider.OPENAI: OpenAIClient,
    ModelProvider.ANTHROPIC: AnthropicClient,
    ModelProvider.GOOGLE: GoogleAIClient,
    ModelProvider.HUGGINGFACE: HuggingFaceClient
}

def get_model_client(config: ModelConfig) -> ModelClient:
    """Factory function to get the appropriate model client based on the provider."""
    if config.provider not in MODEL_CLIENTS:
        raise ValueError(f"Unsupported model provider: {config.provider}")
    
    client_class = MODEL_CLIENTS[config.provider]
    return client_class(config)
