from typing import Dict
from ..models.base_client import ModelClient
from ..models.openai_client import OpenAIClient
from ..models.anthropic_client import AnthropicClient
from ..config import ModelConfig, ModelProvider

def get_model_client(config: ModelConfig) -> ModelClient:
    """Factory function to get the appropriate model client."""
    if config.provider == ModelProvider.OPENAI:
        return OpenAIClient(config)
    elif config.provider == ModelProvider.ANTHROPIC:
        return AnthropicClient(config)
    else:
        raise ValueError(f"Unsupported model provider: {config.provider}")
