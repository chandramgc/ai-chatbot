from enum import Enum, auto
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class ModelProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    HUGGINGFACE = "huggingface"
    GOOGLE = "google"

class ModelConfig(BaseModel):
    provider: ModelProvider
    model_name: str
    api_key: str
    api_base: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=1.0)
    max_tokens: Optional[int] = None
    extra_params: Optional[Dict[str, Any]] = Field(default_factory=dict)
