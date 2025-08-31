from enum import Enum
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field, validator

class ModelProvider(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"
    GOOGLE = "google"

class ModelConfig(BaseModel):
    provider: ModelProvider
    model_name: str
    api_key: str
    api_base: Optional[str] = None
    additional_params: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        extra = "allow"  # Allow extra fields from the config file
    
    @validator('provider')
    def validate_provider(cls, v):
        if isinstance(v, str):
            return ModelProvider(v.lower())
        return v

class Settings(BaseModel):
    model_configs: Dict[str, ModelConfig]
    default_model_id: str
    host: str = "0.0.0.0"
    port: int = 8001
    max_tokens: int = 1024
    temperature: float = 0.7
    websocket_ping_interval: int = 30
    websocket_ping_timeout: int = 10
    
    class Config:
        extra = "allow"  # Allow extra fields in the config
    
    @validator('model_configs')
    def validate_model_configs(cls, v):
        if not v:
            raise ValueError('model_configs cannot be empty')
        return v
    
    @validator('default_model_id')
    def validate_default_model(cls, v, values):
        if 'model_configs' in values and v not in values['model_configs']:
            raise ValueError(f'default_model_id {v} not found in model_configs')
        return v
