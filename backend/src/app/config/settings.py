from pydantic_settings import BaseSettings
from typing import Dict, Any
from .model_config import ModelConfig

class Settings(BaseSettings):
    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Model settings
    model_configs: Dict[str, ModelConfig] = {}
    
    # Default model ID
    default_model_id: str = "default"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        
    @classmethod
    def load_from_yaml(cls, config_data: Dict[str, Any]) -> "Settings":
        """Load settings from a YAML configuration."""
        settings = cls()
        model_configs = {}
        
        if "models" in config_data:
            for model_id, model_data in config_data["models"].items():
                model_configs[model_id] = ModelConfig(**model_data)
        
        settings.model_configs = model_configs
        if "default_model" in config_data:
            settings.default_model_id = config_data["default_model"]
            
        return settings
