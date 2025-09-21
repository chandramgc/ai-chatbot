"""
Configuration settings for the Gemini LangGraph Agent
"""

import os
from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class AgentConfig:
    """Configuration for the agent behavior"""
    max_iterations: int = 10
    enable_memory: bool = True
    enable_tools: bool = True
    conversation_timeout: int = 300  # seconds
    debug_mode: bool = False


@dataclass
class GeminiAdvancedConfig:
    """Advanced configuration for Gemini API"""
    api_key: str
    model_name: str = "gemini-1.5-pro"
    temperature: float = 0.7
    max_output_tokens: int = 2048
    top_p: float = 0.8
    top_k: int = 40
    candidate_count: int = 1
    stop_sequences: Optional[list] = None
    
    # Safety settings
    enable_safety_settings: bool = True
    harassment_threshold: str = "BLOCK_MEDIUM_AND_ABOVE"
    hate_speech_threshold: str = "BLOCK_MEDIUM_AND_ABOVE"
    sexually_explicit_threshold: str = "BLOCK_MEDIUM_AND_ABOVE"
    dangerous_content_threshold: str = "BLOCK_MEDIUM_AND_ABOVE"


class ConfigManager:
    """Manages configuration loading and validation"""
    
    @staticmethod
    def load_from_env() -> Dict[str, Any]:
        """Load configuration from environment variables"""
        return {
            "google_api_key": os.getenv("GOOGLE_API_KEY"),
            "model_name": os.getenv("GEMINI_MODEL", "gemini-1.5-pro"),
            "temperature": float(os.getenv("GEMINI_TEMPERATURE", "0.7")),
            "max_tokens": int(os.getenv("GEMINI_MAX_TOKENS", "2048")),
            "debug_mode": os.getenv("DEBUG_MODE", "false").lower() == "true"
        }
    
    @staticmethod
    def validate_config(config: Dict[str, Any]) -> bool:
        """Validate configuration parameters"""
        required_keys = ["google_api_key"]
        
        for key in required_keys:
            if not config.get(key):
                raise ValueError(f"Missing required configuration: {key}")
        
        # Validate ranges
        if not 0.0 <= config.get("temperature", 0.7) <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0")
        
        if not 1 <= config.get("max_tokens", 2048) <= 8192:
            raise ValueError("Max tokens must be between 1 and 8192")
        
        return True
    
    @classmethod
    def create_gemini_config(cls) -> GeminiAdvancedConfig:
        """Create a validated Gemini configuration"""
        env_config = cls.load_from_env()
        cls.validate_config(env_config)
        
        return GeminiAdvancedConfig(
            api_key=env_config["google_api_key"],
            model_name=env_config["model_name"],
            temperature=env_config["temperature"],
            max_output_tokens=env_config["max_tokens"]
        )


# Default configurations
DEFAULT_AGENT_CONFIG = AgentConfig()

DEFAULT_GEMINI_CONFIG = GeminiAdvancedConfig(
    api_key="",  # Must be set via environment or parameter
    model_name="gemini-1.5-pro",
    temperature=0.7,
    max_output_tokens=2048
)

# Tool configurations
TOOL_CONFIGS = {
    "web_search": {
        "enabled": True,
        "max_results": 5,
        "timeout": 10
    },
    "text_analysis": {
        "enabled": True,
        "include_sentiment": True,
        "include_entities": True,
        "include_topics": True
    },
    "content_generation": {
        "enabled": True,
        "max_length": 2000,
        "formats": ["article", "summary", "list", "code"]
    },
    "code_assistant": {
        "enabled": True,
        "supported_languages": ["python", "javascript", "java", "cpp", "go", "rust"],
        "include_explanations": True
    },
    "memory": {
        "enabled": True,
        "max_entries": 100,
        "persistence": False
    }
}