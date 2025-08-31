from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class ModelClient(ABC):
    """Abstract base class for model clients."""
    
    @abstractmethod
    async def generate_response(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate a response from the model."""
        pass
    
    @abstractmethod
    async def get_embedding(self, text: str) -> List[float]:
        """Get embeddings for a text."""
        pass
