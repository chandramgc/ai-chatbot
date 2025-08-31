from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yaml
import json
import os
import logging
from typing import Dict, Any, Optional

from .config import Settings, ModelConfig
from .services.chat_graph import get_chat_graph

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development, replace with your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatMessage(BaseModel):
    content: str
    role: str = "user"
    model_id: Optional[str] = None

# Store active chat graphs
chat_graphs: Dict[str, Any] = {}

# Load settings from config.yaml and process environment variables
def get_settings():
    import os
    import sys
    import traceback
    import logging
    from functools import lru_cache
    from dotenv import load_dotenv
    
    # Configure logging
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    
    @lru_cache()
    def _get_settings():
        try:
            # Load environment variables from .env file
            load_dotenv()
            logger.debug("Loaded environment variables")
            
            # Get the absolute path to config.yaml
            current_dir = os.path.dirname(os.path.abspath(__file__))
            logger.debug(f"Current directory: {current_dir}")
            
            config_path = os.path.join(current_dir, "config.yaml")
            config_path = os.path.abspath(config_path)
            logger.debug(f"Config path: {config_path}")
            
            if not os.path.exists(config_path):
                logger.error(f"Config file not found at {config_path}")
                raise FileNotFoundError(f"Config file not found at {config_path}")
            
            logger.debug(f"Reading config file from {config_path}")
            with open(config_path, "r") as f:
                config_data = yaml.safe_load(f)
                logger.debug(f"Raw config data: {config_data}")
                
                if not config_data:
                    logger.error("Config file is empty")
                    raise ValueError("Config file is empty")
                
                # Process environment variables in the config
                for model_id, model_config in config_data.get("model_configs", {}).items():
                    if isinstance(model_config.get("api_key"), str):
                        env_var = model_config["api_key"].strip("${}")
                        api_key = os.getenv(env_var, "")
                        model_config["api_key"] = api_key
                        logger.debug(f"Set API key for {model_id} from {env_var}")
            
            logger.debug("Parsing config data into Settings model")
            settings = Settings.parse_obj(config_data)
            logger.debug("Successfully parsed Settings model")
            
            # Validate settings
            logger.debug("Validating settings")
            if not settings.model_configs:
                raise ValueError("No model configurations found")
            if settings.default_model_id not in settings.model_configs:
                raise ValueError(f"Default model ID '{settings.default_model_id}' not found in configurations")
            
            return settings
            
        except FileNotFoundError as e:
            logger.error(f"FileNotFoundError: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
        except ValueError as e:
            logger.error(f"ValueError: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
        except Exception as e:
            logger.error(f"Unexpected error: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
    
    try:
        return _get_settings()
    except Exception as e:
        logger.error(f"Error in get_settings: {str(e)}", exc_info=True)
        raise

@app.websocket("/ws/chat/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str, settings: Settings = Depends(get_settings)):
    import traceback
    try:
        await websocket.accept()
        
        while True:
            try:
                # Receive message from client
                data = await websocket.receive_text()
                message = ChatMessage.parse_raw(data)
                
                # Get or create chat graph for the client
                if client_id not in chat_graphs:
                    model_id = message.model_id or settings.default_model_id
                    if model_id not in settings.model_configs:
                        error_msg = f"Model ID {model_id} not found in configuration"
                        print(f"Error: {error_msg}")
                        await websocket.send_text(json.dumps({"error": error_msg}))
                        continue
                    
                    model_config = settings.model_configs[model_id]
                    chat_graphs[client_id] = get_chat_graph(model_config)
                
                # Update chat state
                chat_graph = chat_graphs[client_id]
                response = await chat_graph.process_message(message.content)
                
                # Send response back to client
                await websocket.send_text(json.dumps({"response": response}))
                
            except Exception as e:
                error_msg = f"Error processing message: {str(e)}\n{traceback.format_exc()}"
                print(f"Error: {error_msg}")
                await websocket.send_text(json.dumps({"error": str(e)}))
            
    except WebSocketDisconnect:
        # Clean up chat graph when client disconnects
        if client_id in chat_graphs:
            del chat_graphs[client_id]
    except Exception as e:
        await websocket.send_text(json.dumps({"error": str(e)}))
        if client_id in chat_graphs:
            del chat_graphs[client_id]
    finally:
        await websocket.close()

@app.get("/models")
async def list_models(settings: Settings = Depends(get_settings)):
    """List available models from configuration."""
    return {
        "models": [
            {
                "id": model_id,
                "provider": model_config.provider,
                "name": model_config.model_name
            }
            for model_id, model_config in settings.model_configs.items()
        ],
        "default_model": settings.default_model_id
    }

@app.get("/health")
async def health_check(settings: Settings = Depends(get_settings)):
    return {
        "status": "healthy",
        "available_providers": list(set(cfg.provider for cfg in settings.model_configs.values()))
    }

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port)
