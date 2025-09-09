import os
from pathlib import Path
from pydantic import BaseSettings

class Settings(BaseSettings):
    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    MODEL_DIR: Path = DATA_DIR / "models"
    EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
    
    # Model settings
    BASE_MODEL_NAME: str = "meta-llama/Llama-2-7b-chat-hf"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"
    HF_TOKEN: str = ""
    
    # RAG settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K_RETRIEVAL: int = 5
    
    # API settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_KEY: str = ""
    
    # CourtListener API
    COURTLISTENER_API_KEY: str = ""
    
    # Safety settings
    MAX_QUERY_LENGTH: int = 1000
    RESPONSE_MAX_LENGTH: int = 2000
    ENABLE_SAFETY_FILTERS: bool = True
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE_PATH: Path = PROJECT_ROOT / "monitoring" / "logs" / "legalgpt.log"
    
    class Config:
        env_file = ".env"

settings = Settings()
