"""Configuration management for the RAG chatbot."""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""
    
    # Weaviate Configuration
    WEAVIATE_URL: str = os.getenv("WEAVIATE_URL", "http://localhost:8080")
    WEAVIATE_API_KEY: Optional[str] = os.getenv("WEAVIATE_API_KEY", None)
    
    # Mistral LLM Configuration
    MISTRAL_API_KEY: Optional[str] = os.getenv("MISTRAL_API_KEY", None)
    MISTRAL_MODEL: str = os.getenv("MISTRAL_MODEL", "mistral-medium")
    MISTRAL_BASE_URL: str = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai")
    
    # Ollama Configuration
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "mistral")
    USE_OLLAMA: bool = os.getenv("USE_OLLAMA", "false").lower() == "true"
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    
    # Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    
    # Retrieval Configuration
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    
    # LLM Configuration
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1000"))
    
    # Weaviate Collection Name
    WEAVIATE_COLLECTION_NAME: str = "CourseNotes"
    
    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present."""
        if not cls.USE_OLLAMA and not cls.MISTRAL_API_KEY:
            raise ValueError(
                "Either MISTRAL_API_KEY must be set or USE_OLLAMA must be true. "
                "Please configure your .env file."
            )
        return True
    
    @classmethod
    def get_llm_config(cls) -> dict:
        """Get LLM configuration based on selected provider."""
        if cls.USE_OLLAMA:
            return {
                "provider": "ollama",
                "base_url": cls.OLLAMA_BASE_URL,
                "model": cls.OLLAMA_MODEL,
                "temperature": cls.TEMPERATURE,
                "max_tokens": cls.MAX_TOKENS,
            }
        else:
            return {
                "provider": "mistral_api",
                "api_key": cls.MISTRAL_API_KEY,
                "model": cls.MISTRAL_MODEL,
                "base_url": cls.MISTRAL_BASE_URL,
                "temperature": cls.TEMPERATURE,
                "max_tokens": cls.MAX_TOKENS,
            }

