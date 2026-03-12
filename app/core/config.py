"""
Application settings loaded from environment variables.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Central configuration — values are read from .env automatically."""

    # --- Ollama LLM ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3")

    # --- Embedding ---
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # --- Chunking ---
    chunk_size: int = Field(default=700)
    chunk_overlap: int = Field(default=200)

    # --- FAISS ---
    faiss_top_k: int = Field(default=10)

    # --- Memory ---
    memory_max_turns: int = Field(default=10)

    # --- GPU ---
    gpu_enabled: bool = Field(default=True)

    # --- Reports ---
    reports_dir: str = Field(default="reports")

    # --- Server ---
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


# Singleton instance used throughout the application
settings = Settings()
