from __future__ import annotations
import os
from typing import Optional

# --- Settings ---------------------------------------------------
class Settings:
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None

    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q4_0")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    emb_model: str = "BAAI/bge-small-en-v1.5"
    emb_batch_size: int = 128

    chunk_chars: int = 1200
    chunk_overlap: int = 120
    max_concurrency: int = 8

settings = Settings()