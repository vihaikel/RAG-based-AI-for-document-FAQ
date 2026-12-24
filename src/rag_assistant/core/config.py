import os
from pathlib import Path

# Relatif terhadap folder projek, tempat semua perintah dijalankan.
KNOWLEDGE_DIR = Path("knowledge_base")
DATA_DIR = Path("data")
MODEL_CACHE_DIR = Path(".cache/fastembed")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL") or "google/embeddinggemma-300m"
QDRANT_URL = os.environ.get("QDRANT_URL") or "http://127.0.0.1:6333"
