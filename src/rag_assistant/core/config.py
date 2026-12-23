import os
from pathlib import Path

# Relatif terhadap folder projek, tempat semua perintah dijalankan.
KNOWLEDGE_DIR = Path("knowledge_base")
DATA_DIR = Path("data")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
