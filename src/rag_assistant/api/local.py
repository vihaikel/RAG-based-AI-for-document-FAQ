"""API dan Qdrant di dalam satu proses, untuk hosting yang hanya menjalankan Streamlit."""

import ctypes
import os
import sys
import threading
import time

import uvicorn
from fastembed.common.onnx_model import OnnxModel
from google import genai
from qdrant_client import QdrantClient

from rag_assistant.api.app import Services, create_app
from rag_assistant.core import config
from rag_assistant.retrieval.embed import Embedder
from rag_assistant.retrieval.index import collection_name, ensure_index
from rag_assistant.retrieval.vectors import load_vectors

PORT = 8010

_add_options = OnnxModel.add_extra_session_options.__func__


def save_memory() -> None:
    """Muat model tanpa salinan bobot yang ditata ulang, sekitar 400 MB lebih hemat.

    fastembed 0.10 tidak punya pilihan untuk ini, jadi satu fungsinya diganti.
    """

    def add_options(cls, session_options, extra_options) -> None:
        _add_options(cls, session_options, extra_options)
        session_options.add_session_config_entry("session.disable_prepacking", "1")

    OnnxModel.add_extra_session_options = classmethod(add_options)


def release_memory() -> None:
    """Kembalikan sisa memori pemuatan model ke sistem. Tanpa ini, 220 MB tetap tertahan."""
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def load_local_services() -> Services:
    """Seperti `load_services`, tetapi Qdrant di memori diisi dari data/vectors.npz."""
    save_memory()
    chunks_path = config.DATA_DIR / "chunks.jsonl"
    collection = collection_name(chunks_path, config.EMBEDDING_MODEL)
    vectors = load_vectors(config.DATA_DIR / "vectors.npz", collection)
    embedder = Embedder(config.EMBEDDING_MODEL, document_vectors=vectors)
    qdrant = QdrantClient(":memory:")
    ensure_index(qdrant, embedder, chunks_path)
    release_memory()
    api_key = os.environ.get("GEMINI_API_KEY")
    return Services(
        embedder=embedder,
        qdrant=qdrant,
        collection=collection,
        chunk_count=len(vectors),
        gemini=genai.Client(api_key=api_key) if api_key else None,
    )


def start_api(services: Services, port: int = PORT) -> str:
    """Nyalakan API di thread lain, dan kembalikan alamatnya setelah siap."""
    app = create_app(lambda: services)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"API tidak bisa menyala di port {port}")
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"
