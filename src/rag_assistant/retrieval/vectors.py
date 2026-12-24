"""Vektor dokumen yang disimpan di repo, supaya tidak dihitung ulang setiap aplikasi menyala."""

from pathlib import Path

import numpy as np

from rag_assistant.retrieval.embed import RetrievalError


def save_vectors(path: Path, collection: str, dense: np.ndarray) -> None:
    np.savez(path, collection=collection, dense=dense.astype(np.float32))


def load_vectors(path: Path, collection: str) -> np.ndarray:
    """Baca vektor, dan tolak jika dibuat dari potongan atau model yang berbeda."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["collection"] == collection:
                return saved["dense"]
    raise RetrievalError(
        f"Vektor di {path.name} belum ada atau tidak cocok dengan data/chunks.jsonl. "
        "Buat ulang dengan: uv run python -m rag_assistant.retrieval export"
    )
