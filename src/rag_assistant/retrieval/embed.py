from dataclasses import dataclass

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from rag_assistant.core import config


class RetrievalError(Exception):
    """Kesalahan pencarian yang pesannya aman ditampilkan ke pengguna."""


@dataclass(frozen=True)
class DenseModel:
    """Prefix yang diminta model. fastembed tidak menambahkannya sendiri."""

    document_prefix: str
    query_prefix: str


@dataclass(frozen=True)
class Vectors:
    dense: list[float]
    sparse: models.SparseVector


DENSE_MODELS = {
    "google/embeddinggemma-300m": DenseModel(
        document_prefix="title: none | text: ",
        query_prefix="task: search result | query: ",
    ),
    "Qwen/Qwen3-Embedding-0.6B-Q": DenseModel(
        document_prefix="",
        query_prefix=(
            "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:"
        ),
    ),
}


class Embedder:
    """Ubah teks menjadi vektor makna (dense) dan vektor kata kunci (BM25)."""

    def __init__(self, model_name: str, document_vectors: np.ndarray | None = None) -> None:
        """`document_vectors`: vektor makna yang sudah jadi, dipakai oleh `documents`."""
        if model_name not in DENSE_MODELS:
            raise RetrievalError(
                f"Model embedding tidak dikenal: {model_name}. "
                f"Pilihan: {', '.join(DENSE_MODELS)}"
            )
        self.model_name = model_name
        self._prefixes = DENSE_MODELS[model_name]
        self._document_vectors = document_vectors
        cache_dir = str(config.MODEL_CACHE_DIR)
        try:
            self._dense = TextEmbedding(model_name, cache_dir=cache_dir)
            # BM25 di fastembed tidak punya stemmer bahasa Indonesia.
            self._sparse = SparseTextEmbedding(
                "Qdrant/bm25", cache_dir=cache_dir, disable_stemmer=True
            )
        except ValueError as error:
            raise RetrievalError(
                f"Model {model_name} gagal dimuat. Periksa koneksi internet, "
                "karena model diunduh saat pertama kali dipakai."
            ) from error

    def documents(self, texts: list[str]) -> list[Vectors]:
        dense = self._document_vectors
        if dense is None:
            prefixed = [self._prefixes.document_prefix + text for text in texts]
            # Ukuran batch bawaan (256) menghabiskan RAM di laptop.
            dense = self._dense.embed(prefixed, batch_size=8)
        sparse = self._sparse.embed(texts)
        return [_vectors(*pair) for pair in zip(dense, sparse, strict=True)]

    def query(self, text: str) -> Vectors:
        [dense] = self._dense.embed([self._prefixes.query_prefix + text])
        [sparse] = self._sparse.query_embed(text)
        return _vectors(dense, sparse)


def _vectors(dense, sparse) -> Vectors:
    return Vectors(
        dense=dense.tolist(),
        sparse=models.SparseVector(
            indices=sparse.indices.tolist(), values=sparse.values.tolist()
        ),
    )
