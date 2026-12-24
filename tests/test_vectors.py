from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from rag_assistant.core import config
from rag_assistant.core.models import Chunk, load_chunks, save_chunks
from rag_assistant.retrieval import __main__ as cli
from rag_assistant.retrieval.embed import RetrievalError, Vectors
from rag_assistant.retrieval.index import collection_name
from rag_assistant.retrieval.vectors import load_vectors, save_vectors

DATA = Path(__file__).parents[1] / "data"
EXPORT = "python -m rag_assistant.retrieval export"


def test_vectors_survive_a_round_trip(tmp_path):
    path = tmp_path / "vectors.npz"
    dense = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    save_vectors(path, "chunks-a", dense)
    loaded = load_vectors(path, "chunks-a")
    assert loaded.dtype == np.float32
    assert np.array_equal(loaded, dense)


def test_other_collection_is_rejected(tmp_path):
    path = tmp_path / "vectors.npz"
    save_vectors(path, "chunks-lama", np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(RetrievalError, match=EXPORT):
        load_vectors(path, "chunks-baru")


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(RetrievalError, match=EXPORT):
        load_vectors(tmp_path / "vectors.npz", "chunks-a")


def test_export_keeps_chunk_order(tmp_path, monkeypatch, capsys):
    chunks = [Chunk(f"a-{n}", f"isi {n}", "a.pdf", n, None, False) for n in range(1, 4)]
    save_chunks(tmp_path / "chunks.jsonl", chunks)
    # Panjangnya 1, karena Qdrant menormalkan vektor.
    dense = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]

    class FakeEmbedder:
        def __init__(self, model_name):
            self.model_name = model_name

        def documents(self, texts):
            sparse = models.SparseVector(indices=[1], values=[1.0])
            return [Vectors(vector, sparse) for vector in dense]

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cli, "QdrantClient", lambda **options: QdrantClient(":memory:"))
    monkeypatch.setattr(cli, "Embedder", FakeEmbedder)
    assert cli.main(["export"]) == 0
    name = collection_name(tmp_path / "chunks.jsonl", config.EMBEDDING_MODEL)
    assert load_vectors(tmp_path / "vectors.npz", name) == pytest.approx(np.array(dense))
    assert "3 vektor" in capsys.readouterr().out


def test_repo_vectors_match_repo_chunks():
    chunks_path = DATA / "chunks.jsonl"
    # Nama model ditulis langsung, supaya .env di komputer ini tidak memengaruhi tes.
    name = collection_name(chunks_path, "google/embeddinggemma-300m")
    dense = load_vectors(DATA / "vectors.npz", name)
    assert dense.shape == (len(load_chunks(chunks_path)), 768)
