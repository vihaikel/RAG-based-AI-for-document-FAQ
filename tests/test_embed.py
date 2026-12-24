from types import SimpleNamespace

import numpy as np
import pytest

from rag_assistant.retrieval import embed
from rag_assistant.retrieval.embed import DENSE_MODELS, Embedder, RetrievalError


@pytest.fixture
def fakes(monkeypatch):
    """Ganti kedua model dengan tiruan yang mencatat teks masuk."""
    seen = SimpleNamespace(dense=[], sparse=[], sparse_options={})

    class FakeDense:
        def __init__(self, model_name, **options):
            pass

        def embed(self, texts, **options):
            for text in texts:
                seen.dense.append(text)
                yield np.array([1.0, 0.0])

    class FakeSparse:
        def __init__(self, model_name, **options):
            seen.sparse_options = options

        def embed(self, texts, **options):
            for text in texts:
                seen.sparse.append(text)
                yield SimpleNamespace(indices=np.array([7]), values=np.array([0.5]))

        def query_embed(self, text):
            seen.sparse.append(text)
            yield SimpleNamespace(indices=np.array([7]), values=np.array([1]))

    monkeypatch.setattr(embed, "TextEmbedding", FakeDense)
    monkeypatch.setattr(embed, "SparseTextEmbedding", FakeSparse)
    return seen


@pytest.mark.parametrize("name", DENSE_MODELS)
def test_prefix_only_reaches_dense_model(fakes, name):
    embedder = Embedder(name)
    [document] = embedder.documents(["isi"])
    query = embedder.query("tanya")
    model = DENSE_MODELS[name]
    assert fakes.dense == [model.document_prefix + "isi", model.query_prefix + "tanya"]
    assert fakes.sparse == ["isi", "tanya"]
    assert document.dense == [1.0, 0.0]
    assert (document.sparse.indices, document.sparse.values) == ([7], [0.5])
    assert (query.sparse.indices, query.sparse.values) == ([7], [1.0])


def test_saved_vectors_skip_the_model(fakes):
    saved = np.array([[0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    embedder = Embedder("google/embeddinggemma-300m", document_vectors=saved)
    documents = embedder.documents(["satu", "dua"])
    assert [document.dense for document in documents] == saved.tolist()
    assert fakes.dense == []
    assert fakes.sparse == ["satu", "dua"]
    with pytest.raises(ValueError):
        embedder.documents(["satu"])


def test_bm25_runs_without_stemmer(fakes):
    Embedder("google/embeddinggemma-300m")
    assert fakes.sparse_options["disable_stemmer"] is True


def test_unknown_model_lists_choices():
    with pytest.raises(RetrievalError) as error:
        Embedder("salah")
    for name in DENSE_MODELS:
        assert name in str(error.value)


def test_failed_download_is_explained(fakes, monkeypatch):
    def offline(model_name, **options):
        raise ValueError("Could not load model")

    monkeypatch.setattr(embed, "TextEmbedding", offline)
    with pytest.raises(RetrievalError, match="internet"):
        Embedder("google/embeddinggemma-300m")
