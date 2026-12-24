import pytest
from qdrant_client import QdrantClient, models

from rag_assistant.core import config
from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.retrieval import __main__ as cli
from rag_assistant.retrieval.embed import DENSE_MODELS, RetrievalError, Vectors
from rag_assistant.retrieval.index import collection_name, ensure_index

GEMMA, QWEN = DENSE_MODELS
CHUNKS = [
    Chunk("a-p013-1", "Pasal 7", "policy/a.pdf", 13, 11, True),
    Chunk("a-p064-1", "Waktu pelaksanaan", "policy/a.pdf", 64, 46, False),
    Chunk("a-p150-1", "Lampiran", "policy/a.pdf", 150, None, False),
]


class FakeEmbedder:
    model_name = QWEN

    def __init__(self):
        self.calls = 0

    def documents(self, texts):
        self.calls += 1
        return [
            Vectors([1.0, float(number)], models.SparseVector(indices=[number], values=[1.0]))
            for number in range(len(texts))
        ]


class BrokenEmbedder(FakeEmbedder):
    def documents(self, texts):
        raise RetrievalError("model gagal")


@pytest.fixture
def chunks_path(tmp_path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(path, CHUNKS)
    return path


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def test_name_changes_with_content_and_model(chunks_path):
    name = collection_name(chunks_path, QWEN)
    assert name == collection_name(chunks_path, QWEN)
    assert name != collection_name(chunks_path, GEMMA)
    save_chunks(chunks_path, CHUNKS[:1])
    assert name != collection_name(chunks_path, QWEN)


def test_name_ignores_final_newline(chunks_path):
    name = collection_name(chunks_path, QWEN)
    chunks_path.write_bytes(chunks_path.read_bytes().rstrip(b"\n"))
    assert collection_name(chunks_path, QWEN) == name


def test_index_stores_every_chunk(client, chunks_path):
    collection = ensure_index(client, FakeEmbedder(), chunks_path)
    points, _ = client.scroll(collection, limit=10)
    assert [Chunk(**point.payload) for point in points] == CHUNKS


def test_complete_index_is_skipped(client, chunks_path):
    embedder = FakeEmbedder()
    first = ensure_index(client, embedder, chunks_path)
    assert ensure_index(client, embedder, chunks_path) == first
    assert embedder.calls == 1


def test_incomplete_index_is_rebuilt(client, chunks_path):
    collection = ensure_index(client, FakeEmbedder(), chunks_path)
    client.delete(collection, models.PointIdsList(points=[1]))
    assert client.count(collection).count == 2
    ensure_index(client, FakeEmbedder(), chunks_path)
    assert client.count(collection).count == 3


def test_failed_embedding_keeps_old_collection(client, chunks_path):
    collection = ensure_index(client, FakeEmbedder(), chunks_path)
    client.delete(collection, models.PointIdsList(points=[1]))
    with pytest.raises(RetrievalError):
        ensure_index(client, BrokenEmbedder(), chunks_path)
    assert client.count(collection).count == 2


def test_cli_explains_when_qdrant_is_down(monkeypatch, capsys):
    monkeypatch.setattr(config, "QDRANT_URL", "http://127.0.0.1:1")
    assert cli.main(["index"]) == 1
    assert "docker compose up -d qdrant" in capsys.readouterr().err
