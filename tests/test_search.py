from dataclasses import asdict
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.retrieval.embed import DENSE_MODELS, Vectors
from rag_assistant.retrieval.index import ensure_index
from rag_assistant.retrieval.search import search

# Urutan makna: A, C, lima pengisi, B. Urutan kata kunci: B, C, sisanya tidak cocok.
# Pengisi menjauhkan B di jalur makna, supaya C yang unggul setelah digabung.
IDS = ["A", "C", "d", "e", "f", "g", "h", "B"]
WORD_WEIGHTS = {"B": 2.0, "C": 1.0}


def words(weight):
    return models.SparseVector(indices=[7], values=[weight])


class FakeEmbedder:
    model_name = next(iter(DENSE_MODELS))

    def documents(self, texts):
        return [
            Vectors(
                [1.0, rank / 10],
                words(WORD_WEIGHTS[text])
                if text in WORD_WEIGHTS
                else models.SparseVector(indices=[8], values=[1.0]),
            )
            for rank, text in enumerate(texts)
        ]


@pytest.fixture
def find(tmp_path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(path, [Chunk(id, id, "a.pdf", 1, None, False) for id in IDS])
    client = QdrantClient(":memory:")
    collection = ensure_index(client, FakeEmbedder(), path)

    def run(mode, sparse=words(1.0)):
        found = search(client, collection, Vectors([1.0, 0.0], sparse), mode)
        return [chunk.id for chunk in found]

    return run


def test_each_mode_ranks_by_its_own_vector(find):
    assert find("dense") == ["A", "C", "d", "e", "f"]
    assert find("bm25") == ["B", "C"]


def test_hybrid_prefers_chunk_found_by_both(find):
    found = find("hybrid")
    assert found[0] == "C"
    assert len(found) == 5


@pytest.mark.parametrize("server_order", [[0, 1, 2], [2, 1, 0]])
def test_equal_scores_follow_document_order(server_order):
    """Qdrant mengacak urutan skor yang sama; hasil pencarian tidak boleh ikut acak."""
    points = [
        models.ScoredPoint(
            id=number,
            version=0,
            score=0.5,
            payload=asdict(Chunk(str(number), "", "a.pdf", 1, None, False)),
        )
        for number in server_order
    ]
    client = SimpleNamespace(
        query_points=lambda *args, limit, **kwargs: SimpleNamespace(points=points[:limit])
    )
    found = search(client, "koleksi", Vectors([1.0, 0.0], words(1.0)), limit=2)
    assert [chunk.id for chunk in found] == ["0", "1"]


def test_question_without_known_words_still_finds_by_meaning(find):
    assert find("hybrid", models.SparseVector(indices=[], values=[]))[0] == "A"
