import json
from dataclasses import asdict
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from google.genai import types
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_assistant.api.app import Services, create_app
from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.retrieval.embed import DENSE_MODELS, Vectors
from rag_assistant.retrieval.index import ensure_index

CHUNKS = [
    Chunk("a-p064-1", "Minimal 4 bulan", "policy/a.pdf", 64, 46, False),
    Chunk("a-p154-1", "Maksimal 6 bulan", "policy/a.pdf", 154, None, False),
    Chunk("a-p013-1", "Pasal 7", "policy/a.pdf", 13, 11, True),
]
FIELDS = {"status", "answer", "citations", "passages", "reason"}


class FakeEmbedder:
    model_name = next(iter(DENSE_MODELS))

    def __init__(self):
        self.questions = []

    def documents(self, texts):
        return [
            Vectors([1.0, rank / 10], models.SparseVector(indices=[rank], values=[1.0]))
            for rank, _ in enumerate(texts)
        ]

    def query(self, text):
        self.questions.append(text)
        return Vectors([1.0, 0.0], models.SparseVector(indices=[], values=[]))


class FakeGemini:
    def __init__(self):
        self.calls = 0
        self.reply = {"found": True, "answer": "Minimal 4 bulan.", "citations": [1]}
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **request):
        self.calls += 1
        candidate = SimpleNamespace(finish_reason=types.FinishReason.STOP)
        return SimpleNamespace(text=json.dumps(self.reply), candidates=[candidate])


@pytest.fixture
def services(tmp_path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(path, CHUNKS)
    qdrant, embedder = QdrantClient(":memory:"), FakeEmbedder()
    collection = ensure_index(qdrant, embedder, path)
    return Services(embedder, qdrant, collection, len(CHUNKS), FakeGemini())


@pytest.fixture
def api(services):
    with TestClient(create_app(lambda: services)) as client:
        yield client


def ask(api, question="Berapa lama magang?"):
    return api.post("/ask", json={"question": question})


def fail_with(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def test_ask_returns_each_status(api, services):
    passages = [asdict(chunk) for chunk in CHUNKS]

    answered = ask(api)
    assert answered.status_code == 200
    assert answered.json() == {
        "status": "answered",
        "answer": "Minimal 4 bulan.",
        "citations": passages[:1],
        "passages": passages,
        "reason": None,
    }

    services.gemini.reply = {"found": False, "answer": "", "citations": []}
    not_found = ask(api)
    assert not_found.status_code == 200
    assert not_found.json() == {
        "status": "not_found",
        "answer": None,
        "citations": [],
        "passages": passages,
        "reason": None,
    }

    services.gemini.reply = {"found": True, "answer": "Tanpa sumber", "citations": []}
    retrieval_only = ask(api)
    assert retrieval_only.status_code == 200
    assert retrieval_only.json() == {
        "status": "retrieval_only",
        "answer": None,
        "citations": [],
        "passages": passages,
        "reason": "invalid_citation",
    }


@pytest.mark.parametrize("question", ["ab", "     ", "x" * 501, None])
def test_invalid_question_is_rejected(api, services, question):
    assert ask(api, question).status_code == 422
    assert services.embedder.questions == []


@pytest.mark.parametrize("body", [b"bukan json", b'{"question": "abc\\ud800"}'])
def test_unreadable_body_is_rejected(api, body):
    response = api.post("/ask", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


@pytest.mark.parametrize("question", ["abc", "x" * 500])
def test_question_is_trimmed(api, services, question):
    assert ask(api, f"  {question}  ").status_code == 200
    assert services.embedder.questions == [question]


def test_qdrant_down_then_up(api, services, monkeypatch):
    down = fail_with(ResponseHandlingException(httpx2.ConnectError("mati")))
    with monkeypatch.context() as patch:
        patch.setattr(services.qdrant, "query_points", down)
        patch.setattr(services.qdrant, "count", down)
        for response in (ask(api), api.get("/health")):
            assert response.status_code == 503
            assert "docker compose up -d qdrant" in response.json()["detail"]
    assert services.gemini.calls == 0
    assert ask(api).status_code == 200
    assert api.get("/health").status_code == 200


def test_missing_collection(api, services, monkeypatch):
    missing = fail_with(UnexpectedResponse(404, "Not Found", b"", httpx2.Headers()))
    monkeypatch.setattr(services.qdrant, "query_points", missing)
    monkeypatch.setattr(services.qdrant, "count", missing)
    for response in (ask(api), api.get("/health")):
        assert response.status_code == 503
        assert "python -m rag_assistant.retrieval index" in response.json()["detail"]
    assert services.gemini.calls == 0


def test_empty_collection(api, services):
    services.qdrant.delete(services.collection, points_selector=[0, 1, 2])
    for response in (ask(api), api.get("/health")):
        assert response.status_code == 503
        assert "python -m rag_assistant.retrieval index" in response.json()["detail"]
    assert services.gemini.calls == 0


def test_health_requires_complete_collection(api, services):
    ready = api.get("/health")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "chunks": 3}
    services.qdrant.delete(services.collection, points_selector=[2])
    assert api.get("/health").status_code == 503
