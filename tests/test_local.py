import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2
import numpy as np
import onnxruntime
import pytest
import streamlit as st
from fastembed.common.onnx_model import OnnxModel
from qdrant_client import QdrantClient, models
from streamlit.testing.v1 import AppTest

from rag_assistant.api import local
from rag_assistant.api.app import Services
from rag_assistant.core import config
from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.retrieval.embed import RetrievalError, Vectors
from rag_assistant.retrieval.index import collection_name, ensure_index
from rag_assistant.retrieval.vectors import save_vectors

PAGE = Path(__file__).parents[1] / "cloud" / "streamlit_app.py"
CHUNKS = [
    Chunk("a-p064-1", "Minimal 4 bulan", "policy/a.pdf", 64, 46, False),
    Chunk("a-p154-1", "Maksimal 6 bulan", "policy/a.pdf", 154, None, False),
]


class FakeEmbedder:
    def __init__(self, model_name, document_vectors=None):
        self.model_name = model_name
        self.document_vectors = document_vectors

    def documents(self, texts):
        sparse = models.SparseVector(indices=[1], values=[1.0])
        return [Vectors([1.0, float(number)], sparse) for number, _ in enumerate(texts)]

    def query(self, text):
        return Vectors([1.0, 0.0], models.SparseVector(indices=[], values=[]))


@pytest.fixture
def data(tmp_path, monkeypatch):
    save_chunks(tmp_path / "chunks.jsonl", CHUNKS)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(local, "Embedder", FakeEmbedder)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return tmp_path


@pytest.fixture
def services(data):
    qdrant, embedder = QdrantClient(":memory:"), FakeEmbedder(config.EMBEDDING_MODEL)
    collection = ensure_index(qdrant, embedder, data / "chunks.jsonl")
    return Services(embedder, qdrant, collection, len(CHUNKS), None)


@pytest.fixture
def port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


@pytest.fixture
def cloud(monkeypatch, port):
    """Halaman cloud di port kosong, dan cache yang tidak terbawa ke tes lain."""
    start_api = local.start_api
    monkeypatch.setattr(local, "start_api", lambda services: start_api(services, port))
    # Diisi halaman saat berjalan. Dengan setenv, nilainya dikembalikan setelah tes.
    monkeypatch.setenv("API_URL", "http://127.0.0.1:1")
    st.cache_resource.clear()
    yield lambda: AppTest.from_file(str(PAGE), default_timeout=20).run()
    st.cache_resource.clear()


def test_save_memory_reaches_onnx(monkeypatch):
    # Dicatat oleh monkeypatch, supaya fungsi aslinya kembali setelah tes.
    name = "add_extra_session_options"
    monkeypatch.setattr(OnnxModel, name, OnnxModel.__dict__[name])
    local.save_memory()
    local.save_memory()
    options = onnxruntime.SessionOptions()
    OnnxModel.add_extra_session_options(options, {"enable_cpu_mem_arena": False})
    assert options.get_session_config_entry("session.disable_prepacking") == "1"
    assert options.enable_cpu_mem_arena is False


def test_release_memory_runs_on_this_system():
    local.release_memory()


def test_local_services_use_saved_vectors(data, monkeypatch):
    monkeypatch.setattr(local, "save_memory", lambda: None)
    released = []
    monkeypatch.setattr(local, "release_memory", lambda: released.append(1))
    collection = collection_name(data / "chunks.jsonl", config.EMBEDDING_MODEL)
    dense = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    save_vectors(data / "vectors.npz", collection, dense)
    services = local.load_local_services()
    assert released == [1]
    assert np.array_equal(services.embedder.document_vectors, dense)
    assert services.collection == collection
    assert services.qdrant.count(collection).count == services.chunk_count == 2
    assert services.gemini is None
    monkeypatch.setenv("GEMINI_API_KEY", "untuk-tes")
    assert local.load_local_services().gemini is not None


def test_api_answers_over_http(services, port):
    url = local.start_api(services, port)
    assert url == f"http://127.0.0.1:{port}"
    assert httpx2.get(f"{url}/health").json() == {"status": "ready", "chunks": 2}
    reply = httpx2.post(f"{url}/ask", json={"question": "Berapa lama magang?"}).json()
    assert (reply["status"], reply["reason"]) == ("retrieval_only", "no_key")


# uvicorn mengakhiri thread-nya dengan SystemExit.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_busy_port_is_reported(services, port):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", port))
        busy.listen()
        with pytest.raises(RuntimeError, match=str(port)):
            local.start_api(services, port)


def test_cloud_page_starts_api_once(cloud, services, monkeypatch):
    loads = []

    def load():
        loads.append(1)
        time.sleep(0.5)
        return services

    monkeypatch.setattr(local, "load_local_services", load)
    with ThreadPoolExecutor(3) as visitors:
        pages = list(visitors.map(lambda _: cloud(), range(3)))
    assert len(loads) == 1
    for page in pages:
        assert page.title[0].value == "Tanya Pedoman Magang 2026"
        page.button[1].click().run()
        assert len(page.exception) == 0
        assert [item.label for item in page.expander] == ["hlm. 46 (PDF 64)", "PDF 154"]


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RetrievalError("Periksa koneksi internet"), "Periksa koneksi internet"),
        (OSError("rahasia"), "Aplikasi belum bisa dimulai. Coba buka ulang beberapa saat lagi."),
    ],
)
def test_cloud_page_recovers_from_failed_load(cloud, services, monkeypatch, error, message):
    def fail():
        raise error

    monkeypatch.setattr(local, "load_local_services", fail)
    page = cloud()
    assert [item.value for item in page.error] == [message]
    assert len(page.exception) == 0
    assert len(page.text_input) == 0

    monkeypatch.setattr(local, "load_local_services", lambda: services)
    page.run()
    assert len(page.error) == 0
    assert len(page.text_input) == 1
