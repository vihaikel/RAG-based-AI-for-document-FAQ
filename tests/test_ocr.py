from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors, types

from rag_assistant.ingestion import __main__ as cli
from rag_assistant.ingestion import ocr
from rag_assistant.ingestion.ocr import OcrError, ocr_document, transcribe
from rag_assistant.ingestion.profiles import PROFILES, DocumentProfile

PDF = Path("a.pdf")


@pytest.fixture(autouse=True)
def fake_render(monkeypatch):
    monkeypatch.setattr(ocr, "render_page", lambda pdf_path, pdf_page: b"png")


def fake_client(text, reason):
    candidate = SimpleNamespace(finish_reason=types.FinishReason(reason))
    response = SimpleNamespace(text=text, candidates=[candidate])
    models = SimpleNamespace(generate_content=lambda **kwargs: response)
    return SimpleNamespace(models=models)


def test_existing_pages_are_not_sent_again(tmp_path):
    (tmp_path / "007.md").write_text("sudah diperiksa", encoding="utf-8")
    assert ocr_document(PDF, [7, 8], tmp_path, lambda png: "baru", pause=0) == [8]
    assert (tmp_path / "007.md").read_text(encoding="utf-8") == "sudah diperiksa"


def test_empty_result_is_sent_again(tmp_path):
    (tmp_path / "007.md").write_text("\n", encoding="utf-8")
    assert ocr_document(PDF, [7], tmp_path, lambda png: "baru", pause=0) == [7]


def test_finished_pages_survive_a_failure(tmp_path):
    replies = iter(["halaman 7"])
    with pytest.raises(StopIteration):
        ocr_document(PDF, [7, 8], tmp_path, lambda png: next(replies), pause=0)
    assert [p.name for p in tmp_path.iterdir()] == ["007.md"]


def test_complete_transcription_is_returned():
    assert transcribe(fake_client(" Pasal 1 \n", "STOP"), "model", b"png") == "Pasal 1"


@pytest.mark.parametrize(("text", "reason"), [("", "STOP"), ("terpotong", "MAX_TOKENS")])
def test_incomplete_transcription_is_rejected(text, reason):
    with pytest.raises(OcrError):
        transcribe(fake_client(text, reason), "model", b"png")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "knowledge_base").mkdir()
    (tmp_path / "knowledge_base" / "a.pdf").touch()
    monkeypatch.setitem(PROFILES, "a.pdf", DocumentProfile(ocr_pages=frozenset({1})))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")


def test_ocr_without_api_key(project, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert cli.main(["ocr"]) == 1
    assert ".env" in capsys.readouterr().err


REJECTED = {"error": {"message": "gambar ditolak"}}


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (errors.APIError(429, REJECTED), "Kuota Gemini habis"),
        (errors.APIError(400, REJECTED), "gambar ditolak"),
        (httpx2.ConnectError("putus"), "Gemini tidak bisa dihubungi"),
    ],
)
def test_ocr_reports_gemini_errors(project, monkeypatch, capsys, error, message):
    def fail(client, model, png):
        raise error

    monkeypatch.setattr(cli, "transcribe", fail)
    assert cli.main(["ocr"]) == 1
    assert message in capsys.readouterr().err


def test_ocr_rejects_pages_outside_the_profile(project, capsys):
    assert cli.main(["ocr", "--pages", "99"]) == 1
    assert "99" in capsys.readouterr().err
