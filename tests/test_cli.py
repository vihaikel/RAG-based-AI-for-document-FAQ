import pytest

from rag_assistant.core.models import load_chunks
from rag_assistant.ingestion import __main__ as cli


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "knowledge_base").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "chunks.jsonl").write_text("lama", encoding="utf-8")
    return tmp_path


def test_unknown_pdf_uses_default_profile(project, monkeypatch, capsys):
    (project / "knowledge_base" / "baru.pdf").touch()
    monkeypatch.setattr(cli, "read_raw_pages", lambda path: ["x" * 80, ""])
    assert cli.main(["chunks"]) == 0
    [chunk] = load_chunks(project / "data" / "chunks.jsonl")
    assert (chunk.source, chunk.pdf_page, chunk.printed_page) == ("baru.pdf", 1, None)
    assert "dilewati: 2" in capsys.readouterr().out


def test_empty_folder_keeps_old_chunks(project, capsys):
    assert cli.main(["chunks"]) == 1
    assert "knowledge_base" in capsys.readouterr().err
    assert (project / "data" / "chunks.jsonl").read_text(encoding="utf-8") == "lama"


def test_unreadable_pdf_keeps_old_chunks(project, capsys):
    (project / "knowledge_base" / "rusak.pdf").write_bytes(b"bukan pdf")
    assert cli.main(["chunks"]) == 1
    assert "rusak.pdf" in capsys.readouterr().err
    assert (project / "data" / "chunks.jsonl").read_text(encoding="utf-8") == "lama"
