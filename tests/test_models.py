from rag_assistant.core.models import Chunk, load_chunks, save_chunks


def test_chunks_round_trip(tmp_path):
    chunks = [
        Chunk("a-p013-1", "Pasal 7 — résumé", "policy/a.pdf", 13, 11, True),
        Chunk("a-p150-1", "Lampiran", "policy/a.pdf", 150, None, False),
    ]
    path = tmp_path / "data" / "chunks.jsonl"
    save_chunks(path, chunks)
    assert load_chunks(path) == chunks
    assert b"\r\n" not in path.read_bytes()
    assert "—" in path.read_text(encoding="utf-8")
