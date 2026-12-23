from rag_assistant.ingestion.chunk import chunk_pages, split_text
from rag_assistant.ingestion.extract import Page


def test_short_and_empty_text():
    assert split_text("Pasal 1") == ["Pasal 1"]
    assert split_text("") == []


def test_long_text_is_bounded_overlapping_and_complete():
    lines = [f"Baris {i} tentang ketentuan magang." for i in range(100)]
    parts = split_text("\n".join(lines))
    assert len(parts) > 1 and all(len(p) <= 1200 for p in parts)
    assert all(b.split("\n")[0] in a.split("\n") for a, b in zip(parts, parts[1:]))
    assert set("\n".join(parts).split("\n")) == set(lines)


def test_split_prefers_the_end_of_a_sentence():
    lines = ["kata " * 20 + "akhir."] * 8 + ["kata " * 20 + "bersambung"] * 8
    first = split_text("\n".join(lines))[0]
    assert first.endswith("akhir.")


def test_single_long_paragraph_is_split():
    words = [f"kata{i}" for i in range(600)]
    parts = split_text(" ".join(words))
    assert all(len(p) <= 1200 for p in parts)
    assert set(" ".join(parts).split()) == set(words)


def test_chunk_ids_and_pages():
    page = Page(13, "Pasal 7", 11, True)
    [chunk] = chunk_pages([page], "policy/PEDOMAN MAGANG TAHUN 2026.pdf")
    assert chunk.id == "policy-pedoman-magang-tahun-2026-p013-1"
    assert (chunk.pdf_page, chunk.printed_page, chunk.is_ocr) == (13, 11, True)
