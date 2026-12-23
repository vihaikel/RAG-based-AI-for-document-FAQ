from pathlib import Path

import pytest

from rag_assistant.ingestion.extract import (
    MissingOcrError,
    clean_text,
    read_raw_pages,
    select_pages,
)
from rag_assistant.ingestion.profiles import PROFILES, DocumentProfile

SOURCE = "policy/PEDOMAN MAGANG TAHUN 2026.pdf"
PEDOMAN = Path(__file__).parents[1] / "knowledge_base" / SOURCE


@pytest.mark.parametrize(
    ("pdf_page", "printed"),
    [
        (13, 11),
        (24, 6),
        (136, 118),
        (243, 21),
        (285, 63),
        (1, None),
        (18, None),
        (150, None),
    ],
)
def test_printed_page(pdf_page, printed):
    assert PROFILES[SOURCE].printed_page(pdf_page) == printed


def test_clean_text_removes_page_number_and_broken_characters():
    raw = "11\r\nmasing\ufffemasing \r\n\r\nNILAI = \ufffd\U0001d456\r\n"
    assert clean_text(raw, 11) == "masing-masing\nNILAI ="


def test_clean_text_keeps_chapter_number():
    assert clean_text("06\r\nPELAKSANAAN MAGANG", 46) == "06\nPELAKSANAAN MAGANG"


def test_select_pages(tmp_path):
    (tmp_path / "003.md").write_text("Pasal 1", encoding="utf-8")
    profile = DocumentProfile(ocr_pages=frozenset({3}), skip_pages=frozenset({4}))
    pages, skipped = select_pages(["x" * 80, "pendek", "", "y" * 80], profile, tmp_path)
    assert [(p.pdf_page, p.is_ocr) for p in pages] == [(1, False), (3, True)]
    assert skipped == [2, 4]


@pytest.mark.parametrize("content", [None, "  \n"])
def test_missing_or_empty_ocr_stops(tmp_path, content):
    if content is not None:
        (tmp_path / "001.md").write_text(content, encoding="utf-8")
    with pytest.raises(MissingOcrError, match="1"):
        select_pages([""], DocumentProfile(ocr_pages=frozenset({1})), tmp_path)


@pytest.mark.skipif(not PEDOMAN.exists(), reason="PDF tidak tersedia")
def test_real_document_page_counts(tmp_path):
    profile = PROFILES[SOURCE]
    for page in profile.ocr_pages:
        (tmp_path / f"{page:03d}.md").write_text("isi", encoding="utf-8")
    pages, skipped = select_pages(read_raw_pages(PEDOMAN), profile, tmp_path)
    assert (len(pages), len(skipped)) == (264, 35)
