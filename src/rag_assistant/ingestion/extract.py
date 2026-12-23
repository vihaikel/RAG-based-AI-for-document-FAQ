import re
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from rag_assistant.ingestion.profiles import DocumentProfile

MIN_CHARS = 60
# Sisa rumus yang hurufnya sudah rusak di dalam PDF.
BROKEN_CHARS = re.compile("[\ufffd\U0001d400-\U0001d7ff]")


class IngestionError(ValueError):
    """Masalah yang bisa diperbaiki pengguna; pesannya ditampilkan apa adanya."""


class MissingOcrError(IngestionError):
    pass


@dataclass(frozen=True)
class Page:
    pdf_page: int
    text: str
    printed_page: int | None
    is_ocr: bool


def ocr_path(ocr_dir: Path, pdf_page: int) -> Path:
    return ocr_dir / f"{pdf_page:03d}.md"


def read_raw_pages(pdf_path: Path) -> list[str]:
    try:
        with pdfium.PdfDocument(pdf_path) as pdf:
            return [pdf[i].get_textpage().get_text_range() for i in range(len(pdf))]
    except pdfium.PdfiumError as error:
        raise IngestionError(f"{pdf_path.name} tidak bisa dibaca: {error}") from error


def clean_text(raw: str, printed_page: int | None = None) -> str:
    # pdfium menandai tanda hubung di ujung baris dengan U+FFFE.
    text = BROKEN_CHARS.sub("", raw.replace("\ufffe", "-"))
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    number = str(printed_page)
    if lines and lines[0] == number:
        lines = lines[1:]
    if lines and lines[-1] == number:
        lines = lines[:-1]
    return "\n".join(lines)


def select_pages(
    raw: list[str], profile: DocumentProfile, ocr_dir: Path
) -> tuple[list[Page], list[int]]:
    """Kembalikan halaman yang dipakai dan nomor halaman PDF yang dilewati."""
    pages, skipped, missing = [], [], []
    for number, text in enumerate(raw, start=1):
        is_ocr = number in profile.ocr_pages
        if is_ocr:
            path = ocr_path(ocr_dir, number)
            text = path.read_text(encoding="utf-8") if path.exists() else ""
            if not text.strip():
                missing.append(number)
                continue
        elif number in profile.skip_pages or len(text.strip()) < MIN_CHARS:
            skipped.append(number)
            continue
        printed = profile.printed_page(number)
        pages.append(Page(number, clean_text(text, printed), printed, is_ocr))
    if missing:
        raise MissingOcrError(
            f"Hasil OCR belum ada atau kosong untuk halaman PDF {missing}. "
            "Jalankan dulu perintah ocr."
        )
    return pages, skipped
