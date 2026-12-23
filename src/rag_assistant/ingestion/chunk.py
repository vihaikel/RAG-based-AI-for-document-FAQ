import re
import textwrap
from pathlib import PurePosixPath

from rag_assistant.core.models import Chunk
from rag_assistant.ingestion.extract import Page

SENTENCE_END = tuple(".;:?!")


def slugify(source: str) -> str:
    stem = PurePosixPath(source).with_suffix("").as_posix()
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")


def split_text(text: str, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Potong teks per baris, diutamakan di akhir kalimat, dengan tumpang tindih."""
    units = [unit for line in text.split("\n") for unit in textwrap.wrap(line, overlap)]
    parts: list[str] = []
    current: list[str] = []
    for unit in units:
        if _length([*current, unit]) > max_chars:
            cut = _best_cut(current, max_chars // 2)
            parts.append("\n".join(current[:cut]))
            current = _tail(current[:cut], overlap) + current[cut:]
        current.append(unit)
    if current:
        parts.append("\n".join(current))
    return parts


def _length(units: list[str]) -> int:
    return len("\n".join(units))


def _best_cut(units: list[str], min_chars: int) -> int:
    for cut in range(len(units), 0, -1):
        if _length(units[:cut]) < min_chars:
            break
        if units[cut - 1].endswith(SENTENCE_END):
            return cut
    return len(units)


def _tail(units: list[str], max_chars: int) -> list[str]:
    start = len(units)
    while start > 0 and _length(units[start - 1 :]) <= max_chars:
        start -= 1
    return units[start:]


def chunk_pages(pages: list[Page], source: str) -> list[Chunk]:
    slug = slugify(source)
    return [
        Chunk(
            id=f"{slug}-p{page.pdf_page:03d}-{number}",
            text=text,
            source=source,
            pdf_page=page.pdf_page,
            printed_page=page.printed_page,
            is_ocr=page.is_ocr,
        )
        for page in pages
        for number, text in enumerate(split_text(page.text), start=1)
    ]
