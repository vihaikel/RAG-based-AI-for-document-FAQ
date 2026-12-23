import io
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import pypdfium2 as pdfium
from google import genai
from google.genai import types

from rag_assistant.ingestion.extract import IngestionError, ocr_path

# Menjaga laju di bawah 5 permintaan per menit pada paket gratis.
PAUSE_SECONDS = 13
TIMEOUT_MS = 120_000

PROMPT = """\
Salin semua teks pada gambar halaman dokumen ini persis seperti aslinya, dalam bahasa aslinya.
Pertahankan nomor pasal, ayat, huruf, dan urutan baca. Pisahkan paragraf dengan baris baru.
Untuk diagram atau tabel, tulis setiap langkah atau baris secara berurutan beserta labelnya.
Abaikan logo, hiasan, dan nomor halaman. Jika ada bagian yang tidak terbaca, tulis [tidak terbaca].
Jangan menambahkan penjelasan, ringkasan, atau format Markdown."""


class OcrError(IngestionError):
    pass


def render_page(pdf_path: Path, pdf_page: int) -> bytes:
    with pdfium.PdfDocument(pdf_path) as pdf:
        image = pdf[pdf_page - 1].render(scale=2.5).to_pil()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def transcribe(client: genai.Client, model: str, png: bytes) -> str:
    response = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=png, mime_type="image/png"), PROMPT],
        config=types.GenerateContentConfig(
            temperature=0, http_options=types.HttpOptions(timeout=TIMEOUT_MS)
        ),
    )
    reason = response.candidates[0].finish_reason if response.candidates else None
    text = (response.text or "").strip()
    if reason != types.FinishReason.STOP or not text:
        raise OcrError(f"Transkripsi Gemini kosong atau terpotong (alasan: {reason})")
    return text


def ocr_document(
    pdf_path: Path,
    pages: Iterable[int],
    out_dir: Path,
    read: Callable[[bytes], str],
    pause: float = PAUSE_SECONDS,
) -> list[int]:
    """Transkripsikan halaman yang belum punya hasil. Setiap halaman langsung disimpan."""
    written: list[int] = []
    for page in pages:
        path = ocr_path(out_dir, page)
        if path.exists() and path.read_text(encoding="utf-8").strip():
            continue
        if written:
            time.sleep(pause)
        print(f"  OCR halaman PDF {page}", flush=True)
        text = read(render_page(pdf_path, page))
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8", newline="\n")
        written.append(page)
    return written
