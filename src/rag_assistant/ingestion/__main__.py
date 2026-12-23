import argparse
import os
import sys
from functools import partial
from pathlib import Path

import httpx2
from google import genai
from google.genai import errors

from rag_assistant.core import config
from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.ingestion.chunk import chunk_pages, slugify
from rag_assistant.ingestion.extract import IngestionError, read_raw_pages, select_pages
from rag_assistant.ingestion.ocr import ocr_document, transcribe
from rag_assistant.ingestion.profiles import PROFILES, DocumentProfile


def find_pdfs(knowledge_dir: Path) -> dict[str, Path]:
    """Petakan path relatif setiap PDF ke lokasinya."""
    paths = sorted(p for p in knowledge_dir.rglob("*") if p.suffix.lower() == ".pdf")
    if not paths:
        raise IngestionError(f"Tidak ada PDF di folder {knowledge_dir}")
    return {path.relative_to(knowledge_dir).as_posix(): path for path in paths}


def build_chunks(knowledge_dir: Path, data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, path in find_pdfs(knowledge_dir).items():
        profile = PROFILES.get(source, DocumentProfile())
        ocr_dir = data_dir / "ocr" / slugify(source)
        pages, skipped = select_pages(read_raw_pages(path), profile, ocr_dir)
        document_chunks = chunk_pages(pages, source)
        chunks += document_chunks
        print(source)
        print(f"  jumlah halaman terpakai: {len(pages)}")
        print(f"  halaman PDF dilewati: {', '.join(map(str, skipped)) or '-'}")
        print(f"  jumlah potongan: {len(document_chunks)}")
    save_chunks(data_dir / "chunks.jsonl", chunks)
    return chunks


def run_ocr(knowledge_dir: Path, data_dir: Path, requested: frozenset[int]) -> None:
    """Jalankan OCR untuk halaman di profil, atau hanya `requested` jika diisi."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise IngestionError(
            "GEMINI_API_KEY belum diisi. Isi di file .env, lalu jalankan: "
            "uv run --env-file .env python -m rag_assistant.ingestion ocr"
        )
    documents = find_pdfs(knowledge_dir)
    ocr_pages = {
        source: PROFILES.get(source, DocumentProfile()).ocr_pages for source in documents
    }
    unknown = requested.difference(*ocr_pages.values())
    if unknown:
        raise IngestionError(f"Bukan halaman OCR di profil dokumen: {sorted(unknown)}")
    read = partial(transcribe, genai.Client(api_key=api_key), config.GEMINI_MODEL)
    for source, path in documents.items():
        pages = ocr_pages[source] & requested if requested else ocr_pages[source]
        print(source)
        written = ocr_document(path, sorted(pages), data_dir / "ocr" / slugify(source), read)
        print(f"  halaman baru: {len(written)}, sudah ada: {len(pages) - len(written)}")


def page_numbers(value: str) -> frozenset[int]:
    return frozenset(int(number) for number in value.split(","))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_assistant.ingestion")
    commands = parser.add_subparsers(dest="command", required=True)
    ocr = commands.add_parser("ocr", help="transkripsikan halaman bergambar dengan Gemini")
    ocr.add_argument("--pages", type=page_numbers, default=frozenset(), metavar="7,8")
    commands.add_parser("chunks", help="buat data/chunks.jsonl dari PDF dan hasil OCR")
    args = parser.parse_args(argv)
    try:
        if args.command == "ocr":
            run_ocr(config.KNOWLEDGE_DIR, config.DATA_DIR, args.pages)
        else:
            build_chunks(config.KNOWLEDGE_DIR, config.DATA_DIR)
    except IngestionError as error:
        message = str(error)
    except errors.APIError as error:
        message = f"Gemini menolak permintaan ({error.code}): {error.message}"
        if error.code == 429:
            message = (
                "Kuota Gemini habis. Halaman yang selesai sudah tersimpan; "
                "jalankan lagi perintah yang sama nanti."
            )
    except httpx2.TransportError as error:
        message = f"Gemini tidak bisa dihubungi: {error}"
    else:
        return 0
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
