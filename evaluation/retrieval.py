"""Bandingkan model embedding dan jalur pencarian: python -m evaluation.retrieval

Model dipilih dari set dev. Set test hanya dihitung untuk model terpilih.
"""

import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from rag_assistant.core import config
from rag_assistant.retrieval.embed import DENSE_MODELS, Embedder
from rag_assistant.retrieval.index import ensure_index
from rag_assistant.retrieval.search import search

QUESTIONS_PATH = Path("evaluation/questions.jsonl")
RESULTS_PATH = Path("evaluation/results/retrieval.md")
MODES = {"bm25": "Kata kunci", "dense": "Makna", "hybrid": "Gabungan"}

# Waktu membuat vektor, diukur di CPU laptop 12 thread dengan 16 potongan.
SECONDS_PER_CHUNK = {
    "google/embeddinggemma-300m": 0.27,
    "Qwen/Qwen3-Embedding-0.6B-Q": 1.90,
}

Ranks = dict[str, list[int | None]]


def first_hit(found: list[int], expected: list[int]) -> int | None:
    """Peringkat halaman benar yang pertama, dihitung dari 1."""
    for rank, page in enumerate(found, start=1):
        if page in expected:
            return rank
    return None


def recall_and_mrr(ranks: list[int | None]) -> tuple[float, float]:
    hits = [rank for rank in ranks if rank]
    return len(hits) / len(ranks), sum(1 / rank for rank in hits) / len(ranks)


def choose_model(hits: dict[str, int]) -> str:
    """Terbanyak menang. Selisih satu pertanyaan dianggap seri: yang tercepat menang."""
    best = max(hits.values())
    tied = [name for name, count in hits.items() if best - count <= 1]
    return min(tied, key=SECONDS_PER_CHUNK.__getitem__)


def rank_questions(
    client: QdrantClient, collection: str, embedder: Embedder, questions: list[dict]
) -> Ranks:
    ranks: Ranks = {mode: [] for mode in MODES}
    for question in questions:
        vectors = embedder.query(question["question"])
        for mode in MODES:
            found = search(client, collection, vectors, mode)
            pages = [chunk.pdf_page for chunk in found]
            ranks[mode].append(first_hit(pages, question["pages"]))
    return ranks


def table_rows(model_name: str, ranks: Ranks) -> list[str]:
    rows = []
    for mode, label in MODES.items():
        recall, mrr = recall_and_mrr(ranks[mode])
        found = sum(rank is not None for rank in ranks[mode])
        scores = f"{recall:.2f} ({found}/{len(ranks[mode])}) | {mrr:.2f}".replace(".", ",")
        rows.append(f"| `{model_name}` | {label} | {scores} |")
    return rows


def main() -> None:
    lines = QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
    answerable = [question for question in map(json.loads, lines) if question["pages"]]
    dev = [question for question in answerable if question["split"] == "dev"]
    test = [question for question in answerable if question["split"] == "test"]
    client = QdrantClient(url=config.QDRANT_URL, check_compatibility=False)

    header = ["| Model | Jalur | Recall@5 | MRR |", "|---|---|---|---|"]
    dev_rows: list[str] = []
    hits: dict[str, int] = {}
    for name in DENSE_MODELS:
        embedder = Embedder(name)
        collection = ensure_index(client, embedder, config.DATA_DIR / "chunks.jsonl")
        ranks = rank_questions(client, collection, embedder, dev)
        dev_rows += table_rows(name, ranks)
        hits[name] = sum(rank is not None for rank in ranks["hybrid"])
        missed = [q["id"] for q, rank in zip(dev, ranks["hybrid"], strict=True) if not rank]
        print(f"{name}: dev yang tidak ditemukan: {', '.join(missed) or '-'}")

    chosen = choose_model(hits)
    embedder = Embedder(chosen)
    collection = ensure_index(client, embedder, config.DATA_DIR / "chunks.jsonl")
    test_rows = table_rows(chosen, rank_questions(client, collection, embedder, test))

    report = [
        "# Hasil evaluasi pencarian",
        "",
        "Dibuat oleh `python -m evaluation.retrieval`. Pertanyaan yang tidak bisa dijawab",
        "tidak ikut dihitung. MRR dihitung dari lima hasil teratas.",
        "",
        f"## Set dev ({len(dev)} pertanyaan, untuk memilih model)",
        "",
        *header,
        *dev_rows,
        "",
        f"Model terpilih: `{chosen}`, berdasarkan Recall@5 jalur gabungan. Selisih satu",
        "pertanyaan dianggap seri, dan model yang pengisiannya lebih cepat dipilih.",
        "",
        f"## Set test ({len(test)} pertanyaan, angka yang dilaporkan)",
        "",
        *header,
        *test_rows,
        "",
    ]
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text("\n".join(report), encoding="utf-8", newline="\n")
    print("\n".join(report))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
