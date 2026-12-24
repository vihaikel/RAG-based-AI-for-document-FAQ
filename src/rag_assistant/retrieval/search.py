from typing import Literal

from qdrant_client import QdrantClient, models

from rag_assistant.core.models import Chunk
from rag_assistant.retrieval.embed import Vectors

Mode = Literal["bm25", "dense", "hybrid"]

# Kandidat dari setiap jalur sebelum digabung.
CANDIDATES = 20


def search(
    client: QdrantClient,
    collection: str,
    vectors: Vectors,
    mode: Mode = "hybrid",
    limit: int = 5,
) -> list[Chunk]:
    """Cari potongan paling relevan lewat kata kunci, makna, atau gabungannya."""
    if mode == "hybrid":
        query = {
            "prefetch": [
                models.Prefetch(query=vectors.dense, using="dense", limit=CANDIDATES),
                models.Prefetch(query=vectors.sparse, using="bm25", limit=CANDIDATES),
            ],
            "query": models.FusionQuery(fusion=models.Fusion.RRF),
        }
    else:
        query = {
            "query": vectors.dense if mode == "dense" else vectors.sparse,
            "using": mode,
        }
    # Qdrant mengacak urutan skor yang sama, dan itu sering terjadi di RRF. Semua
    # kandidat diambil, lalu skor yang sama diurutkan menurut urutan di dokumen.
    response = client.query_points(
        collection, **query, limit=2 * CANDIDATES, with_payload=True
    )
    points = sorted(response.points, key=lambda point: (-point.score, point.id))
    return [Chunk(**point.payload) for point in points[:limit]]
