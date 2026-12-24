import argparse
import sys

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from rag_assistant.core import config
from rag_assistant.retrieval.embed import Embedder, RetrievalError
from rag_assistant.retrieval.index import ensure_index
from rag_assistant.retrieval.vectors import save_vectors


def run_index() -> tuple[QdrantClient, str]:
    client = QdrantClient(url=config.QDRANT_URL, check_compatibility=False)
    # Diperiksa dulu, supaya Qdrant yang mati ketahuan sebelum model dimuat.
    client.get_collections()
    embedder = Embedder(config.EMBEDDING_MODEL)
    collection = ensure_index(client, embedder, config.DATA_DIR / "chunks.jsonl")
    print(f"{collection}: {client.count(collection).count} potongan, {embedder.model_name}")
    return client, collection


def run_export() -> None:
    client, collection = run_index()
    count = client.count(collection).count
    # Id titik adalah urutan potongan di chunks.jsonl.
    points = client.retrieve(
        collection, ids=range(count), with_payload=False, with_vectors=["dense"]
    )
    points.sort(key=lambda point: point.id)
    path = config.DATA_DIR / "vectors.npz"
    save_vectors(path, collection, np.array([point.vector["dense"] for point in points]))
    print(f"{path}: {len(points)} vektor")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_assistant.retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="isi Qdrant dari data/chunks.jsonl")
    commands.add_parser("export", help="simpan vektor dari Qdrant ke data/vectors.npz")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            run_export()
        else:
            run_index()
    except RetrievalError as error:
        message = str(error)
    except ResponseHandlingException:
        message = (
            f"Qdrant tidak bisa dihubungi di {config.QDRANT_URL}. "
            "Nyalakan dengan: docker compose up -d qdrant"
        )
    else:
        return 0
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
