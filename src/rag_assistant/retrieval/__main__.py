import argparse
import sys

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from rag_assistant.core import config
from rag_assistant.retrieval.embed import Embedder, RetrievalError
from rag_assistant.retrieval.index import ensure_index


def run_index() -> None:
    client = QdrantClient(url=config.QDRANT_URL, check_compatibility=False)
    # Diperiksa dulu, supaya Qdrant yang mati ketahuan sebelum model dimuat.
    client.get_collections()
    embedder = Embedder(config.EMBEDDING_MODEL)
    collection = ensure_index(client, embedder, config.DATA_DIR / "chunks.jsonl")
    print(f"{collection}: {client.count(collection).count} potongan, {embedder.model_name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag_assistant.retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="isi Qdrant dari data/chunks.jsonl")
    parser.parse_args(argv)
    try:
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
