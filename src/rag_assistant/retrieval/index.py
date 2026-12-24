import hashlib
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient, models

from rag_assistant.core.models import load_chunks
from rag_assistant.retrieval.embed import DENSE_MODELS, Embedder


def collection_name(chunks_path: Path, model_name: str) -> str:
    """Nama yang berubah setiap kali potongan, model, atau prefix-nya berubah."""
    model = DENSE_MODELS[model_name]
    settings = "\0".join([model_name, model.document_prefix, model.query_prefix])
    # Baris baru di akhir diabaikan, supaya tidak memicu pengisian ulang.
    content = chunks_path.read_bytes().rstrip(b"\n")
    digest = hashlib.sha256(content + settings.encode())
    return f"chunks-{digest.hexdigest()[:12]}"


def ensure_index(client: QdrantClient, embedder: Embedder, chunks_path: Path) -> str:
    """Isi koleksi jika belum ada atau belum lengkap, lalu kembalikan namanya."""
    collection = collection_name(chunks_path, embedder.model_name)
    chunks = load_chunks(chunks_path)
    exists = client.collection_exists(collection)
    if exists and client.count(collection).count == len(chunks):
        return collection
    # Vektor dibuat dulu, supaya koleksi lama tetap ada jika modelnya gagal.
    vectors = embedder.documents([chunk.text for chunk in chunks])
    if exists:
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config={
            "dense": models.VectorParams(
                size=len(vectors[0].dense), distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    client.upload_points(
        collection,
        [
            models.PointStruct(
                id=number,
                vector={"dense": vector.dense, "bm25": vector.sparse},
                payload=asdict(chunk),
            )
            for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ],
        wait=True,
    )
    return collection
