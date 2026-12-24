import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google import genai
from pydantic import BaseModel, StringConstraints
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from rag_assistant.core import config
from rag_assistant.core.answer import Reason, Status, answer_question
from rag_assistant.core.models import Chunk, load_chunks
from rag_assistant.retrieval.embed import Embedder
from rag_assistant.retrieval.index import collection_name
from rag_assistant.retrieval.search import search

QDRANT_DOWN = "Qdrant tidak bisa dihubungi. Nyalakan dengan: docker compose up -d qdrant"
NOT_INDEXED = (
    "Data pencarian belum lengkap. Isi dengan: uv run python -m rag_assistant.retrieval index"
)


@dataclass(frozen=True)
class Services:
    embedder: Embedder
    qdrant: QdrantClient
    collection: str
    chunk_count: int
    gemini: genai.Client | None


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)
    ]


class AskResponse(BaseModel):
    status: Status
    answer: str | None
    citations: list[Chunk]
    passages: list[Chunk]
    reason: Reason | None


class HealthResponse(BaseModel):
    status: str
    chunks: int


def load_services() -> Services:
    """Muat model dan klien. Qdrant belum dihubungi, jadi API bisa mulai lebih dulu."""
    chunks_path = config.DATA_DIR / "chunks.jsonl"
    api_key = os.environ.get("GEMINI_API_KEY")
    return Services(
        embedder=Embedder(config.EMBEDDING_MODEL),
        qdrant=QdrantClient(url=config.QDRANT_URL, check_compatibility=False),
        collection=collection_name(chunks_path, config.EMBEDDING_MODEL),
        chunk_count=len(load_chunks(chunks_path)),
        gemini=genai.Client(api_key=api_key) if api_key else None,
    )


def create_app(load: Callable[[], Services] = load_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = load()
        yield

    app = FastAPI(title="RAG Doc Assistant", lifespan=lifespan)

    # Bawaan FastAPI menyalin isi permintaan ke balasan, dan gagal (500) jika
    # isinya memuat karakter Unicode yang rusak.
    @app.exception_handler(RequestValidationError)
    def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.exception_handler(ResponseHandlingException)
    def qdrant_down(request: Request, error: ResponseHandlingException) -> JSONResponse:
        return JSONResponse({"detail": QDRANT_DOWN}, status_code=503)

    @app.exception_handler(UnexpectedResponse)
    def qdrant_refused(request: Request, error: UnexpectedResponse) -> JSONResponse:
        detail = NOT_INDEXED if error.status_code == 404 else QDRANT_DOWN
        return JSONResponse({"detail": detail}, status_code=503)

    # Memakai def biasa, supaya model dan Gemini tidak menahan permintaan lain.
    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        services: Services = request.app.state.services
        vectors = services.embedder.query(body.question)
        passages = search(services.qdrant, services.collection, vectors)
        if not passages:
            raise HTTPException(503, NOT_INDEXED)
        answer = answer_question(services.gemini, config.GEMINI_MODEL, body.question, passages)
        return AskResponse(
            status=answer.status,
            answer=answer.text,
            citations=list(answer.citations),
            passages=passages,
            reason=answer.reason,
        )

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        services: Services = request.app.state.services
        if services.qdrant.count(services.collection).count != services.chunk_count:
            raise HTTPException(503, NOT_INDEXED)
        return HealthResponse(status="ready", chunks=services.chunk_count)

    return app


app = create_app()
