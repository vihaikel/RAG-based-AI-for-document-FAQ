import json
from types import SimpleNamespace

import pytest
from google.genai import errors, types
from qdrant_client import QdrantClient, models

from evaluation import answers
from evaluation.answers import (
    Record,
    Verdict,
    build_report,
    judge,
    load_records,
    pick_for_review,
    run,
    summarize,
)
from rag_assistant.api.app import Services
from rag_assistant.core.models import Chunk, save_chunks
from rag_assistant.retrieval.embed import DENSE_MODELS, Vectors
from rag_assistant.retrieval.index import ensure_index

CHUNKS = [
    Chunk("a-p064-1", "Minimal 4 bulan", "a.pdf", 64, 46, False),
    Chunk("a-p154-1", "Maksimal 6 bulan", "a.pdf", 154, None, False),
    Chunk("a-p013-1", "Pasal 7", "a.pdf", 13, 11, True),
]
PAGES = {chunk.id: chunk.pdf_page for chunk in CHUNKS}
FOUND = {"found": True, "answer": "Minimal 4 bulan.", "citations": [1]}
NOT_FOUND = {"found": False, "answer": "", "citations": []}
GOOD = {"supported": True, "correct": True, "note": "Sesuai."}
BUSY = errors.APIError(503, {})
NO_QUOTA = errors.APIError(429, {})


def question(id, pages=(64,), split="dev"):
    return {
        "id": id,
        "split": split,
        "question": f"Pertanyaan {id}?",
        "answer": f"Acuan {id}",
        "pages": list(pages),
    }


QUESTIONS = [question("q01"), question("q02"), question("q03", pages=())]


class FakeEmbedder:
    model_name = next(iter(DENSE_MODELS))

    def documents(self, texts):
        return [
            Vectors([1.0, rank / 10], models.SparseVector(indices=[rank], values=[1.0]))
            for rank, _ in enumerate(texts)
        ]

    def query(self, text):
        return Vectors([1.0, 0.0], models.SparseVector(indices=[], values=[]))


class FakeGemini:
    """Membalas sesuai urutan `replies`, dan mencatat setiap permintaan."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        candidate = SimpleNamespace(finish_reason=types.FinishReason.STOP)
        return SimpleNamespace(text=json.dumps(reply), candidates=[candidate])


@pytest.fixture
def evaluate(tmp_path):
    """Jalankan evaluasi dengan balasan yang ditentukan. Berkas hasilnya dipakai bersama."""
    chunks_path = tmp_path / "chunks.jsonl"
    save_chunks(chunks_path, CHUNKS)
    qdrant, embedder = QdrantClient(":memory:"), FakeEmbedder()
    collection = ensure_index(qdrant, embedder, chunks_path)
    path = tmp_path / "answers.jsonl"

    def start(*replies, questions=QUESTIONS, **options):
        gemini = FakeGemini(*replies)
        services = Services(embedder, qdrant, collection, len(CHUNKS), gemini)
        stopped = run(questions, services, path, pause=0, **options)
        saved = {id: record for (_, id), record in load_records(path).items()}
        return SimpleNamespace(stopped=stopped, calls=len(gemini.requests), records=saved)

    return start


def test_each_answer_is_judged_once(evaluate):
    result = evaluate(FOUND, GOOD, FOUND, GOOD, NOT_FOUND)
    assert result.stopped is None
    assert result.calls == 5
    assert [record.status for record in result.records.values()] == [
        "answered",
        "answered",
        "not_found",
    ]
    assert result.records["q01"].cited == ["a-p064-1"]
    assert result.records["q01"].verdict == Verdict(**GOOD)
    assert result.records["q03"].verdict is None


def test_finished_questions_are_not_sent_again(evaluate):
    evaluate(FOUND, GOOD, FOUND, GOOD, NOT_FOUND)
    again = evaluate()
    assert (again.stopped, again.calls) == (None, 0)


def test_stops_on_quota_and_resumes(evaluate):
    first = evaluate(FOUND, GOOD, FOUND, NO_QUOTA)
    assert (first.stopped, first.calls) == ("quota", 4)
    assert first.records["q02"].verdict is None
    second = evaluate(GOOD, NOT_FOUND)
    assert (second.stopped, second.calls) == (None, 2)
    assert second.records["q02"].verdict == Verdict(**GOOD)


def test_unavailable_question_is_retried_next_time(evaluate):
    first = evaluate(BUSY, FOUND, GOOD, NOT_FOUND)
    assert first.stopped == "unavailable"
    assert list(first.records) == ["q02", "q03"]
    second = evaluate(FOUND, GOOD)
    assert (second.stopped, second.calls) == (None, 2)
    assert list(second.records) == ["q01", "q02", "q03"]


def test_stops_after_three_failures_in_a_row(evaluate):
    questions = [question(f"q0{number}") for number in range(1, 6)]
    result = evaluate(BUSY, BUSY, BUSY, questions=questions)
    assert (result.stopped, result.calls) == ("unavailable", 3)


def test_call_limit_includes_failures(evaluate):
    result = evaluate(BUSY, FOUND, GOOD, max_calls=3)
    assert (result.stopped, result.calls) == ("limit", 3)


def test_hidden_answer_is_a_result(evaluate):
    result = evaluate({**FOUND, "citations": []}, questions=QUESTIONS[:1])
    assert result.stopped is None
    assert result.records["q01"].reason == "invalid_citation"


def test_changed_config_starts_over(evaluate, monkeypatch):
    evaluate(FOUND, GOOD, questions=QUESTIONS[:1])
    monkeypatch.setattr(answers, "JUDGE_RULES", "aturan baru")
    assert evaluate(FOUND, GOOD, questions=QUESTIONS[:1]).calls == 2


def test_judge_separates_rules_and_reference():
    client = FakeGemini(GOOD)
    assert judge(client, "model", QUESTIONS[0], "Empat bulan.", CHUNKS[:1]) == Verdict(**GOOD)
    [request] = client.requests
    assert request["contents"] == (
        "POTONGAN DOKUMEN\n[1] (halaman PDF 64)\nMinimal 4 bulan\n\n"
        "PERTANYAAN\nPertanyaan q01?\n\n"
        "JAWABAN YANG DIPERIKSA\nEmpat bulan.\n\n"
        "JAWABAN ACUAN\nAcuan q01"
    )
    assert request["config"].system_instruction == answers.JUDGE_RULES


def record(id, status="answered", cited=("a-p064-1",), supported=True, correct=True, **fields):
    verdict = None
    if status == "answered":
        verdict = Verdict(supported=supported, correct=correct, note=f"Catatan {id}")
    return Record(
        id=id,
        config="x",
        status=status,
        answer="Jawaban" if verdict else None,
        cited=list(cited) if verdict else [],
        verdict=verdict,
        **fields,
    )


def test_summary():
    questions = [
        *(question(f"q0{number}") for number in range(1, 5)),
        question("q05", pages=()),
        question("q06", pages=()),
    ]
    records = [
        record("q01"),
        record("q02", cited=["a-p154-1"], correct=False),
        record("q03", "not_found"),
        record("q04", "retrieval_only", reason="invalid_citation"),
        record("q05", "not_found"),
        record("q06", supported=False, correct=False),
    ]
    assert summarize(questions, {item.id: item for item in records}, PAGES) == {
        "Terjawab": (2, 4),
        "Kutipan tepat": (1, 2),
        "Sesuai acuan": (1, 4),
        "Menolak dengan benar": (1, 2),
        "Didukung sumber": (2, 3),
    }


def test_report_marks_unfinished_and_empty_values():
    questions = [question("q01"), question("q02"), question("q21", split="test")]
    records = {"q01": record("q01", "not_found")}
    report = build_report(questions, records, PAGES, {})
    assert "| Terjawab | 0% (0/2) | 0% (0/1) |" in report
    assert "| Kutipan tepat | - | - |" in report
    assert "Sementara. Belum selesai: q02, q21" in report
    finished = {id: record(id) for id in ("q01", "q02", "q21")}
    assert "Sementara" not in build_report(questions, finished, PAGES, {})


def test_report_shows_human_agreement():
    questions = [question("q21", split="test"), question("q22", split="test")]
    records = {id: record(id) for id in ("q21", "q22")}
    report = build_report(questions, records, PAGES, {"q21": True, "q22": False})
    assert "1 dari 2 penilaian" in report


def test_review_starts_with_negative_verdicts():
    records = [record(f"q{number}") for number in range(21, 36)]
    records[4] = record("q25", supported=False)
    records[9] = record("q30", correct=False)
    records[14] = record("q35", "not_found")
    picked = [item.id for item in pick_for_review(records)]
    assert picked[:2] == ["q25", "q30"]
    assert len(set(picked)) == 10
    assert "q35" not in picked
    assert picked == [item.id for item in pick_for_review(records)]


def test_missing_key(monkeypatch, capsys):
    monkeypatch.setattr(
        answers, "load_services", lambda: Services(None, None, "x", 3, gemini=None)
    )
    assert answers.main(["dev"]) == 1
    assert "--env-file .env" in capsys.readouterr().err
