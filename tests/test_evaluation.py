import json
from pathlib import Path

import pytest

from evaluation.retrieval import choose_model, first_hit, recall_and_mrr
from rag_assistant.core.models import load_chunks
from rag_assistant.retrieval.embed import DENSE_MODELS

ROOT = Path(__file__).parents[1]
GEMMA, QWEN = DENSE_MODELS


def test_first_hit():
    assert first_hit([9, 4, 7], [7, 4]) == 2
    assert first_hit([9], [4]) is None


def test_recall_and_mrr():
    assert recall_and_mrr([1, 2, None, 4]) == (0.75, 0.4375)


@pytest.mark.parametrize(
    ("gemma", "qwen", "winner"),
    [(15, 13, GEMMA), (13, 15, QWEN), (14, 15, GEMMA), (15, 14, GEMMA), (15, 15, GEMMA)],
)
def test_near_tie_goes_to_faster_model(gemma, qwen, winner):
    assert choose_model({GEMMA: gemma, QWEN: qwen}) == winner


def test_question_set_matches_spec():
    lines = (ROOT / "evaluation" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    chunks = load_chunks(ROOT / "data" / "chunks.jsonl")
    known_pages = {chunk.pdf_page for chunk in chunks}
    ocr_pages = {chunk.pdf_page for chunk in chunks if chunk.is_ocr}

    assert [question["id"] for question in questions] == [f"q{n:02d}" for n in range(1, 41)]
    from_ocr = 0
    for split in ("dev", "test"):
        members = [question for question in questions if question["split"] == split]
        answerable = [question for question in members if question["pages"]]
        ocr_only = [question for question in answerable if ocr_pages.issuperset(question["pages"])]
        assert (len(answerable), len(members)) == (16, 20)
        assert ocr_only
        from_ocr += len(ocr_only)
    assert from_ocr >= 6
    for question in questions:
        assert known_pages.issuperset(question["pages"]), question["id"]
        assert 3 <= len(question["question"]) <= 500, question["id"]
        assert question["answer"], question["id"]
