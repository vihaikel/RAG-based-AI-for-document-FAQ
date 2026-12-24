from pathlib import Path

import httpx2
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "ui" / "app.py"
QUESTION = "Berapa lama magang?"
EXAMPLES = [
    "Seberapa sering catatan kegiatan magang harus diisi?",
    "Berapa uang saku yang diterima mahasiswa magang setiap bulan?",
]
PRIVACY = (
    "Pertanyaan dikirim ke Gemini paket gratis, dan Google memakainya untuk "
    "meningkatkan produknya. Jangan memasukkan data pribadi."
)
STILL_READABLE = " Halaman yang relevan tetap bisa dibaca di bawah ini."
UNREACHABLE = "Layanan tidak bisa dihubungi. Pastikan API sudah berjalan, lalu coba lagi."
BROKEN = "Terjadi kesalahan di layanan. Coba lagi beberapa saat lagi."


def chunk(pdf_page, printed_page, text, is_ocr=False):
    return {
        "id": text,
        "text": text,
        "source": "policy/a.pdf",
        "pdf_page": pdf_page,
        "printed_page": printed_page,
        "is_ocr": is_ocr,
    }


PASSAGES = [
    chunk(113, 95, "Diisi setiap hari"),
    chunk(113, 95, "Logbook mahasiswa"),
    chunk(158, None, "Monitoring"),
]


def reply(status="answered", answer=None, citations=(), reason=None):
    return httpx2.Response(
        200,
        json={
            "status": status,
            "answer": answer,
            "citations": list(citations),
            "passages": PASSAGES,
            "reason": reason,
        },
    )


class FakeApi:
    """Pengganti httpx2.post yang mencatat pertanyaan."""

    def __init__(self):
        self.questions = []
        self.result = reply(answer="Setiap hari.", citations=PASSAGES)

    def post(self, url, json, timeout):
        assert url == "http://127.0.0.1:8000/ask"
        self.questions.append(json["question"])
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def api(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    fake = FakeApi()
    monkeypatch.setattr(httpx2, "post", fake.post)
    return fake


@pytest.fixture
def page(api):
    return AppTest.from_file(str(APP), default_timeout=20).run()


def button(page, label):
    [found] = [item for item in page.button if item.label == label]
    return found


def send(page, question=QUESTION):
    # Isian dan klik dikirim dalam satu run, seperti formulir di browser.
    page.text_input[0].set_value(question)
    button(page, "Tanya").click().run()


def sources(page):
    return [(item.label, item.proto.expanded) for item in page.expander]


def texts(element):
    return [item.value for item in element.text]


def shown(page):
    """Semua pesan dan judul bagian, selain isi halaman pedoman."""
    kinds = (page.markdown, page.info, page.warning, page.error, page.caption)
    return [item.value for kind in kinds for item in kind]


def test_first_visit_asks_nothing(page, api):
    assert page.title[0].value == "Tanya Pedoman Magang 2026"
    assert [item.label for item in page.button] == ["Tanya", *EXAMPLES]
    assert PRIVACY in shown(page)
    assert api.questions == []


def test_answer_shows_grouped_sources(page):
    send(page)
    assert texts(page)[0] == "Setiap hari."
    assert "**Sumber**" in shown(page)
    assert sources(page) == [("hlm. 95 (PDF 113)", True), ("PDF 158", False)]
    assert texts(page.expander[0]) == ["Diisi setiap hari", "Logbook mahasiswa"]
    assert PRIVACY in shown(page)


def test_ocr_page_is_marked(page, api):
    api.result = reply(answer="Tiap bulan.", citations=[chunk(68, 50, "Alur", is_ocr=True)])
    send(page)
    assert sources(page) == [("hlm. 50 (PDF 68) · hasil OCR", True)]


def test_not_found_shows_closest_pages(page, api):
    api.result = reply("not_found")
    send(page)
    assert (
        "Jawabannya tidak ditemukan di pedoman. Coba tulis pertanyaan dengan kata lain, "
        "atau tanyakan ke koordinator program studi."
    ) in shown(page)
    assert "**Halaman yang paling mendekati**" in shown(page)
    assert sources(page) == [("hlm. 95 (PDF 113)", False), ("PDF 158", False)]


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("quota", "Kuota harian Gemini sudah habis, jadi jawaban belum bisa disusun."),
        ("no_key", "API key Gemini belum diisi, jadi jawaban tidak bisa disusun."),
        ("unavailable", "Gemini sedang tidak bisa dipakai, jadi jawaban belum bisa disusun."),
        (
            "invalid_citation",
            "Jawaban tidak ditampilkan karena sumbernya tidak bisa dipastikan.",
        ),
    ],
)
def test_each_reason_has_its_message(page, api, reason, message):
    api.result = reply("retrieval_only", reason=reason)
    send(page)
    assert message + STILL_READABLE in shown(page)
    assert "**Halaman yang relevan**" in shown(page)
    assert sources(page) == [("hlm. 95 (PDF 113)", True), ("PDF 158", False)]


def test_text_is_shown_as_is(page, api):
    answer = "Biaya $5 dan $6 **tebal** <b>x</b>"
    api.result = reply(answer=answer, citations=PASSAGES)
    send(page)
    assert texts(page)[0] == answer


@pytest.mark.parametrize("question", EXAMPLES)
def test_example_sends_its_question(page, api, question):
    button(page, question).click().run()
    assert api.questions == [question]
    assert page.text_input[0].value == question
    assert texts(page)[0] == "Setiap hari."


def test_question_is_sent_once(page, api):
    send(page, f"  {QUESTION}  ")
    page.run()
    assert api.questions == [QUESTION]
    assert texts(page)[0] == "Setiap hari."


@pytest.mark.parametrize("question", ["ab", "     "])
def test_short_question_is_not_sent(page, api, question):
    send(page, question)
    assert "Tulis pertanyaan minimal 3 karakter." in shown(page)
    assert api.questions == []


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (httpx2.Response(503, json={"detail": "Nyalakan Qdrant"}), "Nyalakan Qdrant"),
        (httpx2.Response(503, json=[]), BROKEN),
        (httpx2.Response(500, text="Internal Server Error"), BROKEN),
        (httpx2.Response(200, text="<html>"), BROKEN),
        (httpx2.Response(200, json={}), BROKEN),
        (httpx2.ConnectError("mati"), UNREACHABLE),
        (httpx2.ReadTimeout("lambat"), UNREACHABLE),
    ],
    ids=["503", "503-aneh", "500", "bukan-json", "json-lain", "mati", "lambat"],
)
def test_failure_replaces_old_answer(page, api, result, message):
    send(page)
    api.result = result
    send(page, "Pertanyaan kedua")
    assert message in shown(page)
    assert texts(page) == []
    assert sources(page) == []
    assert len(page.exception) == 0
    assert PRIVACY in shown(page)
    assert page.text_input[0].value == "Pertanyaan kedua"
