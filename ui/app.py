import os

import httpx2
import streamlit as st

API_URL = os.environ.get("API_URL") or "http://127.0.0.1:8000"
# Lebih lama daripada batas waktu Gemini di API (30 detik).
TIMEOUT_SECONDS = 45

EXAMPLES = (
    "Seberapa sering catatan kegiatan magang harus diisi?",
    "Berapa uang saku yang diterima mahasiswa magang setiap bulan?",
)
REASONS = {
    "no_key": "API key Gemini belum diisi, jadi jawaban tidak bisa disusun.",
    "quota": "Kuota harian Gemini sudah habis, jadi jawaban belum bisa disusun.",
    "unavailable": "Gemini sedang tidak bisa dipakai, jadi jawaban belum bisa disusun.",
    "invalid_citation": "Jawaban tidak ditampilkan karena sumbernya tidak bisa dipastikan.",
}
UNREACHABLE = "Layanan tidak bisa dihubungi. Pastikan API sudah berjalan, lalu coba lagi."
BROKEN = "Terjadi kesalahan di layanan. Coba lagi beberapa saat lagi."


def ask(question: str) -> dict:
    """Kembalikan balasan API, atau {"error": pesan} jika gagal."""
    try:
        response = httpx2.post(
            f"{API_URL}/ask", json={"question": question}, timeout=TIMEOUT_SECONDS
        )
        body = response.json()
    except httpx2.TransportError:
        return {"error": UNREACHABLE}
    except ValueError:
        return {"error": BROKEN}
    if response.status_code == 200 and "status" in body:
        return body
    if response.status_code == 503 and "detail" in body:
        return {"error": body["detail"]}
    return {"error": BROKEN}


def page_label(chunk: dict) -> str:
    label = f"PDF {chunk['pdf_page']}"
    if chunk["printed_page"] is not None:
        label = f"hlm. {chunk['printed_page']} ({label})"
    return f"{label} · hasil OCR" if chunk["is_ocr"] else label


def show_pages(title: str, chunks: list[dict], open_first: bool = True) -> None:
    """Tampilkan potongan, digabung per halaman."""
    pages: dict[tuple, list[dict]] = {}
    for chunk in chunks:
        pages.setdefault((chunk["source"], chunk["pdf_page"]), []).append(chunk)
    st.markdown(f"**{title}**")
    for number, page in enumerate(pages.values()):
        with st.expander(page_label(page[0]), expanded=open_first and number == 0):
            for chunk in page:
                st.text(chunk["text"])


def show_result(result: dict) -> None:
    # Teks dari Gemini dan PDF memakai st.text, karena st.markdown menafsirkan $ dan **.
    if "error" in result:
        st.error(result["error"])
    elif result["status"] == "answered":
        st.text(result["answer"])
        show_pages("Sumber", result["citations"])
    elif result["status"] == "not_found":
        st.info(
            "Jawabannya tidak ditemukan di pedoman. Coba tulis pertanyaan dengan kata lain, "
            "atau tanyakan ke koordinator program studi."
        )
        show_pages("Halaman yang paling mendekati", result["passages"], open_first=False)
    else:
        st.warning(
            f"{REASONS[result['reason']]} Halaman yang relevan tetap bisa dibaca di bawah ini."
        )
        show_pages("Halaman yang relevan", result["passages"])


def use_example(question: str) -> None:
    st.session_state.question = question
    st.session_state.example_clicked = True


st.set_page_config(page_title="Tanya Pedoman Magang 2026")
st.title("Tanya Pedoman Magang 2026")
st.caption("Jawaban diambil dari dokumen pedoman, lengkap dengan halaman sumbernya.")

with (
    st.form("ask", border=False),
    st.container(horizontal=True, vertical_alignment="bottom"),
):
    st.text_input("Pertanyaan Anda", key="question", max_chars=500)
    submitted = st.form_submit_button("Tanya", type="primary")
with st.container(horizontal=True):
    for example in EXAMPLES:
        st.button(example, on_click=use_example, args=(example,), wrap=True)

st.divider()
results = st.empty()
# Ditampilkan sebelum menunggu API, karena Streamlit meredupkan bagian yang belum dijalankan.
st.caption(
    "Pertanyaan dikirim ke Gemini paket gratis, dan Google memakainya untuk "
    "meningkatkan produknya. Jangan memasukkan data pribadi."
)

if st.session_state.pop("example_clicked", False) or submitted:
    question = st.session_state.question.strip()
    if len(question) < 3:
        st.session_state.result = {"error": "Tulis pertanyaan minimal 3 karakter."}
    else:
        # Menggantikan hasil lama, supaya tidak terlihat sebagai jawaban pertanyaan baru.
        with results, st.spinner("Mencari jawaban..."):
            st.session_state.result = ask(question)
if "result" in st.session_state:
    with results.container():
        show_result(st.session_state.result)
