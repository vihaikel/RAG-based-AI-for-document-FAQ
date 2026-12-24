# RAG Doc Assistant

Aplikasi tanya jawab atas Pedoman Magang 2026 Universitas Negeri Surabaya (299 halaman). Setiap jawaban menyebut halaman sumbernya, dan aplikasi mengatakan "tidak ditemukan" jika jawabannya tidak ada di dokumen.

**[Coba aplikasinya](https://intern-guide-ai.streamlit.app/)** tanpa memasang apa pun. Aplikasi tidur setelah 12 jam tanpa pengunjung. Jika sedang tidur, tekan tombol untuk membangunkannya dan tunggu beberapa menit.

![Demo: satu pertanyaan dijawab beserta sumbernya, satu lagi ditolak karena tidak ada di pedoman](docs/demo.gif)

## Hasil evaluasi

Diukur dengan 20 pertanyaan test yang tidak dipakai saat memilih model atau memeriksa instruksi: 16 bisa dijawab dari dokumen, 4 tidak.

| Ukuran | Hasil |
|---|---|
| Halaman yang benar ada di 5 hasil pencarian teratas (Recall@5) | 14/16 |
| Pertanyaan yang terjawab | 15/16 |
| Mengutip halaman yang benar | 14 dari 15 jawaban |
| Isi jawaban sesuai jawaban acuan | 14/16 |
| Isi jawaban didukung halaman yang dikutip | 15 dari 15 jawaban |
| Menolak pertanyaan yang jawabannya tidak ada di dokumen | 4/4 |

Laporan lengkap: [pencarian](evaluation/results/retrieval.md), [jawaban](evaluation/results/answers.md), dan [hasil per pertanyaan](evaluation/results/answers.jsonl).

## Menjalankan

Yang diperlukan: Docker dengan Compose, ruang disk sekitar 3 GB, dan internet untuk pertama kali.

```bash
git clone https://github.com/vihaikel/RAG-based-AI-for-document-QnA.git
cd RAG-based-AI-for-document-QnA
docker compose up
```

Buka <http://127.0.0.1:8501> setelah layanan `ui` menyala. Tekan Ctrl+C untuk berhenti.

- **Pertama kali** memerlukan sekitar 8 menit di laptop 12 thread: membuat image, mengunduh model embedding (1,2 GB), lalu mengisi Qdrant. Berikutnya sekitar 15 detik, dan tidak memerlukan internet kecuali untuk Gemini.
- **Tanpa API key**, aplikasi menampilkan halaman yang relevan tanpa menyusun jawaban.
- **Dengan jawaban:** buat API key gratis di [Google AI Studio](https://aistudio.google.com/apikey), jalankan `cp .env.example .env`, isi `GEMINI_API_KEY`, lalu jalankan `docker compose up` lagi.
- **Port sudah dipakai?** Ganti angka port yang di tengah di `compose.yaml`. Misalnya, `127.0.0.1:8502:8501` membuka aplikasi di port 8502.

Semua port hanya terbuka di komputer sendiri (`127.0.0.1`).

## Cara kerja

```mermaid
flowchart LR
    subgraph sekali[Disiapkan sekali]
        PDF --> Teks[Ekstraksi dan OCR] --> Potongan[417 potongan teks] --> Isi[Embedding]
    end
    Isi --> Qdrant[(Qdrant)]
    UI[Streamlit] -->|pertanyaan| API[FastAPI]
    API -->|pencarian gabungan| Qdrant
    API -->|5 potongan| Gemini
    Gemini -->|jawaban dan nomor kutipan| API
```

1. Teks diambil per halaman. Halaman hasil scan dan diagram dibaca dengan OCR, dan hasil untuk halaman scan diperiksa manusia.
2. Setiap potongan berasal dari satu halaman saja, supaya kutipannya tepat.
3. Qdrant mencari berdasarkan makna (`google/embeddinggemma-300m`, berjalan lokal di CPU) dan kata kunci (BM25), lalu menggabungkan peringkatnya.
4. Gemini menjawab hanya dari lima potongan teratas dan menyebut nomor potongan yang dipakai.
5. API memeriksa nomor itu. Jawaban tanpa kutipan yang sah tidak ditampilkan.

## Keputusan teknis

| Keputusan | Alasan |
|---|---|
| Pencarian gabungan | Di set dev menemukan 14/16 halaman, sedangkan makna saja atau kata kunci saja 13/16 |
| Set dev dan test dipisah | Di set test, makna saja ternyata mendapat 16/16. Pilihannya tidak diganti, karena memilih berdasarkan set test membuat angkanya tidak jujur |
| Dibandingkan dengan jawaban acuan | Jawaban bisa didukung sumber tetapi tidak menjawab pertanyaan. Ini terjadi pada satu pertanyaan test |
| Tetap berguna saat Gemini gagal | Jika kuota habis atau Gemini tidak bisa dihubungi, halaman yang relevan tetap tampil beserta alasannya |
| Tanpa LangChain atau LlamaIndex | Alurnya pendek, dan logikanya terlihat langsung di kode |

## Keterbatasan

- Dari 32 pertanyaan yang bisa dijawab (dev dan test), 4 gagal. Semuanya karena pencarian tidak menemukan halaman yang benar.
- Set test hanya 20 pertanyaan dan dijalankan satu kali, jadi satu pertanyaan sangat memengaruhi angkanya.
- Kesesuaian jawaban dinilai oleh model yang sama dengan penjawabnya. Sepuluh penilaian diperiksa manusia, dan semuanya disetujui.
- Rumus nilai di 19 halaman formulir (halaman PDF 248-288) rusak di dokumen aslinya, jadi tidak bisa ditanyakan.
- Setiap pertanyaan berdiri sendiri. Aplikasi tidak mengingat percakapan sebelumnya.
- Google memakai isi permintaan di paket gratis Gemini untuk meningkatkan produknya. Jangan memasukkan data pribadi.
- Docker Compose baru diuji di Windows 11 dengan Docker Desktop (`linux/amd64`).

## Pengembangan

Memerlukan [uv](https://docs.astral.sh/uv/). Tes berjalan tanpa internet, API key, atau Docker:

```bash
uv sync
uv run pytest
```

Menjalankan tanpa kontainer, kecuali Qdrant:

```bash
docker compose up -d qdrant
uv run python -m rag_assistant.retrieval index
uv run --env-file .env uvicorn rag_assistant.api.app:app --host 127.0.0.1 --port 8000
uv run streamlit run ui/app.py   # di terminal lain
```

Mengulang evaluasi, setelah Qdrant terisi:

```bash
uv run python -m evaluation.retrieval                     # mengunduh model pembanding, 1,1 GB
uv run --env-file .env python -m evaluation.answers test  # paling banyak 40 panggilan Gemini
uv run python -m evaluation.answers report                # hanya membuat ulang laporan
```

Pertanyaan yang hasilnya sudah tersimpan tidak dikirim ulang ke Gemini. Untuk mengukur dari awal, hapus `evaluation/results/answers.jsonl` dan `evaluation/human_review.json`.

| Folder | Isi |
|---|---|
| `src/rag_assistant/` | Pemrosesan dokumen, pencarian, penyusunan jawaban, dan API |
| `ui/` | Tampilan Streamlit |
| `cloud/` | Berkas masuk untuk Streamlit Community Cloud: tampilan, API, dan Qdrant di satu proses |
| `evaluation/` | Pertanyaan uji, skrip, dan hasil |
| `data/` | Hasil OCR, potongan teks, dan vektornya. Setelah potongan berubah, jalankan `uv run python -m rag_assistant.retrieval export` |
| `tests/` | Tes otomatis |
