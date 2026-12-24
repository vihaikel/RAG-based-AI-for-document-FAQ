# Hasil evaluasi pencarian

Dibuat oleh `python -m evaluation.retrieval`. Pertanyaan yang tidak bisa dijawab
tidak ikut dihitung. MRR dihitung dari lima hasil teratas.

## Set dev (16 pertanyaan, untuk memilih model)

| Model | Jalur | Recall@5 | MRR |
|---|---|---|---|
| `google/embeddinggemma-300m` | Kata kunci | 0,81 (13/16) | 0,65 |
| `google/embeddinggemma-300m` | Makna | 0,81 (13/16) | 0,75 |
| `google/embeddinggemma-300m` | Gabungan | 0,88 (14/16) | 0,83 |
| `Qwen/Qwen3-Embedding-0.6B-Q` | Kata kunci | 0,81 (13/16) | 0,65 |
| `Qwen/Qwen3-Embedding-0.6B-Q` | Makna | 0,81 (13/16) | 0,70 |
| `Qwen/Qwen3-Embedding-0.6B-Q` | Gabungan | 0,88 (14/16) | 0,84 |

Model terpilih: `google/embeddinggemma-300m`, berdasarkan Recall@5 jalur gabungan. Selisih satu
pertanyaan dianggap seri, dan model yang pengisiannya lebih cepat dipilih.

## Set test (16 pertanyaan, angka yang dilaporkan)

| Model | Jalur | Recall@5 | MRR |
|---|---|---|---|
| `google/embeddinggemma-300m` | Kata kunci | 0,88 (14/16) | 0,65 |
| `google/embeddinggemma-300m` | Makna | 1,00 (16/16) | 0,75 |
| `google/embeddinggemma-300m` | Gabungan | 0,88 (14/16) | 0,76 |
