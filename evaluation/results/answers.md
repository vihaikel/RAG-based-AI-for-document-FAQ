# Hasil evaluasi jawaban

Dibuat oleh `python -m evaluation.answers` dengan model `gemini-3.5-flash-lite`.
Set dev dipakai untuk memeriksa instruksi. Angka yang dilaporkan adalah set test.

| Ukuran | Dev | Test |
|---|---|---|
| Terjawab | 88% (14/16) | 94% (15/16) |
| Kutipan tepat | 100% (14/14) | 93% (14/15) |
| Sesuai acuan | 88% (14/16) | 88% (14/16) |
| Menolak dengan benar | 100% (4/4) | 100% (4/4) |
| Didukung sumber | 100% (14/14) | 100% (15/15) |

- **Terjawab:** pertanyaan yang jawabannya ada di dokumen dan dijawab.
- **Kutipan tepat:** dari yang terjawab itu, sedikitnya satu halaman yang dikutip
  adalah halaman acuan. Dihitung tanpa LLM.
- **Sesuai acuan:** isi pokoknya sama dengan jawaban acuan. Dinilai Gemini.
- **Menolak dengan benar:** pertanyaan yang jawabannya tidak ada di dokumen, dan
  sistem mengatakan tidak ditemukan. Dihitung tanpa LLM.
- **Didukung sumber:** semua isi jawaban ada di potongan yang dikutip. Dinilai Gemini.

## Pertanyaan yang bermasalah

| No | Set | Pertanyaan | Masalah |
|---|---|---|---|
| q01 | dev | Apakah semua mahasiswa UNESA harus ikut mobilitas akademik, atau boleh dilewati? | tidak terjawab |
| q14 | dev | Seberapa besar pengaruh nilai dari perusahaan terhadap nilai akhir magang? | tidak terjawab |
| q22 | test | Kegiatan apa saja yang termasuk Program Mahasiswa Berdampak? | kutipan bukan halaman acuan, tidak sesuai acuan |
| q33 | test | Apakah perusahaan tempat magang boleh meminta bayaran dari mahasiswa? | tidak terjawab |

## Keterbatasan

- Set test hanya 20 pertanyaan dan dijalankan satu kali. Satu pertanyaan mengubah
  angkanya 6 poin (dari 16) atau 25 poin (dari 4).
- Penilainya model yang sama dengan penjawabnya, jadi kesalahan yang sama bisa lolos.
- Pemilik projek menyetujui 10 dari 10 penilaian
  yang diperiksa. Contohnya tidak acak, karena penilaian negatif didahulukan.
