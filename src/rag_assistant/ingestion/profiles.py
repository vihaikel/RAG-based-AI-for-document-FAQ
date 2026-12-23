from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentProfile:
    """Aturan halaman untuk satu dokumen. PDF tanpa profil memakai nilai kosong."""

    ocr_pages: frozenset[int] = frozenset()
    skip_pages: frozenset[int] = frozenset()
    # (halaman PDF awal, halaman PDF akhir, selisih dengan nomor cetak)
    printed_ranges: tuple[tuple[int, int, int], ...] = ()

    def printed_page(self, pdf_page: int) -> int | None:
        for first, last, offset in self.printed_ranges:
            if first <= pdf_page <= last:
                return pdf_page - offset
        return None


# Kuncinya path relatif terhadap knowledge_base/.
PROFILES = {
    "policy/PEDOMAN MAGANG TAHUN 2026.pdf": DocumentProfile(
        # 7-17 hasil scan Peraturan Rektor; sisanya diagram dan gambar informatif.
        ocr_pages=frozenset({*range(7, 18), 25, 68, 69, 70, 106, 161}),
        # Daftar isi: cocok dengan banyak kata kunci, tetapi tidak menjawab apa pun.
        skip_pages=frozenset({3, 4}),
        printed_ranges=((3, 17, 2), (19, 136, 18), (243, 285, 222)),
    ),
}
