# Chatbot RAG Pedoman Akademik, Skripsi, dan Magang (FTI UAJY)

Projek UAS Pembelajaran Mendalam (Gasal 2026/2027), Universitas Atma Jaya Yogyakarta. Kelompok: **KelDL** | Kelas: **A**

Chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang menjawab pertanyaan seputar tiga dokumen:

- Pedoman Akademik Fakultas Teknologi Industri UAJY 2026-2027
- Pedoman Skripsi 2024
- Pedoman Magang 2025

Jawaban hanya berdasarkan isi dokumen. Jika informasi tidak ada, chatbot menolak menjawab. Jika pertanyaan ambigu, chatbot meminta klarifikasi.

## Tautan

- Aplikasi (Streamlit Cloud): https://uaspembelajaranmendalam.streamlit.app/
- Dataset (3 PDF korpus): https://drive.google.com/drive/folders/1J76xQPizBUR5RESW9mCgt6UJ9OKuyj_m?usp=sharing
- Repository: https://github.com/ocicuky/UAS_DL

## Arsitektur

| Tahap | Implementasi |
| --- | --- |
| Memuat korpus | `pypdf`, ekstraksi teks per halaman, pembersihan, metadata (nama file dan halaman) |
| Chunking | 900 karakter, overlap 150 (1.305 chunk) |
| Deduplikasi | Di Pedoman Akademik, halaman PDF yang bersebelahan berisi teks yang sama. Chunk yang hampir identik (kemiripan kosinus > 0,97, sumber sama) digabung dan nomor halamannya disimpan di `pages` (846 chunk) |
| Embedding | `intfloat/multilingual-e5-small` (prefix `passage:` dan `query:`, vektor dinormalisasi) |
| Vector store | FAISS `IndexFlatIP` (cosine similarity); embedding dan chunk disimpan di `MODEL_RAG_CHAT_KelDL.h5` |
| Retrieval | **Hybrid**: pencarian embedding (FAISS) + BM25 (`rank_bm25`), digabung dengan Reciprocal Rank Fusion; default k = 8 |
| Generasi | Groq `openai/gpt-oss-20b`, temperature 0, jawaban hanya dari konteks dengan sitasi `[n]`; batas konteks 10.000 karakter |
| Query rewriting | Pertanyaan lanjutan (mis. "Kalau untuk skripsi?") ditulis ulang oleh LLM menjadi pertanyaan mandiri sebelum pencarian dokumen |
| Evaluasi | Recall@k dan Precision@k, skor kebenaran dan grounding 0-5 oleh LLM penilai `openai/gpt-oss-120b` |

## Hasil evaluasi (test set 20 pertanyaan: 17 dalam cakupan, 3 di luar cakupan atau ambigu)

Recall dan Precision setelah deduplikasi dan hybrid retrieval:

| k | Recall@k | Precision@k |
| --- | --- | --- |
| 1 | 0,65 | 0,65 |
| 3 | 0,76 | 0,37 |
| 4 | 0,82 | 0,31 |
| 5 | 0,88 | 0,29 |
| 8 | 0,94 | 0,20 |
| 10 | 0,94 | 0,16 |

Perbandingan dengan evaluasi awal (embedding saja, tanpa deduplikasi, k = 4):

| Metrik | Awal | Sekarang |
| --- | --- | --- |
| Recall@4 | 0,71 | 0,82 |
| Recall@10 | 0,88 | 0,94 |
| Rata-rata kebenaran (0-5) | 3,30 | 4,35 |
| Rata-rata grounding (0-5) | 4,60 | 4,70 |

Evaluasi retrieval dihitung pada k = 1, 3, 4, 5, 8, 10. Generasi jawaban di notebook dan di aplikasi memakai k = 8. Analisis kegagalan lengkap ada di notebook (bagian 9).

## Struktur repository

```
.
├── Notebook_RAG_CHAT_A_KelDL.ipynb   # notebook RAG (korpus sampai evaluasi)
├── MODEL_RAG_CHAT_KelDL.h5           # embedding dan chunk (vector store)
├── MainStreamlit_A_KelDL.py          # aplikasi chatbot Streamlit
├── requirements.txt
├── predictions.json                  # prediksi test set beserta sumber dan skor
├── test_set.json
├── screenshots/                      # tangkapan layar pengujian aplikasi
└── README.md
```

## Menjalankan secara lokal

```
pip install -r requirements.txt
export GROQ_API_KEY="isi_api_key_groq"     # Windows PowerShell: $env:GROQ_API_KEY="..."
streamlit run MainStreamlit_A_KelDL.py
```

API key gratis dari https://console.groq.com. Alternatifnya, isi di kolom sidebar aplikasi. Saat pertama kali dijalankan, model embedding (sekitar 470 MB) diunduh otomatis.

## Deploy di Streamlit Cloud

1. Unggah semua berkas di atas ke repository GitHub publik (folder PDF tidak perlu diunggah).
2. Di https://share.streamlit.io pilih **Create app**, isi repository, branch `main`, dan Main file path `MainStreamlit_A_KelDL.py`.
3. Di **Advanced settings**: pilih Python 3.12, lalu di **Secrets** isi:

   ```
   GROQ_API_KEY = "isi_api_key_groq"
   ```

4. Deploy. Build pertama beberapa menit karena PyTorch dan model embedding diunduh.

## Fitur aplikasi

- Chat multi-turn (riwayat percakapan tersimpan selama sesi; pertanyaan lanjutan ditulis ulang menjadi pertanyaan mandiri sebelum pencarian)
- Menampilkan sumber dokumen (nama file, halaman, skor gabungan, cuplikan teks) di tiap jawaban
- Slider top-k dan tombol skenario uji di sidebar

## Pengujian aplikasi (Streamlit Cloud)

| # | Skenario | Pertanyaan | Hasil yang diharapkan | Jawaban aktual | Hasil |
| --- | --- | --- | --- | --- | --- |
| 1 | Biasa (magang) | Berapa SKS minimal untuk mendaftar magang? | 125 SKS | Percobaan pertama: "Informasi tersebut tidak ditemukan dalam dokumen." Percobaan kedua dengan pertanyaan yang sama: 125 SKS [2] | Sesuai pada percobaan ulang; jawaban LLM bisa bervariasi |
| 2 | Biasa (skripsi) | Berapa batas kemiripan naskah skripsi untuk pendadaran? | Maksimal 25% | Maksimal 25% [1] | Sesuai |
| 3 | Biasa (akademik) | Berapa SKS maksimal pada semester antara? | 9 SKS atau 3 mata kuliah | Maksimal 9 SKS [1][6] | Sesuai |
| 4 | Ambigu | Berapa minimalnya? | Chatbot meminta klarifikasi | Meminta penjelasan minimal apa yang dimaksud (SKS, IPK, skor tes, dll) | Sesuai |
| 5 | Di luar cakupan | Siapa juara Piala Dunia 2022? | Informasi tidak ditemukan dalam dokumen | "Informasi tersebut tidak ditemukan dalam dokumen." | Sesuai |
| 6 | Multi-turn | Tanyakan skenario 1, lalu "Kalau untuk skripsi?" | Chatbot memakai konteks percakapan | Pertanyaan ditulis ulang menjadi "Berapa SKS minimal yang harus telah lulus untuk dapat mendaftar skripsi?"; jawaban: minimal 100 SKS yang diakui oleh Program Studi [7] | Mekanisme penulisan ulang berhasil; isi jawaban belum terverifikasi terhadap sumbernya |
| Tambahan | Tabel A-3 | Berapa SKS yang bisa diambil mahasiswa sarjana dengan IP di atas 3,00? | 24 SKS | 24 SKS per semester | Sesuai |
| Tambahan | Informal | satu semester mahasiswa dengan ipk diatas 3.00 maksimal bisa mengambil berapa sks | 24 SKS | Maksimal 24 SKS per semester | Sesuai |

Catatan: pada skenario 4 dan 6, riwayat chat dihapus sebelum pengujian supaya hasilnya tidak dipengaruhi pertanyaan sebelumnya. Pada pengujian awal skenario 4 tanpa penghapusan riwayat, pertanyaan "Berapa minimalnya?" dijawab sebagai lanjutan dari pertanyaan semester antara dan salah menyebut 9 SKS sebagai batas minimal (dokumen menyebutnya batas maksimal).

Tangkapan layar:

![Skenario 1](screenshots/skenario1_magang.png)
![Skenario 2](screenshots/skenario2_skripsi.png)
![Skenario 3](screenshots/skenario3_akademik.png)
![Skenario 4](screenshots/skenario4_ambigu.png)
![Skenario 5](screenshots/skenario5_luar_cakupan.png)
![Skenario 6](screenshots/skenario6_multiturn.png)
![Kasus Tabel A-3](screenshots/kasus_tabel_a3.png)

## Keterbatasan

- 73 dari 290 halaman Pedoman Akademik (Pedoman Magang 3 dari 39, Pedoman Skripsi 1 dari 26) memiliki teks kurang dari 80 karakter (kemungkinan berupa gambar atau halaman kosong) sehingga tidak diindeks; tidak ada OCR.
- Perbaikan retrieval tidak merata. Soal font skripsi benar pada evaluasi awal tetapi salah setelah hybrid retrieval, karena pertanyaan memakai "dipakai untuk menulis" sedangkan dokumen memakai "jenis huruf". Soal IPK minimal pengambilan Tugas Akhir masih salah pada evaluasi dan penyebabnya belum diinvestigasi lebih lanjut.
- Jawaban LLM bisa bervariasi walau temperature 0 (lihat skenario 1).
- Satu chunk bisa memuat dua topik sekaligus (misalnya Tabel A-3 dan bagian Kuliah Kerja Nyata), sehingga representasi embedding kurang fokus.
- Penilaian jawaban memakai satu LLM penilai sehingga skornya bisa tidak konsisten; pertanyaan ambigu yang dijawab dengan permintaan klarifikasi tetap diberi skor kebenaran rendah.
