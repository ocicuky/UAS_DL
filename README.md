# Chatbot RAG Pedoman Akademik, Skripsi, dan Magang (FTI UAJY)

Projek UAS Pembelajaran Mendalam (Gasal 2026/2027), Universitas Atma Jaya Yogyakarta.
Kelompok: **KelDL** (isi nama kelompok final) | Kelas: **A**

Chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang menjawab pertanyaan seputar tiga dokumen:

- Pedoman Akademik Fakultas Teknologi Industri UAJY 2026-2027
- Pedoman Skripsi 2024
- Pedoman Magang 2025

Jawaban hanya berdasarkan isi dokumen. Jika informasi tidak ada, chatbot menolak menjawab. Jika pertanyaan
ambigu, chatbot meminta klarifikasi.

## Tautan

- Aplikasi (Streamlit Cloud): `ISI_LINK_STREAMLIT`
- Dataset (3 PDF korpus): `ISI_LINK_GOOGLE_DRIVE`

## Arsitektur

| Tahap | Implementasi |
|---|---|
| Memuat korpus | `pypdf`, ekstraksi teks per halaman, pembersihan, metadata (nama file dan halaman) |
| Chunking | 900 karakter, overlap 150, chunk duplikat dibuang (1.305 chunk) |
| Embedding | `intfloat/multilingual-e5-small` (prefix `passage:` dan `query:`, vektor dinormalisasi) |
| Vector store | FAISS `IndexFlatIP` (cosine similarity); embedding dan chunk disimpan di `MODEL_RAG_CHAT_KelDL.h5` |
| Retrieval | Top-k similarity search (default k = 4) |
| Generasi | Groq `openai/gpt-oss-20b`, temperature 0, jawaban hanya dari konteks dengan sitasi `[n]` |
| Evaluasi | Recall@k dan Precision@k, skor kebenaran dan grounding 0-5 oleh LLM penilai `openai/gpt-oss-120b` |

## Hasil evaluasi (test set 20 pertanyaan: 17 dalam cakupan, 3 di luar cakupan atau ambigu)

| k | Recall@k | Precision@k |
|---|---|---|
| 1 | 0,47 | 0,47 |
| 3 | 0,65 | 0,33 |
| 4 | 0,71 | 0,31 |
| 5 | 0,76 | 0,26 |
| 10 | 0,88 | 0,18 |

Skor LLM penilai: kebenaran rata-rata 3,30 dan grounding rata-rata 4,80 (skala 0-5). Analisis kegagalan
ada di notebook.

## Struktur repository

```
.
├── Notebook_RAG_CHAT_A_KelDL.ipynb   # notebook RAG (korpus sampai evaluasi)
├── MODEL_RAG_CHAT_KelDL.h5           # embedding dan chunk (vector store)
├── MainStreamlit_A_KelDL.py          # aplikasi chatbot Streamlit
├── requirements.txt
├── predictions.json                  # prediksi test set beserta sumber dan skor
├── test_set.json
└── README.md
```

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
export GROQ_API_KEY="isi_api_key_groq"     # Windows PowerShell: $env:GROQ_API_KEY="..."
streamlit run MainStreamlit_A_KelDL.py
```

API key gratis dari https://console.groq.com. Alternatifnya, isi di kolom sidebar aplikasi.
Saat pertama kali dijalankan, model embedding (sekitar 470 MB) diunduh otomatis.

## Deploy di Streamlit Cloud

1. Unggah semua berkas di atas ke repository GitHub publik (folder PDF tidak perlu diunggah).
2. Di https://share.streamlit.io pilih **Create app**, isi repository, branch `main`, dan
   Main file path `MainStreamlit_A_KelDL.py`.
3. Di **Advanced settings**: pilih Python 3.12, lalu di **Secrets** isi:
   ```toml
   GROQ_API_KEY = "isi_api_key_groq"
   ```
4. Deploy. Build pertama beberapa menit karena PyTorch dan model embedding diunduh.

## Fitur aplikasi

- Chat multi-turn (riwayat percakapan tersimpan selama sesi dan ikut dikirim ke LLM)
- Menampilkan sumber dokumen (nama file, halaman, skor, cuplikan teks) di tiap jawaban
- Slider top-k dan tombol skenario uji di sidebar

## Skenario pengujian

| # | Skenario | Pertanyaan | Hasil yang diharapkan |
|---|---|---|---|
| 1 | Biasa (magang) | Berapa SKS minimal untuk mendaftar magang? | 125 SKS, dengan sumber Pedoman Magang |
| 2 | Biasa (skripsi) | Berapa batas kemiripan naskah skripsi untuk pendadaran? | Maksimal 25% |
| 3 | Biasa (akademik) | Berapa SKS maksimal pada semester antara? | 9 SKS atau 3 mata kuliah |
| 4 | Ambigu | Berapa minimalnya? | Chatbot meminta klarifikasi |
| 5 | Di luar cakupan | Siapa juara Piala Dunia 2022? | Informasi tidak ditemukan dalam dokumen |
| 6 | Multi-turn | Tanyakan skenario 1, lalu "Kalau untuk skripsi?" | Chatbot memakai konteks percakapan |

Isi kolom hasil aktual dan tangkapan layar setelah aplikasi diuji di Streamlit Cloud.

## Keterbatasan

- Sekitar 73 dari 290 halaman Pedoman Akademik (terutama lampiran) berupa gambar dan tidak terbaca karena tidak ada OCR.
- Bagian dokumen yang mirip antar program (misalnya aturan cuti Sarjana, Profesi, Magister) bisa tertukar saat retrieval.
- Penilaian jawaban memakai satu LLM penilai sehingga skornya bisa tidak konsisten.
