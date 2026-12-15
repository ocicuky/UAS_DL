"""Chatbot RAG Pedoman Akademik, Skripsi, dan Magang (FTI UAJY).

Pipeline yang sama dengan notebook: embedding dan chunk dimuat dari
MODEL_RAG_CHAT_KelDL.h5, indeks FAISS dibangun ulang, lalu retrieve-then-generate
dengan LLM Groq (openai/gpt-oss-20b).
"""
import glob
import json
import os
import time
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import faiss
import h5py
import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
LLM = "openai/gpt-oss-20b"
EMB = "intfloat/multilingual-e5-small"
TOP_K = 8
CONTEXT_LIMIT = 10000
HISTORY_TURNS = 3

SYSTEM = ("Anda asisten akademik. Jawab HANYA berdasarkan KONTEKS, dalam Bahasa Indonesia, ringkas, "
          "dan sebutkan nomor sumber seperti [1]. Jika jawabannya tidak ada di konteks, balas "
          "'Informasi tersebut tidak ditemukan dalam dokumen.' Jika pertanyaan ambigu, minta klarifikasi. "
          "Jika konteks memuat beberapa kondisi berbeda (misalnya semester reguler dan semester antara), "
          "sebutkan masing-masing. "
          "Nomor sumber hanya merujuk pada KONTEKS di pesan terakhir.")

EXAMPLES = [
    ("Pertanyaan biasa (magang)", "Berapa SKS minimal untuk mendaftar magang?"),
    ("Pertanyaan biasa (skripsi)", "Berapa batas kemiripan naskah skripsi untuk pendadaran?"),
    ("Pertanyaan biasa (akademik)", "Berapa SKS maksimal pada semester antara?"),
    ("Pertanyaan ambigu", "Berapa minimalnya?"),
    ("Di luar cakupan", "Siapa juara Piala Dunia 2022?"),
    ("Lanjutan (multi-turn)", "Kalau untuk skripsi?"),
]


def find_model_file():
    """Cari MODEL_RAG_CHAT_*.h5 di folder app, satu tingkat di atas, atau subfolder models/."""
    for base in (HERE, HERE.parent, HERE / "models", HERE.parent / "models"):
        found = sorted(glob.glob(str(base / "MODEL_RAG_CHAT_*.h5")))
        if found:
            return found[0]
    return None


def load_store(path):
    """Muat embedding dan chunk dari file .h5, lalu bangun indeks FAISS (inner product)."""
    with h5py.File(path, "r") as f:
        vec = np.asarray(f["embeddings"][()], dtype="float32")
        raw = f["chunks"][()]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    chunks = json.loads(raw)
    index = faiss.IndexFlatIP(vec.shape[1])
    index.add(vec)
    return chunks, index


def retrieve(question, embedder, chunks, index, k=TOP_K):
    v = embedder.encode(["query: " + question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(v, k)
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]


def build_prompt(question, docs):
    ctx = "\n\n".join(f"[{n}] {d['source']} hlm. {d['page']}\n{d['text']}" for n, d in enumerate(docs, 1))
    return f"KONTEKS:\n{ctx[:CONTEXT_LIMIT]}\n\nPERTANYAAN: {question}"


def build_messages(question, docs, history):
    """Sistem + beberapa giliran terakhir (hanya teks tanya-jawab) + pertanyaan baru dengan konteks."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for m in history[-2 * HISTORY_TURNS:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": build_prompt(question, docs)})
    return msgs


def generate(client, messages):
    last = None
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=LLM, temperature=0, max_completion_tokens=1500,
                reasoning_effort="low", messages=messages)
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # rate limit / jaringan
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Gagal memanggil LLM: {last}")


def rewrite_query(client, question, history):
    """Ubah pertanyaan lanjutan (mis. 'Kalau untuk skripsi?') menjadi pertanyaan mandiri untuk retrieval."""
    if not history:
        return question
    recent = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-2 * HISTORY_TURNS:])
    prompt = ("Riwayat percakapan:\n" + recent + "\n\nPertanyaan baru: " + question +
              "\n\nTulis ulang pertanyaan baru menjadi SATU pertanyaan mandiri dalam Bahasa Indonesia yang "
              "lengkap tanpa bergantung pada riwayat. Jika sudah mandiri atau tidak berkaitan dengan riwayat, "
              "tulis apa adanya. Balas hanya pertanyaannya.")
    try:
        out = generate(client, [{"role": "user", "content": prompt}])
        return out.strip().strip('"') or question
    except Exception:
        return question


def get_api_key():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GROQ_API_KEY", "")


@st.cache_resource(show_spinner="Memuat vector store...")
def cached_store(path):
    return load_store(path)


@st.cache_resource(show_spinner="Memuat model embedding (pertama kali agak lama)...")
def cached_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMB)


@st.cache_resource
def cached_client(key):
    from groq import Groq
    return Groq(api_key=key)


def show_sources(docs):
    with st.expander(f"Sumber dokumen yang digunakan ({len(docs)})"):
        for n, d in enumerate(docs, 1):
            st.markdown(f"**[{n}] {d['source']}, hlm. {d['page']}**  (skor kemiripan {d['score']:.3f})")
            st.caption(d["text"][:400] + ("..." if len(d["text"]) > 400 else ""))


def main():
    st.set_page_config(page_title="Chatbot Pedoman Akademik FTI UAJY", page_icon="📘")
    st.title("📘 Chatbot Pedoman Akademik, Skripsi, dan Magang")
    st.caption("RAG: jawaban hanya berdasarkan Pedoman Akademik FTI UAJY 2026-2027, "
               "Pedoman Skripsi 2024, dan Pedoman Magang 2025.")

    model_path = find_model_file()
    if model_path is None:
        st.error("File MODEL_RAG_CHAT_*.h5 tidak ditemukan. Taruh di folder yang sama dengan aplikasi ini.")
        st.stop()

    key = get_api_key()
    with st.sidebar:
        st.header("Pengaturan")
        if not key:
            key = st.text_input("GROQ API key", type="password",
                                help="Atau isi GROQ_API_KEY di Secrets Streamlit Cloud.")
        k = st.slider("Jumlah dokumen (top-k)", 1, 8, TOP_K)
        st.header("Skenario uji")
        for label, q in EXAMPLES:
            if st.button(label, use_container_width=True, help=q):
                st.session_state["pending"] = q
        if st.button("Hapus riwayat chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if not key:
        st.info("Masukkan GROQ API key di sidebar untuk mulai.")
        st.stop()

    chunks, index = cached_store(model_path)
    embedder = cached_embedder()
    client = cached_client(key)

    st.session_state.setdefault("messages", [])
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("docs"):
                show_sources(m["docs"])

    typed = st.chat_input("Tanyakan sesuatu tentang pedoman akademik, skripsi, atau magang...")
    question = typed or st.session_state.pop("pending", None)
    if not question:
        return

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["messages"]]
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    search_q = question
    with st.chat_message("assistant"):
        with st.spinner("Mencari dokumen dan menyusun jawaban..."):
            try:
                search_q = rewrite_query(client, question, history)
                docs = retrieve(search_q, embedder, chunks, index, k)
                answer = generate(client, build_messages(question, docs, history))
            except Exception as e:
                docs, answer = [], f"Terjadi kesalahan: {e}"
        st.markdown(answer)
        if docs:
            if search_q != question:
                st.caption(f"Pertanyaan untuk pencarian dokumen: {search_q}")
            show_sources(docs)
    st.session_state["messages"].append({"role": "assistant", "content": answer, "docs": docs})


if __name__ == "__main__":
    main()
