"""
app.py
================================================================================
Antarmuka Pengguna Interaktif (Streamlit) untuk Sistem Private Hybrid RAG.

Keputusan Arsitektur UI & Keamanan:
1. Mengapa Streamlit (dan BUKAN Chainlit di akhir 2026)?
   Repositori upstream Chainlit telah resmi diarsipkan (read-only) pada Oktober 2026
   tanpa patch keamanan lanjutan (termasuk CVE-2026-110699 terkait file-upload).
   Untuk sistem privat yang menerima unggahan dokumen sensitif, Streamlit adalah
   pilihan produksi yang aktif dipelihara dan diaudit.
2. Pemisahan `@st.cache_resource` vs `st.session_state`:
   - Bobot model berat (Embedding BGE-M3) di-cache sekali di level proses dengan
     `@st.cache_resource` agar tidak memakan RAM berlipat ganda.
   - Sebaliknya, `chat_engine` (yang menyimpan `ChatMemoryBuffer`) WAJIB disimpan
     di `st.session_state` per sesi browser agar riwayat obrolan User A tidak pernah
     bocor ke sesi User B!
3. White-Box Citations:
   Setiap jawaban menampilkan dokumen sumber, halaman, serta skor Cross-Encoder
   Reranker sehingga pengguna dapat memverifikasi kebenaran klaim AI secara langsung.
================================================================================
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from rag_engine import (
    RAGConfig,
    build_hybrid_chat_engine,
    configure_global_models,
    ingest_directory,
)

DOCS_DIR = Path("./data/documents")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Private Self-Hosted AI & Hybrid RAG",
    page_icon="🔒",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model embedding lokal (BAAI/bge-m3)...")
def init_shared_models() -> RAGConfig:
    """Memuat model embedding ke memori sekali saja untuk seluruh proses server."""
    cfg = RAGConfig()
    configure_global_models(cfg)
    return cfg


def check_infrastructure_health(cfg: RAGConfig) -> dict[str, Any]:
    """Memeriksa konektivitas real-time ke Runtime LLM (Ollama/vLLM) dan Qdrant."""
    status: dict[str, Any] = {
        "llm_ok": False,
        "qdrant_ok": False,
        "collection_exists": False,
        "points_count": 0,
    }
    try:
        resp = httpx.get(
            f"{cfg.llm_api_base.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {cfg.llm_api_key}"},
            timeout=3.0,
        )
        status["llm_ok"] = resp.status_code == 200
    except Exception:
        status["llm_ok"] = False

    try:
        q_base = cfg.qdrant_url.rstrip("/")
        resp = httpx.get(f"{q_base}/collections/{cfg.qdrant_collection}", timeout=3.0)
        if resp.status_code == 200:
            status["qdrant_ok"] = True
            status["collection_exists"] = True
            status["points_count"] = (
                resp.json().get("result", {}).get("points_count", 0)
            )
        elif resp.status_code == 404:
            # Server Qdrant hidup, tetapi belum ada dokumen yang di-ingest
            status["qdrant_ok"] = True
            status["collection_exists"] = False
    except Exception:
        status["qdrant_ok"] = False

    return status


def split_thinking_block(text: str) -> tuple[str | None, str]:
    """Memisahkan blok penalaran internal `<think>...</think>` (khas Qwen3/DeepSeek)."""
    match = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return None, text


def extract_citations(source_nodes: list[Any]) -> list[dict[str, Any]]:
    """Mengekstrak metadata sumber dan skor relevansi dari node hasil reranking."""
    citations: list[dict[str, Any]] = []
    for idx, node_with_score in enumerate(source_nodes, start=1):
        meta = node_with_score.node.metadata or {}
        citations.append(
            {
                "rank": idx,
                "file_name": meta.get("file_name", "Dokumen Tanpa Nama"),
                "page_label": meta.get("page_label", "-"),
                "score": (
                    round(float(node_with_score.score), 4)
                    if node_with_score.score is not None
                    else None
                ),
                "excerpt": node_with_score.node.get_content().strip(),
            }
        )
    return citations


def render_citations(citations: list[dict[str, Any]]) -> None:
    """Merender panel bukti dokumen sumber di bawah jawaban asisten."""
    if not citations:
        return
    with st.expander(f"📚 Bukti Dokumen Sumber ({len(citations)} chunk terpilih)"):
        for item in citations:
            score_badge = (
                f" | Skor Reranker: `{item['score']}`"
                if item["score"] is not None
                else ""
            )
            st.markdown(
                f"**[{item['rank']}] `{item['file_name']}`** "
                f"(Hal. `{item['page_label']}`{score_badge})"
            )
            st.caption(item["excerpt"][:600] + ("..." if len(item["excerpt"]) > 600 else ""))
            st.divider()


def get_or_create_session_engine(
    cfg: RAGConfig,
    similarity_top_k: int,
    sparse_top_k: int,
    rerank_top_n: int,
    enable_thinking: bool,
):
    """Membangun atau memperbarui ChatEngine khusus untuk sesi pengguna aktif."""
    signature = (similarity_top_k, sparse_top_k, rerank_top_n, enable_thinking)
    if (
        "chat_engine" not in st.session_state
        or st.session_state.get("engine_sig") != signature
    ):
        st.session_state.chat_engine = build_hybrid_chat_engine(
            cfg=cfg,
            similarity_top_k=similarity_top_k,
            sparse_top_k=sparse_top_k,
            rerank_top_n=rerank_top_n,
            enable_thinking=enable_thinking,
        )
        st.session_state.engine_sig = signature
    return st.session_state.chat_engine


def main() -> None:
    cfg = init_shared_models()
    health = check_infrastructure_health(cfg)

    # -------------------------------------------------------------------------
    # Sidebar: Status Infrastruktur, Ingesti Dokumen, & Tuning Parameter RAG
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("🛡️ Status Infrastruktur")
        st.markdown(
            f"- **Runtime LLM (`{cfg.llm_model}`)**: "
            f"{'🟢 Terhubung' if health['llm_ok'] else '🔴 Tidak Terjangkau'}\n"
            f"- **Qdrant Vector DB**: "
            f"{'🟢 Terhubung' if health['qdrant_ok'] else '🔴 Tidak Terjangkau'}\n"
            f"- **Chunk Terindeks**: `{health['points_count']}` vektor"
        )

        st.divider()
        st.subheader("📂 Unggah & Indeks Dokumen Privat")
        uploaded_files = st.file_uploader(
            "Format didukung: PDF, DOCX, Markdown, TXT",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
        )
        reset_idx = st.checkbox(
            "Reset seluruh koleksi sebelum indeks",
            value=False,
            help="Centang jika ingin menghapus seluruh dokumen lama di Qdrant.",
        )

        if st.button("🚀 Proses ke Hybrid Vector DB", use_container_width=True):
            for uf in uploaded_files or []:
                # KEAMANAN: Path(uf.name).name mencegah serangan Path Traversal (../)
                safe_name = Path(uf.name).name
                dest_path = DOCS_DIR / safe_name
                dest_path.write_bytes(uf.getbuffer())

            with st.spinner("Mengekstrak teks, menghitung BGE-M3 + BM25, dan mengindeks..."):
                stats = ingest_directory(
                    directory_path=DOCS_DIR,
                    cfg=cfg,
                    reset_collection=reset_idx,
                )
            # Paksa pembuatan ulang chat engine agar segera membaca koleksi terbaru
            st.session_state.pop("chat_engine", None)
            st.success(
                f"Berhasil memproses {stats['files_processed']} file "
                f"({stats['chunks_indexed']} chunk)!"
            )
            st.rerun()

        st.divider()
        st.subheader("⚙️ Parameter Hybrid Retrieval")
        similarity_top_k = st.slider("Dense Top-K (Semantik)", 4, 20, 10)
        sparse_top_k = st.slider("Sparse Top-K (BM25 Eksak)", 4, 20, 10)
        rerank_top_n = st.slider("Cross-Encoder Rerank Top-N", 2, 8, 4)
        enable_thinking = st.toggle(
            "Aktifkan Mode Penalaran (<think>)",
            value=False,
            help="Aktifkan untuk pertanyaan analitis kompleks pada model Qwen3.",
        )

        if st.button("🧹 Bersihkan Riwayat Obrolan", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("chat_engine", None)
            st.rerun()

    # -------------------------------------------------------------------------
    # Area Utama: Antarmuka Percakapan & Sitasi Dokumen
    # -------------------------------------------------------------------------
    st.title("🔒 Private Self-Hosted AI Assistant")
    st.caption(
        "100% Eksekusi Lokal • Zero External API • Hybrid Search (BGE-M3 + BM25) + Cross-Encoder Reranker"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("thinking"):
                with st.expander("🧠 Proses Penalaran Internal Model"):
                    st.markdown(msg["thinking"])
            st.markdown(msg["content"])
            render_citations(msg.get("citations", []))

    prompt = st.chat_input("Tanyakan apa saja berdasarkan dokumen privat Anda...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not health["collection_exists"] or health["points_count"] == 0:
            warn_msg = (
                "Basis pengetahuan Qdrant masih kosong. Silakan unggah dokumen Anda "
                "melalui panel di sebelah kiri lalu klik **Proses ke Hybrid Vector DB**, "
                "atau jalankan `python ingest.py --dir ./data/documents`."
            )
            st.warning(warn_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": warn_msg, "citations": []}
            )
            return

        chat_engine = get_or_create_session_engine(
            cfg=cfg,
            similarity_top_k=similarity_top_k,
            sparse_top_k=sparse_top_k,
            rerank_top_n=rerank_top_n,
            enable_thinking=enable_thinking,
        )

        # Stream token langsung dari runtime lokal (Ollama / vLLM) ke browser
        streaming_resp = chat_engine.stream_chat(prompt)
        full_text = st.write_stream(streaming_resp.response_gen)

        thinking_text, clean_answer = split_thinking_block(str(full_text))
        citations = extract_citations(streaming_resp.source_nodes)
        render_citations(citations)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "thinking": thinking_text,
                "content": clean_answer,
                "citations": citations,
            }
        )


if __name__ == "__main__":
    main()
