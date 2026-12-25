"""
rag_engine.py
================================================================================
Inti Orkestrasi Knowledge Retrieval (Hybrid RAG + Local Cross-Encoder Reranker)
100% Mandiri & Privat — Tanpa Ketergantungan API Pihak Ketiga.

Keputusan Arsitektur Utama:
1. Runtime-Agnostic LLM Client (`OpenAILike`):
   Menghubungkan LlamaIndex ke Ollama maupun vLLM melalui standar REST `/v1`.
   Beralih dari consumer GPU tunggal (Ollama) ke cluster multi-user (vLLM) cukup
   mengubah variabel environment `LLM_API_BASE` tanpa menyentuh kode Python.
2. Dual-Vector Hybrid Retrieval (`Dense BGE-M3` + `Sparse BM25` di Qdrant):
   - Dense Vector menangkap kemiripan makna/konsep lintas bahasa (ID/EN).
   - Sparse Vector (BM25 via ONNX FastEmbed) menangkap kata kunci eksak seperti
     nomor pasal, kode SKU, singkatan internal, atau nama entitas spesifik.
3. Two-Stage Retrieval dengan Local Cross-Encoder (`bge-reranker-v2-m3`):
   Mengambil 10 kandidat Dense + 10 kandidat Sparse, menggabungkannya dengan
   Reciprocal Rank Fusion (RRF), lalu menyaringnya menjadi 4 konteks paling
   relevan menggunakan Cross-Encoder lokal untuk menekan halusinasi LLM.
================================================================================
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.chat_engine.types import BaseChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models as qmodels

load_dotenv()


@dataclass
class RAGConfig:
    """Konfigurasi terpusat yang dibaca dari environment variables (.env)."""

    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen3:14b"))
    llm_api_base: str = field(
        default_factory=lambda: os.getenv("LLM_API_BASE", "http://127.0.0.1:11434/v1")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("LLM_API_KEY", "local-private-key")
    )
    context_window: int = field(
        default_factory=lambda: int(os.getenv("LLM_CONTEXT_WINDOW", "16384"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "768"))
    )
    qdrant_url: str = field(
        default_factory=lambda: os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    )
    qdrant_collection: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION", "private_knowledge_base")
    )
    dense_embed_model: str = field(
        default_factory=lambda: os.getenv("DENSE_EMBED_MODEL", "BAAI/bge-m3")
    )
    sparse_embed_model: str = field(
        default_factory=lambda: os.getenv("SPARSE_EMBED_MODEL", "Qdrant/bm25")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    )
    embed_device: str = field(
        default_factory=lambda: os.getenv("EMBED_DEVICE", "cpu")
    )


@lru_cache(maxsize=2)
def get_cached_embed_model(model_name: str, device: str) -> HuggingFaceEmbedding:
    """Singleton cache agar bobot BAAI/bge-m3 (~2.2 GB) hanya dimuat sekali di RAM."""
    return HuggingFaceEmbedding(
        model_name=model_name,
        device=device,
        normalize=True,
    )


@lru_cache(maxsize=4)
def get_cached_reranker(
    model_name: str, top_n: int, device: str
) -> SentenceTransformerRerank:
    """Singleton cache agar Cross-Encoder Reranker tidak duplikat lintas sesi user."""
    return SentenceTransformerRerank(
        model=model_name,
        top_n=top_n,
        device=device,
    )


def configure_global_models(cfg: RAGConfig, enable_thinking: bool = False) -> None:
    """
    Menginisialisasi LLM lokal, model Dense Embedding, dan strategi Chunking
    pada singleton global `Settings` milik LlamaIndex.
    """
    extra_kwargs = (
        {}
        if enable_thinking
        else {"extra_body": {"reasoning_effort": "none"}}
    )

    # Temperature rendah (0.1 - 0.2) dipilih secara sengaja untuk tugas RAG agar
    # distribusi probabilitas token fokus pada fakta dokumen, bukan kreativitas bebas.
    Settings.llm = OpenAILike(
        model=cfg.llm_model,
        api_base=cfg.llm_api_base,
        api_key=cfg.llm_api_key,
        context_window=cfg.context_window,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        is_chat_model=True,
        is_function_calling_model=True,
        timeout=180.0,
        additional_kwargs=extra_kwargs,
    )

    # BAAI/bge-m3 menghasilkan dense vector 1024-dimensi yang sangat kuat untuk
    # lintas bahasa (misal dokumen Bahasa Inggris ditanya dalam Bahasa Indonesia).
    Settings.embed_model = get_cached_embed_model(
        cfg.dense_embed_model, cfg.embed_device
    )

    # Chunking 512 token dengan overlap 64 token menjaga fokus semantik tiap vektor
    # sekaligus mencegah terpotongnya konteks kalimat di perbatasan antar-chunk.
    Settings.node_parser = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )


def get_hybrid_vector_store(
    cfg: RAGConfig,
) -> tuple[QdrantClient, AsyncQdrantClient, QdrantVectorStore]:
    """
    Membangun koneksi sinkron & asinkron ke Qdrant dengan skema Dual-Vector
    (Dense Semantic Vector + Sparse BM25 Vector).
    """
    client = QdrantClient(url=cfg.qdrant_url, timeout=60)
    aclient = AsyncQdrantClient(url=cfg.qdrant_url, timeout=60)

    vector_store = QdrantVectorStore(
        collection_name=cfg.qdrant_collection,
        client=client,
        aclient=aclient,
        enable_hybrid=True,
        fastembed_sparse_model=cfg.sparse_embed_model,
        batch_size=20,
    )
    return client, aclient, vector_store


def _compute_file_sha256(file_path: Path) -> str:
    """Menghitung hash SHA-256 isi file untuk jejak audit dan deteksi perubahan."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def delete_existing_file_vectors(
    client: QdrantClient, collection_name: str, file_name: str
) -> None:
    """
    Menghapus chunk lama dari file yang sama sebelum mengindeks ulang (Idempotency).
    Tanpa langkah ini, mengunggah revisi dokumen yang sama akan menggandakan chunk
    di database vektor dan merusak peringkat pencarian (top-k pollution).
    """
    if not client.collection_exists(collection_name):
        return

    client.delete(
        collection_name=collection_name,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="file_name",
                        match=qmodels.MatchValue(value=file_name),
                    )
                ]
            )
        ),
    )


def ingest_directory(
    directory_path: str | Path,
    cfg: RAGConfig | None = None,
    reset_collection: bool = False,
) -> dict[str, Any]:
    """
    Membaca dokumen privat (.pdf, .md, .txt, .docx), memecahnya menjadi node,
    menghitung Dense + Sparse embedding secara lokal, dan menyimpannya ke Qdrant.
    """
    cfg = cfg or RAGConfig()
    configure_global_models(cfg)

    target_dir = Path(directory_path)
    if not target_dir.exists():
        raise FileNotFoundError(f"Direktori dokumen tidak ditemukan: {target_dir}")

    supported_exts = [".pdf", ".md", ".txt", ".docx"]
    files_found = [
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported_exts
    ]
    if not files_found:
        return {"files_processed": 0, "chunks_indexed": 0, "files": []}

    client, _, vector_store = get_hybrid_vector_store(cfg)

    if reset_collection and client.collection_exists(cfg.qdrant_collection):
        client.delete_collection(cfg.qdrant_collection)
        # Re-inisialisasi vector store agar koleksi baru dibuat dengan skema hybrid
        client, _, vector_store = get_hybrid_vector_store(cfg)

    reader = SimpleDirectoryReader(
        input_dir=str(target_dir),
        recursive=True,
        required_exts=supported_exts,
        filename_as_id=True,
    )
    documents = reader.load_data()

    # Perkaya metadata setiap dokumen dan bersihkan vektor versi lama (idempotent)
    processed_filenames: set[str] = set()
    ingested_timestamp = datetime.now(timezone.utc).isoformat()

    for doc in documents:
        file_path_str = doc.metadata.get("file_path")
        file_name = doc.metadata.get("file_name", "unknown")

        if file_name not in processed_filenames:
            delete_existing_file_vectors(client, cfg.qdrant_collection, file_name)
            processed_filenames.add(file_name)

        if file_path_str and Path(file_path_str).exists():
            doc.metadata["sha256"] = _compute_file_sha256(Path(file_path_str))
        doc.metadata["ingested_at"] = ingested_timestamp

    # Pecah dokumen menjadi nodes terlebih dahulu agar kita tahu jumlah pasti chunk
    nodes = Settings.node_parser.get_nodes_from_documents(documents, show_progress=True)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        show_progress=True,
    )

    return {
        "files_processed": len(processed_filenames),
        "chunks_indexed": len(nodes),
        "files": sorted(processed_filenames),
    }


def build_hybrid_chat_engine(
    cfg: RAGConfig | None = None,
    similarity_top_k: int = 10,
    sparse_top_k: int = 10,
    rerank_top_n: int = 4,
    enable_thinking: bool = False,
) -> BaseChatEngine:
    """
    Merakit Stateful Conversational RAG Engine dengan alur:
    1. Condense Question: Mengubah pertanyaan lanjutan ("Bagaimana sanksinya?")
       menjadi kueri mandiri berdasarkan riwayat percakapan.
    2. Hybrid Retrieval: Mengambil `similarity_top_k` (Dense) + `sparse_top_k` (BM25)
       dari Qdrant dan menggabungkannya dengan Reciprocal Rank Fusion (RRF).
    3. Cross-Encoder Reranking: Menyaring kandidat menjadi `rerank_top_n` terbaik.
    4. Grounded Synthesis: Menghasilkan jawaban berbasis bukti dokumen beserta sitasi.
    """
    cfg = cfg or RAGConfig()
    configure_global_models(cfg, enable_thinking=enable_thinking)

    _, _, vector_store = get_hybrid_vector_store(cfg)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

    # Cross-Encoder memproses pasangan (Query, Chunk) secara serentak di self-attention,
    # jauh lebih presisi dibanding cosine similarity vektor tunggal (Bi-Encoder).
    reranker = get_cached_reranker(
        cfg.reranker_model,
        rerank_top_n,
        cfg.embed_device,
    )

    # Batasi memori percakapan maksimal 4096 token agar selalu menyisakan ruang
    # untuk chunk dokumen RAG di dalam context window LLM.
    memory = ChatMemoryBuffer.from_defaults(token_limit=4096)

    # Direktif /no_think didukung keluarga Qwen3 untuk melewati blok penalaran panjang
    # saat pengguna menginginkan jawaban ekstraktif yang cepat.
    thinking_directive = "" if enable_thinking else "/no_think\n"

    system_prompt = (
        f"{thinking_directive}"
        "Anda adalah Asisten AI Privat Perusahaan yang akurat dan menjaga kerahasiaan data.\n"
        "ATURAN KETAT:\n"
        "1. Jawablah pertanyaan HANYA berdasarkan informasi pada konteks dokumen yang diberikan.\n"
        "2. Selalu sebutkan nama dokumen sumber (dan nomor halaman jika ada) pada klaim penting.\n"
        "3. Jika jawaban tidak ditemukan di dalam konteks dokumen, katakan secara jujur: "
        "'Maaf, informasi tersebut tidak ditemukan di dalam basis dokumen privat saat ini.' "
        "Jangan pernah mengarang fakta di luar dokumen.\n"
        "4. Gunakan Bahasa Indonesia yang jelas, terstruktur, dan profesional."
    )

    return index.as_chat_engine(
        chat_mode="condense_plus_context",
        memory=memory,
        vector_store_query_mode="hybrid",
        similarity_top_k=similarity_top_k,
        sparse_top_k=sparse_top_k,
        node_postprocessors=[reranker],
        system_prompt=system_prompt,
        verbose=False,
    )
