# 🔒 Private Self-Hosted AI & Two-Stage Hybrid RAG Architecture (100% Zero External API)

Arsitektur lengkap, kode produksi modular, skrip otomasi DevOps, serta **Executed Jupyter Notebook berbahasa Indonesia** ([`Panduan_Arsitektur_Private_AI_Hybrid_RAG.ipynb`](./Panduan_Arsitektur_Private_AI_Hybrid_RAG.ipynb)) untuk membangun sistem kecerdasan buatan privat dan mandiri di infrastruktur sendiri (**Bare-Metal Consumer GPU** maupun **Cloud GPU RunPod / Vast.ai**) tanpa ketergantungan pada API pihak ketiga.

---

## ✨ Sorotan Keputusan Arsitektur

1. **Runtime-Agnostic Inference (`/v1` OpenAI-Compatible Adapter)**
   - Menggunakan konektor `OpenAILike` pada LlamaIndex sehingga aplikasi dapat berpindah antara **Ollama** (`GGUF Q4_K_M` + `KV-Cache Q8_0`, ideal untuk consumer GPU tunggal dengan *CPU/GPU layer offloading*) dan **vLLM** (`AWQ Marlin INT4` + `PagedAttention` untuk skala multi-user konkurensi tinggi) cukup lewat konfigurasi `.env` tanpa mengubah satu baris pun kode Python.
2. **Two-Stage Hybrid Knowledge Retrieval (100% Eksekusi Lokal)**
   - **Tahap 1 — High-Recall Dual-Vector Fusion di Qdrant:** Menggabungkan **Dense Semantic Vector** (`BAAI/bge-m3`, 1024 dimensi multibahasa Indonesia/Inggris) dengan **Sparse Lexical Vector** (`Qdrant/bm25` via ONNX `fastembed` untuk nomor pasal, kode SKU, dan istilah teknis eksak) menggunakan algoritma **Reciprocal Rank Fusion (RRF)**.
   - **Tahap 2 — High-Precision Local Cross-Encoder Reranking:** Menyaring ulang kandidat gabungan menggunakan `BAAI/bge-reranker-v2-m3` secara lokal untuk menekan halusinasi dan menghemat *context window* LLM.
   - **Idempotent Document Ingestion:** Menghapus chunk versi lama berbasis filter metadata `file_name` sebelum mengindeks pembaruan dokumen serta mencatat sidik jari `SHA-256`.
3. **Zero-Trust Container & Network Hardening**
   - Seluruh port layanan di-bind eksklusif ke loopback `127.0.0.1` agar aturan `DNAT iptables` milik Docker tidak mem-bypass firewall `ufw`.
   - Telemetri Qdrant & Streamlit dimatikan, container aplikasi berjalan sebagai *non-root user* (`appuser`), dan mendukung mode **100% Air-Gapped (`HF_HUB_OFFLINE=1`)** setelah bobot model di-cache ke volume persisten.
4. **White-Box Interactive UI (Streamlit)**
   - Memisahkan cache bobot model *stateless* (`@st.cache_resource`) dari memori percakapan per pengguna (`st.session_state`) guna mencegah kebocoran konteks antar-sesi, dilengkapi *token streaming* dan kartu bukti sitasi berskor Cross-Encoder.

---

## 📂 Struktur Repositori

| File | Fungsi Arsitektural |
| :--- | :--- |
| [`Panduan_Arsitektur_Private_AI_Hybrid_RAG.ipynb`](./Panduan_Arsitektur_Private_AI_Hybrid_RAG.ipynb) | **Executed Jupyter Notebook** berisi penjelasan pedagogis mendalam + hasil eksekusi nyata seluruh 4 tahap (kalkulasi & grafik VRAM, benchmark Ollama, audit DevOps, eksperimen ablasi Hybrid RAG, multi-turn chat, dan uji integrasi UI). |
| [`rag_engine.py`](./rag_engine.py) | Modul inti orkestrasi LlamaIndex, koneksi Dual-Vector Qdrant, *idempotent ingestion*, serta `CondensePlusContextChatEngine` + Cross-Encoder Reranker. |
| [`app.py`](./app.py) | Antarmuka pengguna interaktif Streamlit dengan *health probe*, uploader dokumen tersanitasi, *streaming* jawaban, pemisah blok `<think>`, dan panel sitasi sumber. |
| [`ingest.py`](./ingest.py) | Utilitas CLI mandiri untuk mengindeks folder dokumen privat via terminal atau jadwal otomatis (`cron`). |
| [`docker-compose.yml`](./docker-compose.yml) | Stack kontainer utama: `ollama` (GPU + Flash Attention + KV Q8_0) + `ollama-puller` + `qdrant` + `rag-ui`. |
| [`docker-compose.vllm.yml`](./docker-compose.vllm.yml) | Alternatif stack produksi berbasis `vllm/vllm-openai` (`awq_marlin` + PagedAttention). |
| [`bootstrap_host.sh`](./bootstrap_host.sh) | Skrip otomasi *idempotent* untuk memasang Docker Engine & NVIDIA Container Toolkit di Ubuntu 22.04/24.04. |
| [`runpod_pod_start.sh`](./runpod_pod_start.sh) | Skrip eksekusi *Docker-less* khusus untuk Container Pod di RunPod / Vast.ai dengan penyimpanan persisten `/workspace`. |
| [`data/documents/`](./data/documents/) | Contoh dokumen SOP keamanan, arsitektur GPU, dan tata kelola AI berbahasa Indonesia untuk pengujian langsung. |

---

## 🚀 Cara Menjalankan

### A. Server Bare-Metal atau Cloud GPU VM (Ubuntu + NVIDIA GPU)
```bash
chmod +x bootstrap_host.sh
./bootstrap_host.sh

# Sesuaikan LLM_MODEL di .env dengan VRAM Anda (qwen3:8b / qwen3:14b / qwen3:30b-a3b / qwen3:32b)
docker compose up -d --build
```
Buka `http://127.0.0.1:8501` (atau gunakan SSH Tunnel `ssh -L 8501:127.0.0.1:8501 user@server` jika berada di mesin remote).

### B. Sewa Cloud GPU Container Pod (RunPod / Vast.ai Tanpa Docker-in-Docker)
```bash
chmod +x runpod_pod_start.sh
./runpod_pod_start.sh
```
Dari laptop lokal Anda, buka terowongan terenkripsi:
```bash
ssh -L 8501:127.0.0.1:8501 root@<IP_PUBLIC_POD> -p <PORT_SSH_POD>
```
