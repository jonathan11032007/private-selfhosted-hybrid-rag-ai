#!/usr/bin/env bash
# ==============================================================================
# runpod_pod_start.sh
# Skrip Orkestrasi Tanpa-Docker khusus untuk Cloud GPU Container Pod
# (RunPod Secure/Community Pod atau Vast.ai Container Instance yang TIDAK
# menyediakan daemon Docker-in-Docker / systemd, di mana /workspace persisten).
# ==============================================================================

set -euo pipefail

PERSIST_DIR="${PERSIST_DIR:-/workspace/private-ai}"
LLM_MODEL="${LLM_MODEL:-qwen3:14b}"
QDRANT_VERSION="v1.13.4"

mkdir -p "${PERSIST_DIR}"/{ollama_models,qdrant_bin,qdrant_storage,hf_cache,logs}
mkdir -p ./data/documents

# 1. Arahkan semua cache model ke Persistent Volume (/workspace) agar tidak
#    hilang saat Pod di-stop atau memicu batas kuota Container Disk ephemeral!
export OLLAMA_MODELS="${PERSIST_DIR}/ollama_models"
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE="q8_0"
export HF_HOME="${PERSIST_DIR}/hf_cache"
export FASTEMBED_CACHE_PATH="${PERSIST_DIR}/hf_cache/fastembed"
export LLM_API_BASE="http://127.0.0.1:11434/v1"
export QDRANT_URL="http://127.0.0.1:6333"

# 2. Pasang & Jalankan Ollama Binary
if ! command -v zstd &> /dev/null; then
    apt-get update -qq && apt-get install -y -qq zstd
fi
if ! command -v ollama &> /dev/null; then
    echo "[INFO] Memasang binary Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
fi
nohup ollama serve > "${PERSIST_DIR}/logs/ollama.log" 2>&1 &

# Tunggu daemon Ollama siap lalu tarik model
until curl -fsS http://127.0.0.1:11434/api/tags > /dev/null; do sleep 1; done
ollama pull "${LLM_MODEL}"

# 3. Unduh & Jalankan Binary Tunggal Qdrant (Rust Static Binary, tanpa Docker)
if [ ! -x "${PERSIST_DIR}/qdrant_bin/qdrant" ]; then
    echo "[INFO] Mengunduh binary Qdrant ${QDRANT_VERSION}..."
    curl -fsSL "https://github.com/qdrant/qdrant/releases/download/${QDRANT_VERSION}/qdrant-x86_64-unknown-linux-gnu.tar.gz" \
        | tar -xz -C "${PERSIST_DIR}/qdrant_bin"
fi
QDRANT__STORAGE__STORAGE_PATH="${PERSIST_DIR}/qdrant_storage" \
QDRANT__SERVICE__HOST="127.0.0.1" \
QDRANT__TELEMETRY_DISABLED=true \
    nohup "${PERSIST_DIR}/qdrant_bin/qdrant" > "${PERSIST_DIR}/logs/qdrant.log" 2>&1 &

# 4. Pasang Dependency Python & Jalankan Streamlit di Loopback (Akses via SSH Tunnel)
pip install --no-cache-dir -r requirements.txt
echo "[SUKSES] Semua service berjalan! Hubungkan dari laptop Anda via SSH Tunnel:"
echo "  ssh -L 8501:127.0.0.1:8501 root@<IP_PUBLIC_POD> -p <PORT_SSH_POD>"
exec streamlit run app.py --server.port=8501 --server.address=127.0.0.1 --server.headless=true
