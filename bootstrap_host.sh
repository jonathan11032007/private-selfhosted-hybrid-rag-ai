#!/usr/bin/env bash
# ==============================================================================
# bootstrap_host.sh
# Skrip Otomasi Provisioning Host Ubuntu (22.04 / 24.04 LTS) untuk Private AI
# Mendukung: Bare-Metal Local Server & Cloud GPU VM (RunPod / Vast.ai VM Mode)
# Sifat: Idempotent (aman dijalankan berulang kali tanpa merusak instalasi lama)
# ==============================================================================

set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# 1. Verifikasi Sistem Operasi & Driver GPU NVIDIA di Host
log_info "Memeriksa ketersediaan GPU NVIDIA dan driver host..."
if ! command -v nvidia-smi &> /dev/null; then
    log_error "nvidia-smi tidak ditemukan! Pastikan driver NVIDIA sudah terpasang di host (misal: 'sudo ubuntu-drivers install && sudo reboot')."
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# 2. Instalasi Docker Engine (jika belum terpasang)
if ! command -v docker &> /dev/null; then
    log_info "Memasang Docker Engine resmi..."
    sudo apt-get update -y
    sudo apt-get install -y ca-certificates curl gnupg lsb-release zstd
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg

    echo \
      "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
      $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
      sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

    sudo apt-get update -y
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    sudo usermod -aG docker "$USER" || true
    log_info "Docker Engine berhasil dipasang."
else
    log_info "Docker Engine sudah terpasang: $(docker --version)"
fi

# 3. Instalasi NVIDIA Container Toolkit (Jembatan antara Docker & Driver GPU)
if ! command -v nvidia-ctk &> /dev/null; then
    log_info "Memasang NVIDIA Container Toolkit..."
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null

    sudo apt-get update -y
    sudo apt-get install -y nvidia-container-toolkit

    # Daftarkan runtime NVIDIA ke daemon Docker dan muat ulang
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    log_info "NVIDIA Container Toolkit berhasil dikonfigurasi."
else
    log_info "NVIDIA Container Toolkit sudah terpasang."
fi

# 4. Uji Passthrough GPU di dalam Container
log_info "Menguji akses GPU dari dalam container Docker..."
sudo docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 nvidia-smi > /dev/null \
    && log_info "Validasi GPU Container berhasil!" \
    || log_warn "Gagal menjalankan container uji CUDA. Pastikan user Anda memiliki akses ke daemon Docker."

# 5. Siapkan Direktori Data Persisten & File Environment (.env)
log_info "Menyiapkan struktur direktori penyimpanan persisten..."
mkdir -p ./data/documents ./volumes/ollama ./volumes/qdrant ./volumes/hf_cache

if [ ! -f ./.env ]; then
    cp ./.env.example ./.env
    log_info "File .env dibuat dari .env.example. Silakan sesuaikan LLM_MODEL dengan kapasitas VRAM GPU Anda."
fi

log_info "Bootstrap selesai! Jalankan stack dengan perintah: docker compose up -d --build"
