# Spesifikasi Arsitektur Server GPU Privat & Prosedur Cloud Bursting
**Kode Dokumen:** `ARCH-INFRA-2026-09`  
**Penulis:** Tim Senior AI Systems Architect & DevOps  

## 1. Spesifikasi Node Bare-Metal On-Premise (`NODE-JKT-GPU01`)
Server utama AI Privat berlokasi di Data Center Jakarta Tier-III dengan rincian perangkat keras:
- **GPU Akselerator:** 2x NVIDIA GeForce RTX 4090 (masing-masing 24 GB GDDR6X VRAM, total 48 GB VRAM).
- **Prosesor & Memori:** AMD EPYC 9124 (16-Core / 32-Thread) dengan RAM 128 GB DDR5 ECC.
- **Penyimpanan Cepat:** 4 TB NVMe PCIe Gen4 RAID-1 untuk penyimpanan koleksi vektor Qdrant dan cache bobot GGUF/Safetensors.
- **Konfigurasi Port Loopback:** Seluruh port runtime (`11434` untuk Ollama, `8000` untuk vLLM, dan `6333` untuk Qdrant) wajib di-bind eksklusif ke `127.0.0.1` guna mencegah Docker mem-bypass aturan firewall `ufw` pada tabel `iptables`.

## 2. Prosedur Sewa Cloud GPU Sementara (RunPod / Vast.ai Bursting)
Jika beban antrean inferensi melebihi kapasitas `NODE-JKT-GPU01`, tim DevOps diizinkan menyewa node GPU sementara dengan syarat ketat:
1. Hanya diizinkan memproses dokumen berklasifikasi **INTERNAL NON-KRITIS** setelah melalui proses *PII Redaction* (penyamaran identitas pribadi).
2. Dilarang membuka port HTTP publik (`8501` atau `11434`) pada dashboard penyedia Cloud GPU. Seluruh akses pengguna wajib melewati **SSH Local Port Forwarding** (`ssh -L 8501:127.0.0.1:8501`) menggunakan kunci kriptografi `Ed25519`.
3. Pada akhir sesi penyewaan, engineer wajib menjalankan prosedur penghapusan aman (*secure wipe*) `shred -vfz -n 3` pada direktori `/workspace/private-ai` sebelum menghancurkan (*terminate*) instance Pod.

## 3. Target Pemulihan Bencana (Disaster Recovery)
Snapshot koleksi Qdrant (`private_knowledge_base`) dicadangkan setiap pukul `02:00 WIB` ke server NAS cadangan dengan target **RPO (Recovery Point Objective) 24 jam** dan **RTO (Recovery Time Objective) 45 menit**.
