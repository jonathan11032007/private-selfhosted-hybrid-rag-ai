# SOP Keamanan Data Internal & Klasifikasi Dokumen Rahasia (Edisi 2026)
**Kode Dokumen:** `SOP-SEC-2026-04`  
**Tanggal Berlaku:** 15 Januari 2026  
**Unit Penanggung Jawab:** Divisi CISO & Infrastruktur AI Privat  

## Pasal 12: Larangan Penggunaan API AI Publik (Zero External API Policy)
1. Seluruh dokumen dengan klasifikasi **RAHASIA** dan **SANGAT RAHASIA** (termasuk kontrak klien, laporan audit keuangan, rekam medis, dan kode sumber inti) **DILARANG KERAS** dikirimkan ke layanan LLM publik pihak ketiga melalui REST API maupun antarmuka web eksternal.
2. Pemrosesan dokumen internal menggunakan kecerdasan buatan wajib dijalankan di atas klaster **Self-Hosted Private AI** milik perusahaan pada segmen jaringan terisolasi `VLAN-4090-PROD` dengan protokol protokol pengamanan `SEC-AIRGAP-994`.

## Pasal 14: Standar Enkripsi & Penanganan Insiden Kebocoran
- **Pasal 14 Ayat 1 (Enkripsi Penyimpanan):** Seluruh volume database vektor Qdrant dan penyimpanan objek dokumen wajib dienkripsi menggunakan algoritma `AES-256-GCM` pada level disk (LUKS2) dengan rotasi kunci otomatis setiap 90 hari.
- **Pasal 14 Ayat 2 (SLA Pelaporan Insiden):** Apabila terjadi indikasi kebocoran kredensial atau akses tidak sah ke server pengetahuan internal, pemilik sistem wajib melaporkannya ke Tim Tanggap Insiden (CSIRT) maksimal dalam waktu **2 x 60 menit (120 menit)** sejak anomali terdeteksi dengan mengisi formulir darurat berkode **`FORM-CSIRT-88A`**.
- **Pasal 14 Ayat 3 (Sanksi Kepatuhan):** Pelanggaran terhadap kebijakan pengiriman data rahasia ke API pihak ketiga dikenakan sanksi administratif tingkat berat berupa pencabutan hak akses sistem secara permanen dan denda penalti kepatuhan internal sesuai ketentuan SDM.
