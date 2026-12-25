#!/usr/bin/env python3
"""
ingest.py
================================================================================
Utilitas CLI untuk Mengindeks Dokumen Privat ke Qdrant Hybrid Vector Store.
Dapat dijalankan manual via terminal maupun dijadwalkan otomatis via cronjob/systemd.

Contoh penggunaan:
  python ingest.py --dir ./data/documents
  python ingest.py --dir ./data/documents --reset
================================================================================
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rag_engine import RAGConfig, ingest_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest dokumen lokal ke Private Hybrid RAG (Qdrant + BGE-M3 + BM25)."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default="./data/documents",
        help="Path direktori berisi dokumen privat (.pdf, .md, .txt, .docx).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Hapus seluruh koleksi Qdrant lama dan bangun ulang indeks dari nol.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = RAGConfig()

    print("============================================================")
    print(" Private AI — Pipeline Ingesti Dokumen Lokal (Zero External API)")
    print("============================================================")
    print(f" Direktori Sumber : {Path(args.dir).resolve()}")
    print(f" Qdrant Endpoint  : {cfg.qdrant_url} (Koleksi: {cfg.qdrant_collection})")
    print(f" Dense Model      : {cfg.dense_embed_model} [{cfg.embed_device}]")
    print(f" Sparse Model     : {cfg.sparse_embed_model} [ONNX CPU]")
    print(f" Reset Koleksi    : {'YA' if args.reset else 'TIDAK (Idempotent Update)'}")
    print("============================================================")

    start_ts = time.perf_counter()
    try:
        stats = ingest_directory(
            directory_path=args.dir,
            cfg=cfg,
            reset_collection=args.reset,
        )
    except Exception as exc:
        print(f"\n[ERROR] Gagal melakukan ingesti dokumen: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - start_ts
    if stats["files_processed"] == 0:
        print(
            "\n[WARN] Tidak ada dokumen (.pdf, .md, .txt, .docx) di direktori tersebut."
        )
        return 0

    print(f"\n[SUKSES] Selesai dalam {elapsed:.2f} detik!")
    print(f" - Total File Diproses : {stats['files_processed']}")
    print(f" - Total Chunk Vektor  : {stats['chunks_indexed']}")
    for fname in stats["files"]:
        print(f"   * {fname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
