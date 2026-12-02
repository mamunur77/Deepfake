#!/usr/bin/env python3
"""
scripts/download_checkpoints.py
===============================
Downloads trained deepfake detection checkpoints (.pt) from GitHub Releases
into outputs/<experiment>/best_model.pt so anyone cloning the repository
can run evaluation or inference with all models immediately.

Usage:
    python scripts/download_checkpoints.py
    python scripts/download_checkpoints.py --include-sota
    python scripts/download_checkpoints.py --force
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RELEASE_BASE_URL = "https://github.com/mamunur77/Deepfake/releases/download/v1.0.0"

CHECKPOINTS: dict[str, str] = {
    "dinov2_partial_best_model.pt": "outputs/dinov2_partial/best_model.pt",
    "dinov2_frozen_best_model.pt": "outputs/dinov2_frozen/best_model.pt",
    "efficientnet_b0_best_model.pt": "outputs/efficientnet_b0/best_model.pt",
    "video_dinov2_cached_best_model.pt": "outputs/video_dinov2_cached/best_model.pt",
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Download a single release asset with progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[skip] {dest.relative_to(PROJECT_ROOT)} already exists ({size_mb:.2f} MB)")
        return

    print(f"[download] {url}")
    print(f"       ->  {dest.relative_to(PROJECT_ROOT)}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\r           {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download trained deepfake checkpoints from GitHub Releases.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    parser.add_argument("--include-sota", action="store_true", help="Also download Hugging Face SOTA ViT weights.")
    args = parser.parse_args()

    print("=" * 70)
    print("  Downloading Trained Checkpoints (GitHub Release v1.0.0)")
    print("=" * 70)

    for asset_name, rel_dest in CHECKPOINTS.items():
        url = f"{RELEASE_BASE_URL}/{asset_name}"
        dest = PROJECT_ROOT / rel_dest
        try:
            download_file(url, dest, force=args.force)
        except Exception as exc:
            print(f"\n[error] Failed to download {asset_name}: {exc}")

    if args.include_sota:
        print("\n[sota] Running scripts/download_sota_weights.py ...")
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "download_sota_weights.py")],
            check=True,
        )

    print("\n[done] Checkpoint setup complete.")


if __name__ == "__main__":
    main()
