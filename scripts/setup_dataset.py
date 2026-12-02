#!/usr/bin/env python3
"""
scripts/setup_dataset.py
========================
One-command dataset preparation for local training and evaluation.

Modes:
    --mode demo   : Generates synthetic sample videos, extracts faces via MTCNN,
                    and creates data/splits/{train,val,test}.csv (zero auth).
    --mode kaggle : Downloads a public Kaggle dataset via `kagglehub` or `kaggle` CLI,
                    extracts faces (if video dataset), and creates data/splits/.

Usage:
    python scripts/setup_dataset.py --mode demo
    python scripts/setup_dataset.py --mode kaggle --dataset ai-faces
    python scripts/setup_dataset.py --mode kaggle --dataset celeb-df
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.face_extract import extract_frames_from_video, run_extraction
from src.data.make_splits import create_and_save_splits

KAGGLE_DATASETS = {
    "ai-faces": "xhlulu/140k-real-and-fake-faces",
    "face-swaps": "ciplab/real-and-fake-face-detection",
    "celeb-df": "reubensuju/celeb-df-v2",
}


def setup_demo_dataset(n_frames: int = 12) -> None:
    """Create tiny synthetic dataset + face crops + splits for local testing/training."""
    print("[setup_dataset] Generating synthetic demo videos...")
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "create_face_test_data.py")], check=True)

    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    splits_dir = PROJECT_ROOT / "data" / "splits"

    print(f"[setup_dataset] Extracting faces from {raw_dir} -> {processed_dir} ...")
    run_extraction(
        input_dir=raw_dir,
        output_dir=processed_dir,
        n_frames=n_frames,
        margin=70,
        size=224,
        device="cpu",
    )

    # Fallback for synthetic drawn videos where MTCNN detects no real human face:
    # save resized sampled frames directly so train/val/test splits are always populated.
    for label_name in ("real", "fake"):
        raw_label_dir = raw_dir / label_name
        if not raw_label_dir.exists():
            continue
        for vid_path in sorted(raw_label_dir.glob("*.mp4")):
            out_sub = processed_dir / label_name / vid_path.stem
            if out_sub.exists() and any(out_sub.iterdir()):
                continue
            frames = extract_frames_from_video(vid_path, n_frames=n_frames)
            if frames:
                out_sub.mkdir(parents=True, exist_ok=True)
                for idx, pil_img in frames:
                    pil_img.resize((224, 224)).save(out_sub / f"frame_{idx:04d}.jpg")

    print(f"[setup_dataset] Building stratified splits in {splits_dir} ...")
    create_and_save_splits(
        data_dir=processed_dir,
        output_dir=splits_dir,
        split_ratios=(0.6, 0.2, 0.2),
        seed=42,
    )
    print("[setup_dataset] Demo dataset ready! You can now run:")
    print("  python scripts/train.py --config configs/dinov2_frozen.yaml --debug")


def setup_kaggle_dataset(dataset_key: str) -> None:
    """Download a Kaggle dataset using kagglehub or kaggle CLI."""
    slug = KAGGLE_DATASETS[dataset_key]
    raw_dir = PROJECT_ROOT / "data" / "raw" / dataset_key
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup_dataset] Downloading Kaggle dataset '{slug}' -> {raw_dir} ...")
    try:
        import kagglehub  # type: ignore

        downloaded_path = kagglehub.dataset_download(slug)
        print(f"[setup_dataset] Downloaded to: {downloaded_path}")
        print("[setup_dataset] Next steps:")
        print(f"  1. Extract/point data from: {downloaded_path}")
        print("  2. Run: python scripts/extract_faces.py --input_dir <raw_dir> --output_dir data/processed")
        print("  3. Run: python src/data/make_splits.py --data_dir data/processed --output_dir data/splits")
        return
    except ImportError:
        pass

    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", slug, "-p", str(raw_dir), "--unzip"],
            check=True,
        )
        print(f"[setup_dataset] Downloaded and unzipped into {raw_dir}")
    except FileNotFoundError:
        print("[error] Neither 'kagglehub' nor 'kaggle' CLI is installed.")
        print("        Install one with: pip install kagglehub")
        print(f"        Or download manually from: https://www.kaggle.com/datasets/{slug}")
        sys.exit(1)
    except subprocess.CalledProcessError as exc:
        print(f"[error] Kaggle download failed: {exc}")
        print("        Ensure KAGGLE_USERNAME / KAGGLE_KEY or ~/.kaggle/kaggle.json is configured.")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets for local training and evaluation.")
    parser.add_argument("--mode", choices=["demo", "kaggle"], default="demo", help="Dataset setup mode.")
    parser.add_argument(
        "--dataset",
        choices=list(KAGGLE_DATASETS.keys()),
        default="ai-faces",
        help="Kaggle dataset preset when --mode kaggle is used.",
    )
    parser.add_argument("--n-frames", type=int, default=12, help="Frames per demo video.")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    if args.mode == "demo":
        setup_demo_dataset(n_frames=args.n_frames)
    else:
        setup_kaggle_dataset(args.dataset)


if __name__ == "__main__":
    main()
