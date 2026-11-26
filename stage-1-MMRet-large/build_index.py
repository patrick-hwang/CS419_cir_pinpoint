"""CLI script to embed PinPoint images with MMRet-large and build a portable FAISS index."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import (
    COLAB_DRIVE_CACHE_DIR,
    COLAB_DRIVE_ROOT,
    DEFAULT_CACHE_DIR,
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_DATA_DIR,
    DEFAULT_NUM_WORKERS,
    INDEX_BATCH_SIZE,
)
from indexer import GalleryIndexer
from utils import count_parameters, cuda_sync, get_peak_vram_mb, reset_cuda_peak_vram

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_relative_paths(image_dir: Path, manifest_path: Path | None) -> list[str]:
    """Load relative image paths from manifest.json or scan ``image_dir`` recursively."""
    if manifest_path is not None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(manifest["relative_paths"])

    default_manifest = image_dir / "manifest.json"
    if default_manifest.exists():
        manifest = json.loads(default_manifest.read_text(encoding="utf-8"))
        return list(manifest["relative_paths"])

    paths = sorted(
        p.relative_to(image_dir).as_posix()
        for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    return paths


def _default_output_dir() -> Path:
    """Use Google Drive cache dir automatically on Colab when Drive is mounted."""
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_CACHE_DIR
    return DEFAULT_CACHE_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 MMRet-large FAISS index.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_DATA_DIR, help="Gallery image root directory.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest.json from prepare_pinpoint.py.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(),
        help="Output directory for FAISS files (auto-uses Google Drive on Colab if mounted).",
    )
    parser.add_argument("--batch-size", type=int, default=INDEX_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore existing shard checkpoints.")
    args = parser.parse_args()

    rel_paths = collect_relative_paths(args.image_dir, args.manifest)
    if not rel_paths:
        raise RuntimeError(f"No images found in {args.image_dir}. Run prepare_pinpoint.py first.")

    reset_cuda_peak_vram()
    indexer = GalleryIndexer(cache_dir=args.output_dir, load_model=True)
    num_params = count_parameters(indexer.model)
    print(f"Loaded MMRet-large ({num_params:,} params = {num_params / 1e6:.2f}M)")
    print(f"Indexing {len(rel_paths)} images from {args.image_dir} -> {args.output_dir}")

    cuda_sync()
    t0 = time.perf_counter()
    index, valid_rels = indexer.build_index(
        image_root=args.image_dir,
        relative_paths=rel_paths,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        checkpoint_every=args.checkpoint_every,
        force_rebuild=args.force_rebuild,
    )
    cuda_sync()
    elapsed_s = time.perf_counter() - t0

    print("\n=== Stage 1 Indexing Complete ===")
    print(f"Indexed vectors : {index.ntotal:,} (dim={index.d})")
    print(f"Valid images    : {len(valid_rels):,}/{len(rel_paths):,}")
    print(f"Total time      : {elapsed_s:.2f}s")
    print(f"Peak VRAM       : {get_peak_vram_mb():.2f} MB")
    print(f"FAISS index     : {indexer.index_path}")
    print(f"Metadata JSON   : {indexer.meta_path}")


if __name__ == "__main__":
    main()
