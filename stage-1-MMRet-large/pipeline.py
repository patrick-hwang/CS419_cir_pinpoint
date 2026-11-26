"""Resumable end-to-end Stage 1 pipeline: PinPoint download + MMRet-large FAISS indexing.

Designed for Google Colab T4 with Google Drive persistence:
- Processes the corpus shard-by-shard (e.g. 5,000 signatures per shard).
- Skips any shard whose checkpoint already exists on Google Drive without re-downloading
  its images (maximizing recovery speed after a Colab VM reset).
- Downloads only missing images for the current unfinished shard, encodes them on GPU,
  atomically saves the shard to Drive, and optionally deletes local temp images to save disk.
- Assembles all shards into ``gallery.faiss`` and ``gallery_meta.json`` on Google Drive.
"""

from __future__ import annotations

import argparse
import json
import subprocess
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
from indexer import GalleryIndexer, _atomic_write_json
from prepare_pinpoint import collect_subset_signatures, download_signatures
from utils import count_parameters, cuda_sync, get_peak_vram_mb, reset_cuda_peak_vram

PINPOINT_REPO_URL = "https://github.com/pinterest/pinpoint-dataset.git"


def _default_output_dir() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_CACHE_DIR
    return DEFAULT_CACHE_DIR


def _default_image_dir() -> Path:
    if Path("/content").exists():
        return Path("/content/pinpoint_images")
    return DEFAULT_DATA_DIR


def ensure_pinpoint_metadata(pinpoint_dir: Path) -> Path:
    """Ensure ``pinpoint_dir`` contains ``index_signatures.txt``, cloning the repo if missing."""
    sig_file = pinpoint_dir / "index_signatures.txt"
    if sig_file.exists():
        return pinpoint_dir

    print(f"PinPoint metadata not found at {pinpoint_dir}. Cloning official repo...")
    pinpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", PINPOINT_REPO_URL, str(pinpoint_dir)],
        check=True,
    )
    if not sig_file.exists():
        raise FileNotFoundError(f"Expected {sig_file} after cloning {PINPOINT_REPO_URL}.")
    return pinpoint_dir


def resolve_target_signatures(
    pinpoint_dir: Path,
    output_dir: Path,
    mode: str,
    max_images: int | None,
    num_groups: int,
    extra_distractors: int,
    seed: int,
    force_rebuild: bool,
) -> list[str]:
    """Load locked ``target_signatures.json`` from Drive or build and persist it.

    Locking the exact signature list on Drive guarantees identical shard boundaries
    across Colab VM resets.
    """
    lock_path = output_dir / "target_signatures.json"
    if not force_rebuild and lock_path.exists():
        saved = json.loads(lock_path.read_text(encoding="utf-8"))
        if (
            saved.get("mode") == mode
            and saved.get("max_images") == max_images
            and isinstance(saved.get("signatures"), list)
        ):
            print(f"Resuming with locked signature list ({len(saved['signatures']):,} signatures) from {lock_path}")
            return saved["signatures"]

    ensure_pinpoint_metadata(pinpoint_dir)
    if mode == "full":
        with open(pinpoint_dir / "index_signatures.txt", encoding="utf-8") as f:
            sigs = [line.strip() for line in f if line.strip()]
    else:
        sigs = collect_subset_signatures(
            pinpoint_dir=pinpoint_dir,
            num_groups=num_groups,
            extra_distractors=extra_distractors,
            seed=seed,
        )

    if max_images is not None:
        sigs = sigs[:max_images]

    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        lock_path,
        {
            "mode": mode,
            "max_images": max_images,
            "num_signatures": len(sigs),
            "signatures": sigs,
        },
    )
    print(f"Locked {len(sigs):,} target signatures -> {lock_path}")
    return sigs


def _cleanup_shard_images(image_dir: Path, signatures: list[str]) -> None:
    """Remove temporary local JPEGs for a completed shard to keep Colab disk usage low."""
    for sig in signatures:
        p = image_dir / f"{sig}.jpg"
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified resumable Stage 1 pipeline: download PinPoint images shard-by-shard & build FAISS index on Drive."
    )
    parser.add_argument(
        "--pinpoint-dir",
        type=Path,
        default=Path("/content/pinpoint-dataset"),
        help="Path to PinPoint metadata repo (auto-cloned if missing).",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=_default_image_dir(),
        help="Fast local directory for temporary/cached images (default: /content/pinpoint_images on Colab).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(),
        help="Persistent output directory for shards, gallery.faiss & gallery_meta.json (auto-uses Google Drive on Colab).",
    )
    parser.add_argument("--mode", choices=["full", "subset"], default="full")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on total signatures (for quick test).")
    parser.add_argument("--num-groups", type=int, default=20, help="Used when --mode subset.")
    parser.add_argument("--extra-distractors", type=int, default=2000, help="Used when --mode subset.")
    parser.add_argument("--download-workers", type=int, default=48, help="Concurrent HTTP download threads.")
    parser.add_argument("--batch-size", type=int, default=INDEX_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument(
        "--cleanup-images",
        action="store_true",
        help="Delete local JPEGs of each shard after its embeddings are safely saved to Drive.",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore existing shards and re-encode everything.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_pipeline_start = time.perf_counter()
    target_sigs = resolve_target_signatures(
        pinpoint_dir=args.pinpoint_dir,
        output_dir=args.output_dir,
        mode=args.mode,
        max_images=args.max_images,
        num_groups=args.num_groups,
        extra_distractors=args.extra_distractors,
        seed=args.seed,
        force_rebuild=args.force_rebuild,
    )
    total = len(target_sigs)
    if total == 0:
        raise RuntimeError("No target signatures resolved.")

    # Lazy model loading: only loads MMRet-large on GPU if at least one shard is pending
    reset_cuda_peak_vram()
    indexer = GalleryIndexer(cache_dir=args.output_dir, load_model=False)

    shard_ranges = [
        (shard_idx, start, min(start + args.checkpoint_every, total))
        for shard_idx, start in enumerate(range(0, total, args.checkpoint_every))
    ]
    num_shards = len(shard_ranges)
    pending = [
        (idx, s, e)
        for idx, s, e in shard_ranges
        if args.force_rebuild or not indexer.is_shard_done(idx, s, e)
    ]

    print(
        f"\n=== Stage 1 Pipeline Status ===\n"
        f"Output dir (persistent): {args.output_dir}\n"
        f"Image dir (local)      : {args.image_dir}\n"
        f"Total signatures       : {total:,}\n"
        f"Shards completed       : {num_shards - len(pending)}/{num_shards}\n"
        f"Shards remaining       : {len(pending)}/{num_shards}\n"
    )

    if pending:
        indexer.ensure_model_loaded()
        num_params = count_parameters(indexer.model)
        print(f"Loaded MMRet-large ({num_params:,} params = {num_params / 1e6:.2f}M)")

    for shard_idx, start, end in pending:
        shard_sigs = target_sigs[start:end]
        print(f"\n--- Shard {shard_idx + 1}/{num_shards} [{start:,}..{end:,}] ---")

        # 1. Download only missing images for this shard
        available_sigs = download_signatures(
            signatures=shard_sigs,
            img_dir=args.image_dir,
            max_workers=args.download_workers,
        )
        rel_paths = [f"{sig}.jpg" for sig in available_sigs]
        print(f"Shard {shard_idx:04d}: {len(rel_paths)}/{len(shard_sigs)} valid images ready.")

        # 2. Encode this shard on GPU
        cuda_sync()
        t_s = time.perf_counter()
        shard_arr, shard_valid_rels = indexer.encode_shard(
            image_root=args.image_dir,
            relative_paths=rel_paths,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"Encoding shard {shard_idx:04d} ({start}..{end}/{total})",
        )
        cuda_sync()

        # 3. Atomically checkpoint shard to Google Drive
        indexer.save_shard(shard_idx, start, end, shard_arr, shard_valid_rels)
        print(
            f"Saved shard {shard_idx:04d} ({len(shard_valid_rels)} vectors) "
            f"in {time.perf_counter() - t_s:.1f}s -> {indexer.shard_dir}"
        )

        # 4. Optional local disk cleanup
        if args.cleanup_images:
            _cleanup_shard_images(args.image_dir, shard_sigs)

    # Assemble final FAISS index on Drive
    print("\nAssembling final FAISS index from all shards...")
    index, valid_rels = indexer.assemble_index_from_shards(
        num_shards=num_shards,
        image_root=args.image_dir,
    )
    total_elapsed = time.perf_counter() - t_pipeline_start

    print("\n=== Stage 1 Pipeline Complete ===")
    print(f"Indexed vectors : {index.ntotal:,} (dim={index.d})")
    print(f"Valid images    : {len(valid_rels):,}/{total:,}")
    print(f"Total time      : {total_elapsed:.2f}s")
    print(f"Peak VRAM       : {get_peak_vram_mb():.2f} MB")
    print(f"FAISS index     : {indexer.index_path}")
    print(f"Metadata JSON   : {indexer.meta_path}")


if __name__ == "__main__":
    main()
