"""Local query script for searching the downloaded Stage 1 FAISS index."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from config import DEFAULT_CACHE_DIR, TOP_N_STAGE1
from indexer import GalleryIndexer


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a pre-built Stage 1 MMRet-large FAISS index.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Directory with gallery.faiss & gallery_meta.json.")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional local root dir to resolve relative image paths.")
    parser.add_argument("--query-images", type=Path, nargs="+", required=True, help="One or more reference image paths.")
    parser.add_argument("--instruction", type=str, required=True, help="Text modification instruction.")
    parser.add_argument("--top-n", type=int, default=TOP_N_STAGE1, help="Number of candidates to retrieve.")
    args = parser.parse_args()

    indexer = GalleryIndexer(cache_dir=args.cache_dir, load_model=True)
    index, rel_paths = indexer.load_cache(image_root=args.image_root)
    print(f"Loaded FAISS index: {index.ntotal:,} vectors (dim={index.d}), {len(rel_paths):,} items")

    t0 = time.perf_counter()
    results = indexer.search(
        query_images=args.query_images,
        instruction=args.instruction,
        top_n=args.top_n,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\nQuery latency: {elapsed_ms:.2f} ms")
    print(f"Instruction  : {args.instruction}")
    print("Top Results:")
    for rank, item in enumerate(results, start=1):
        print(
            f"  #{rank:>2d} | score={item['stage1_score']:+.4f} | "
            f"rel={item['relative_path']} | path={item['image_path']}"
        )


if __name__ == "__main__":
    main()
