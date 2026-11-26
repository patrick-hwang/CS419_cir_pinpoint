"""Download and prepare PinPoint gallery images for Stage 1 FAISS indexing."""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from config import DEFAULT_DATA_DIR
from utils import is_valid_sig, signature_to_url


def _download_one(args: tuple[str, Path, int]) -> tuple[str, bool]:
    sig, out_dir, timeout = args
    out_path = out_dir / f"{sig}.jpg"
    if out_path.exists() and out_path.stat().st_size > 0:
        return sig, True
    try:
        resp = requests.get(signature_to_url(sig), timeout=timeout)
        if resp.status_code == 200 and len(resp.content) > 100:
            tmp_path = out_dir / f"{sig}.tmp"
            tmp_path.write_bytes(resp.content)
            with Image.open(tmp_path) as im:
                im.verify()
            tmp_path.replace(out_path)
            return sig, True
    except Exception:
        pass
    return sig, False


def download_signatures(
    signatures: list[str],
    img_dir: Path,
    max_workers: int = 48,
    timeout: int = 12,
) -> list[str]:
    """Concurrently download and verify JPEG images for PinPoint signatures."""
    img_dir.mkdir(parents=True, exist_ok=True)
    sig_list = sorted({s for s in signatures if is_valid_sig(s)})
    available: list[str] = []

    tasks = [(sig, img_dir, timeout) for sig in sig_list]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading PinPoint images"):
            sig, ok = fut.result()
            if ok:
                available.append(sig)

    return sorted(available)


def collect_subset_signatures(
    pinpoint_dir: Path,
    num_groups: int,
    extra_distractors: int,
    seed: int,
) -> list[str]:
    """Collect ground-truth + hard-distractor signatures for a stratified PinPoint subset."""
    gt_full = pd.read_parquet(pinpoint_dir / "pinpoint_licensed.parquet")
    with open(pinpoint_dir / "index_signatures.txt", encoding="utf-8") as f:
        all_corpus_sigs = [line.strip() for line in f if line.strip()]

    rng = random.Random(seed)
    grp_meta = (
        gt_full.groupby(["query_image_signature", "query_image_signature2"], dropna=False)
        .agg(n=("query_id", "count"))
        .reset_index()
    )
    eligible = grp_meta[(grp_meta["n"] >= 4) & (grp_meta["n"] <= 8)]
    sampled_keys = rng.sample(
        list(zip(eligible["query_image_signature"], eligible["query_image_signature2"])),
        min(num_groups, len(eligible)),
    )
    key_set = set(sampled_keys)

    needed: set[str] = set()
    for _, row in gt_full.iterrows():
        if (row["query_image_signature"], row["query_image_signature2"]) not in key_set:
            continue
        for col in ("query_image_signature", "query_image_signature2"):
            if is_valid_sig(row[col]):
                needed.add(row[col])
        needed.update(row["positive_candidates"])
        if row["negative_candidates"] is not None:
            needed.update(row["negative_candidates"])

    corpus_set = set(all_corpus_sigs)
    distractors = [s for s in all_corpus_sigs if s not in needed]
    needed.update(rng.sample(distractors, min(extra_distractors, len(distractors))))

    # Only keep signatures that belong to the gallery corpus
    return sorted(s for s in needed if s in corpus_set)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PinPoint gallery images and manifest.")
    parser.add_argument(
        "--pinpoint-dir",
        type=Path,
        required=True,
        help="Path to PinPoint dataset directory (containing index_signatures.txt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory to store downloaded images and manifest.json.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "subset"],
        default="full",
        help="'full' downloads all corpus signatures in index_signatures.txt; 'subset' samples a smaller eval set.",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on number of images (for testing).")
    parser.add_argument("--num-groups", type=int, default=20, help="Used when --mode subset.")
    parser.add_argument("--extra-distractors", type=int, default=2000, help="Used when --mode subset.")
    parser.add_argument("--workers", type=int, default=48, help="Concurrent download threads.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "full":
        sig_file = args.pinpoint_dir / "index_signatures.txt"
        with open(sig_file, encoding="utf-8") as f:
            target_sigs = [line.strip() for line in f if line.strip()]
    else:
        target_sigs = collect_subset_signatures(
            pinpoint_dir=args.pinpoint_dir,
            num_groups=args.num_groups,
            extra_distractors=args.extra_distractors,
            seed=args.seed,
        )

    if args.max_images is not None:
        target_sigs = target_sigs[: args.max_images]

    print(f"Preparing {len(target_sigs)} PinPoint gallery signatures -> {args.output_dir}")
    available_sigs = download_signatures(
        signatures=target_sigs,
        img_dir=args.output_dir,
        max_workers=args.workers,
    )

    manifest = {
        "mode": args.mode,
        "requested_count": len(target_sigs),
        "downloaded_count": len(available_sigs),
        "relative_paths": [f"{sig}.jpg" for sig in available_sigs],
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Done: {len(available_sigs)}/{len(target_sigs)} valid images.\n"
        f"Manifest written to: {manifest_path}"
    )


if __name__ == "__main__":
    main()
