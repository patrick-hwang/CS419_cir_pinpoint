"""H3 preflight (0 CU, no torch/faiss): check assets, scope sizes and the CU budget.

Run this before opening a Colab session. It refuses to guess: every number comes from the
repo files, and the timing model uses the throughput measured on this project's L4 run
(80.4 rerank pairs/s) plus a range for HF caption generation, which is the dominant cost.

    python experiments/scripts/preflight_h3.py
    python experiments/scripts/preflight_h3.py --inject-cap 50
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DEFAULT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from routing import is_routed_hard  # noqa: E402

RERANK_PAIRS_PER_SEC = 80.4  # measured on L4 (Stage 2, vLLM pooling)
L4_CU_PER_HOUR = 2.33
BASE_PATHS = {
    "pure": Path("stage-2-reranker/eval_results/stage2_pure_rerank/top50.json"),
    "fused_h4": Path("experiments/exp_h4_cirr_tuned/top50.json"),
}


def tar_member_count(tar_path: Path) -> int:
    with tarfile.open(tar_path, "r") as tf:
        return sum(1 for m in tf if m.isfile())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=REPO_DEFAULT)
    parser.add_argument("--base", choices=sorted(BASE_PATHS), default="pure")
    parser.add_argument("--inject-cap", type=int, default=50,
                        help="fixed injection depth N used by H3 (protocol default: 50)")
    parser.add_argument("--max-new-images", type=int, default=52989,
                        help="gallery images absent from the 336px tar (measured: 56,608 present of 109,597)")
    parser.add_argument("--caption-backend", choices=["vllm", "hf"], default="vllm",
                        help="vllm: batched generate (~0.06-0.15 s/query); hf: per-query generate")
    parser.add_argument("--caption-sec-range", type=float, nargs=2, default=None,
                        help="override seconds per caption")
    parser.add_argument("--rerank-backend", choices=["vllm", "hf"], default="vllm")
    args = parser.parse_args()
    if args.inject_cap != 50:
        parser.error("H3 injection depth is fixed at N=50 by the experiment protocol")

    problems: list[str] = []
    repo = args.repo_dir
    faiss_path = repo / "stage-1-MMRet-large" / "cache" / "gallery.faiss"
    meta_path = repo / "stage-1-MMRet-large" / "cache" / "gallery_meta.json"
    tar_path = repo / "stage-2-reranker" / "cache" / "stage2_images_336.tar"
    gt_path = repo / "web-ui" / "data" / "pinpoint_licensed.parquet"
    raw_path = repo / "stage-2-reranker" / "eval_results" / "raw_stage2_top50.parquet"
    base_path = repo / BASE_PATHS[args.base]

    print("=== 1. Assets ===")
    for p in (faiss_path, meta_path, tar_path, gt_path, raw_path, base_path):
        ok = p.exists()
        print(f"  [{'ok' if ok else 'MISSING'}] {p.relative_to(repo) if p.is_relative_to(repo) else p}"
              + (f"  ({p.stat().st_size / 1e6:.1f} MB)" if ok else ""))
        if not ok:
            problems.append(f"missing {p}")

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"  gallery: num_images={meta['num_images']:,} dim={meta['dimension']}")
        if meta["num_images"] != 109_597:
            problems.append("gallery size != 109,597")
    if tar_path.exists():
        n_tar = tar_member_count(tar_path)
        print(f"  tar files: {n_tar:,}")
        if n_tar != 56_608:
            problems.append(f"tar holds {n_tar:,} files, expected 56,608")

    print("\n=== 2. Base predictions ===")
    base_top50: dict = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    print(f"  {args.base}: {len(base_top50):,} queries")
    if len(base_top50) != 7_635:
        problems.append(f"base has {len(base_top50):,} queries, expected 7,635")

    print("\n=== 3. Scope (label-free router) ===")
    df = pd.read_parquet(gt_path)
    rows = df.to_dict(orient="records")
    n_all = len(rows)
    n_routed = sum(1 for r in rows if is_routed_hard(r))
    routed_multi = sum(1 for r in rows if is_routed_hard(r) and not bool(r["is_single"]))
    routed_kw = n_routed - routed_multi
    print(f"  all     = {n_all:,}")
    print(f"  routed  = {n_routed:,}  ({routed_multi:,} multi-image + {routed_kw:,} keyword-negation)")
    print(f"  router on private input: derive is_single from query_image_signature2 (routing.py)")

    print("\n=== 4. Budget projection ===")
    top_k = 50
    # rrf_merge truncates to top_k first, then the cap only decides how many of those slots
    # may be proxy-only candidates -> the pool never exceeds top_k; the cap trades base slots.
    pool = top_k
    if args.caption_sec_range:
        lo, hi = args.caption_sec_range
    else:
        lo, hi = (0.06, 0.15) if args.caption_backend == "vllm" else (0.8, 1.5)
    rows_out = []
    for scope, n in (("20-query smoke", min(20, n_routed)), ("routed", n_routed), ("all", n_all)):
        caption_lo = n * lo / 60.0
        caption_hi = n * hi / 60.0
        pairs = n * pool
        rerank_min = pairs / RERANK_PAIRS_PER_SEC / 60.0
        if args.rerank_backend == "hf":
            rerank_min *= 8
        dl = min(args.max_new_images, n * args.inject_cap)  # hard ceiling = gallery - tar
        dl_lo, dl_hi = dl / 60.0 / 60.0, dl / 40.0 / 60.0  # 40-60 images/s at 48 threads
        total_lo = caption_lo + rerank_min + dl_lo + 2.0
        total_hi = caption_hi + rerank_min + dl_hi + 4.0
        cu_lo, cu_hi = total_lo / 60.0 * L4_CU_PER_HOUR, total_hi / 60.0 * L4_CU_PER_HOUR
        rows_out.append((scope, n, pool, pairs, dl, total_lo, total_hi, cu_lo, cu_hi))
    hdr = (f"{'scope':16s} {'queries':>8s} {'pairs':>9s} {'imgs<= ':>9s} "
           f"{'wall_min':>13s} {'CU(L4)':>13s}")
    print(hdr)
    print("-" * len(hdr))
    for scope, n, pl, pairs, dl, lo_m, hi_m, cu_lo, cu_hi in rows_out:
        print(f"{scope:16s} {n:8,} {pairs:9,} {dl:9,} {lo_m:6.0f}-{hi_m:<6.0f} {cu_lo:5.1f}-{cu_hi:<5.1f}")
    print(f"\n  Assumptions: 80.4 rerank pairs/s (measured, vLLM pooling); captions via {args.caption_backend}")
    print(f"  ({lo}-{hi} s/query); pool = top_k = {top_k} (the inject cap trades base slots, it does not grow the pool).")
    print("  Image downloads: <=%d novel slots/query, ceiling %s images (gallery - tar = %s)."
          % (args.inject_cap, f"{args.max_new_images:,}", f"{args.max_new_images:,}"))
    print("  Injection depth is fixed at N=50; PinPoint metrics are post-hoc only.")
    print("  The download column is an upper bound: candidates already in the tar cost nothing.")

    print("\n=== 5. Verdict ===")
    if problems:
        print("  BLOCKED:")
        for p in problems:
            print(f"   - {p}")
        return 1
    print("  Assets and base OK. H3 can run; the only GPU-side unknowns are the caption prompt")
    print("  and image coverage, both covered by the 20-query smoke run (--max-queries 20).")
    print("  Colab needs: pip install vllm faiss-cpu qwen-vl-utils")
    print("  Run the 20-query smoke with the SAME --proxy-backend you intend to use for the full run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
