"""Phase 2B (L4 GPU, ~0.75-1.15 CU): Full PinPoint Top-50 Reranking with Prefix-Cache Sorting & Sharded Checkpoints.

Workflow:
1. Copies `stage2_images_336.tar` from Google Drive to local NVMe `/content/` (~8s) and extracts it (~5s).
2. Reads `calibration_report.json` (or explicit CLI overrides) to select the winning sub-4B model & alpha.
3. Sorts all 7,635 queries by `(query_image_signature, query_image_signature2, query_id)` so queries
   sharing the same reference image(s) execute consecutively (maximizing vLLM Prefix KV-Cache hits).
4. Processes in resumable shards of 500 queries (`shards/shard_XXXX.parquet`) atomically saved to Drive.
5. Merges all shards -> `raw_stage2_top50.parquet`, runs `fuse_and_export.py` for BOTH:
   - `stage2_pure_rerank/`
   - `stage2_calibrated_fusion/`
6. Optionally flushes Drive (`os.sync()`) and writes `/content/UNASSIGN_NOW` so Colab Watchdog releases the L4 GPU immediately.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import (
    CHECKPOINT_EVERY_QUERIES,
    COLAB_NVME_IMG_DIR,
    COLAB_UNASSIGN_SENTINEL,
    DEFAULT_STAGE1_EVAL_DIR,
    PINPOINT_REPO_URL,
    RERANKER_PRIMARY_ID,
    TOP_K_RERANK,
    default_image_tar_path,
    default_stage2_work_dir,
    is_valid_sig,
    normalize_qid,
)
from fuse_and_export import evaluate_and_export_variant, print_github_comparison
from rerank_engine import MultimodalRerankerEngine, get_peak_vram_mb, load_pil_rgb


def ensure_pinpoint_repo(pinpoint_dir: Path) -> Path:
    parquet_path = pinpoint_dir / "pinpoint_licensed.parquet"
    if parquet_path.exists():
        return parquet_path
    pinpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", PINPOINT_REPO_URL, str(pinpoint_dir)], check=True)
    return parquet_path


def ensure_images_on_nvme(tar_path: Path, nvme_dir: Path) -> Path:
    """Copy tar from Google Drive to /content NVMe and extract once per runtime."""
    marker = nvme_dir / ".unpacked_ok"
    if marker.exists():
        print(f"NVMe image cache ready: {nvme_dir}")
        return nvme_dir
    if not tar_path.exists():
        raise FileNotFoundError(f"Image pack tar not found: {tar_path}. Run pack_dataset_cpu.py in Phase 1 first.")

    t0 = time.perf_counter()
    nvme_dir.mkdir(parents=True, exist_ok=True)
    local_tar = Path("/content/_stage2_images_local.tar")
    if str(tar_path).startswith("/content/drive"):
        print(f"Copying {tar_path} -> {local_tar} ...")
        shutil.copy2(tar_path, local_tar)
        src_tar = local_tar
    else:
        src_tar = tar_path

    print(f"Extracting {src_tar} -> {nvme_dir} ...")
    with tarfile.open(src_tar, "r") as tf:
        tf.extractall(nvme_dir)

    if local_tar.exists():
        local_tar.unlink(missing_ok=True)

    marker.write_text("ok", encoding="utf-8")
    print(f"Unpacked Stage 2 images to NVMe in {time.perf_counter() - t0:.1f}s")
    return nvme_dir


def _load_query_bundle(
    img_dir: Path,
    s1_sig: str,
    s2_sig: str,
    cand_sigs: list[str],
) -> tuple[list[Image.Image], list[Image.Image | None]]:
    q_imgs: list[Image.Image] = []
    for sig in (s1_sig, s2_sig):
        if is_valid_sig(sig):
            p = img_dir / f"{sig}.jpg"
            if p.exists():
                try:
                    q_imgs.append(load_pil_rgb(p))
                except Exception:
                    pass

    c_imgs: list[Image.Image | None] = []
    for sig in cand_sigs:
        p = img_dir / f"{sig}.jpg"
        if p.exists():
            try:
                c_imgs.append(load_pil_rgb(p))
            except Exception:
                c_imgs.append(None)
        else:
            c_imgs.append(None)
    return q_imgs, c_imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B: Full PinPoint Top-50 Stage 2 Reranking.")
    parser.add_argument("--pinpoint-dir", type=Path, default=Path("/content/pinpoint-dataset"))
    parser.add_argument("--stage1-parquet", type=Path, default=DEFAULT_STAGE1_EVAL_DIR / "per_query_eval.parquet")
    parser.add_argument("--image-tar", type=Path, default=default_image_tar_path())
    parser.add_argument("--nvme-img-dir", type=Path, default=COLAB_NVME_IMG_DIR)
    parser.add_argument("--work-dir", type=Path, default=default_stage2_work_dir())
    parser.add_argument("--model-id", type=str, default=None, help="Override calibrated model_id.")
    parser.add_argument("--model-mode", type=str, default=None, choices=["reranker", "instruct"])
    parser.add_argument("--alpha", type=float, default=None, help="Override calibrated fusion alpha.")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "hf"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=TOP_K_RERANK)
    parser.add_argument("--shard-size", type=int, default=CHECKPOINT_EVERY_QUERIES)
    parser.add_argument("--max-queries", type=int, default=None, help="Optional limit for smoke testing.")
    parser.add_argument("--auto-unassign", action="store_true", help="Touch /content/UNASSIGN_NOW after os.sync().")
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve model & alpha from CIRR calibration report (or explicit CLI flags)
    calib_path = args.work_dir / "calibration_report.json"
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {}
    model_id = args.model_id or calib.get("best_model_id", RERANKER_PRIMARY_ID)
    model_mode = args.model_mode or calib.get("best_model_mode", "reranker")
    alpha = float(args.alpha if args.alpha is not None else calib.get("best_alpha", 0.80))
    print(f"Stage 2 Configuration: model={model_id} | mode={model_mode} | alpha={alpha:.2f} | top_k={args.top_k}")

    # 2. Ensure PinPoint metadata + NVMe images
    gt_parquet = ensure_pinpoint_repo(args.pinpoint_dir)
    img_dir = ensure_images_on_nvme(args.image_tar, args.nvme_img_dir)

    gt_df = pd.read_parquet(gt_parquet)
    s1_df = pd.read_parquet(args.stage1_parquet)

    # 3. Sort by (query_image_signature, query_image_signature2, query_id) for maximum Prefix KV-Cache reuse
    s1_df = s1_df.copy()
    s1_df["query_id"] = s1_df["query_id"].map(normalize_qid)
    s1_df = s1_df.sort_values(
        by=["query_image_signature", "query_image_signature2", "query_id"],
        ascending=True,
    ).reset_index(drop=True)
    if args.max_queries is not None:
        s1_df = s1_df.head(args.max_queries)

    total_queries = len(s1_df)
    num_shards = (total_queries + args.shard_size - 1) // args.shard_size
    print(f"Total queries to rerank: {total_queries:,} across {num_shards} shard(s) of {args.shard_size}.")

    # Check which shards are already done on Drive
    pending_shards = [
        sid for sid in range(num_shards) if not (shards_dir / f"shard_{sid:04d}.parquet").exists()
    ]
    print(f"Already completed shards: {num_shards - len(pending_shards)}/{num_shards} | Pending: {len(pending_shards)}")

    engine: MultimodalRerankerEngine | None = None
    param_report: dict[str, Any] = {}
    active_backend = "cached"
    inference_elapsed = 0.0
    scored_queries = 0

    if pending_shards:
        engine = MultimodalRerankerEngine(
            model_id=model_id,
            model_mode=model_mode,
            backend=args.backend,
            batch_size=args.batch_size,
        )
        param_report = engine.param_report
        active_backend = engine.active_backend

        t_inf0 = time.perf_counter()
        superbatch_queries = 10  # 10 queries x 50 candidates = 500 pairs per vLLM super-batch
        with ThreadPoolExecutor(max_workers=4) as loader_pool:
            for sid in pending_shards:
                ts0 = time.perf_counter()
                start_i = sid * args.shard_size
                end_i = min(total_queries, start_i + args.shard_size)
                slice_rows = s1_df.iloc[start_i:end_i].to_dict(orient="records")
                shard_records: list[dict[str, Any]] = []

                for sb_start in range(0, len(slice_rows), superbatch_queries):
                    sb_rows = slice_rows[sb_start : sb_start + superbatch_queries]
                    futs = [
                        loader_pool.submit(
                            _load_query_bundle,
                            img_dir,
                            str(r["query_image_signature"]),
                            str(r.get("query_image_signature2") or ""),
                            list(r["retrieved_items"])[: args.top_k],
                        )
                        for r in sb_rows
                    ]
                    bundles = [
                        (q_imgs, str(r["instruction"]), c_imgs)
                        for r, fut in zip(sb_rows, futs)
                        for q_imgs, c_imgs in [fut.result()]
                    ]
                    scored_list = engine.score_queries_superbatch(bundles)
                    for row, (logits, probs) in zip(sb_rows, scored_list):
                        c_sigs = [str(x) for x in list(row["retrieved_items"])[: args.top_k]]
                        s1_scores = [float(x) for x in list(row["retrieved_scores"])[: args.top_k]]
                        shard_records.append(
                            {
                                "query_id": row["query_id"],
                                "retrieved_items": c_sigs,
                                "stage1_scores": s1_scores,
                                "stage2_logits": [round(x, 5) for x in logits],
                                "stage2_probs": [round(x, 6) for x in probs],
                            }
                        )
                        scored_queries += 1

                # Atomic write shard to Drive
                shard_path = shards_dir / f"shard_{sid:04d}.parquet"
                tmp_path = shard_path.with_suffix(".parquet.tmp")
                pd.DataFrame(shard_records).to_parquet(tmp_path, index=False)
                os.replace(tmp_path, shard_path)
                shard_sec = time.perf_counter() - ts0
                pairs_done = len(shard_records) * args.top_k
                print(
                    f"[Shard {sid:04d}/{num_shards - 1:04d}] Saved {len(shard_records)} queries "
                    f"({pairs_done:,} pairs) in {shard_sec:.1f}s ({pairs_done / max(shard_sec, 0.1):.1f} pairs/s)",
                    flush=True,
                )

        inference_elapsed = time.perf_counter() - t_inf0

    peak_vram = get_peak_vram_mb()
    if engine is not None:
        engine.close()

    # 4. Merge all shards into raw_stage2_top50.parquet
    shard_dfs = [pd.read_parquet(shards_dir / f"shard_{sid:04d}.parquet") for sid in range(num_shards)]
    raw_df = pd.concat(shard_dfs, ignore_index=True)
    raw_df = raw_df.sort_values("query_id").reset_index(drop=True)
    raw_out = args.work_dir / "raw_stage2_top50.parquet"
    raw_df.to_parquet(raw_out, index=False)
    print(f"Merged {len(raw_df):,} reranked queries -> {raw_out}")

    # 5. Export BOTH Pure Stage-2 and Calibrated Fusion Stage-1+2
    diagnostics = {
        "stage2_model_id": model_id,
        "stage2_model_mode": model_mode,
        "backend": active_backend,
        "top_k_reranked": args.top_k,
        "param_audit": param_report,
        "peak_vram_mb": round(peak_vram, 2),
        "inference_sec": round(inference_elapsed, 2),
        "avg_latency_ms_per_query": round((inference_elapsed * 1000.0) / max(1, scored_queries), 2),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }
    short_name = Path(model_id).name
    gh_csv = args.pinpoint_dir / "metrics.csv"

    pure_sum = evaluate_and_export_variant(
        raw_df=raw_df,
        gt_df=gt_df if args.max_queries is None else gt_df[gt_df["query_id"].map(normalize_qid).isin(set(raw_df["query_id"]))],
        out_dir=args.work_dir / "stage2_pure_rerank",
        variant_name=f"Stage 2 — {short_name} (Pure)",
        alpha=1.0,
        extra_meta={"diagnostics": diagnostics},
    )
    print_github_comparison(pure_sum, gh_csv)

    fused_sum = evaluate_and_export_variant(
        raw_df=raw_df,
        gt_df=gt_df if args.max_queries is None else gt_df[gt_df["query_id"].map(normalize_qid).isin(set(raw_df["query_id"]))],
        out_dir=args.work_dir / "stage2_calibrated_fusion",
        variant_name=f"Stage 2 — {short_name} + MMRet Fusion (a={alpha:.2f})",
        alpha=alpha,
        extra_meta={"diagnostics": diagnostics},
    )
    print_github_comparison(fused_sum, gh_csv)

    if hasattr(os, "sync"):
        os.sync()

    if args.auto_unassign:
        print(f"All artifacts flushed to Drive. Triggering Auto-Unassign sentinel: {COLAB_UNASSIGN_SENTINEL}")
        COLAB_UNASSIGN_SENTINEL.write_text("DONE\n", encoding="utf-8")


if __name__ == "__main__":
    main()
