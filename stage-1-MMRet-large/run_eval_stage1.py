"""Batch inference & evaluation on all PinPoint queries (7,635) using Stage 1 MMRet-large + FAISS.

Computes mAP@K, Recall@K, Precision@K, NegRecall@K, and mAP@K_noNeg for K in {1, 5, 10, 25, 50},
breaks down metrics by ALL / SINGLE / MULTI and query_category, saves artifacts to Google Drive
(for both official PinPoint compatibility and Web UI error analysis), and compares with GitHub's
official baseline (bge_vl_clip_large_retrieval_results_licensed in metrics.csv).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import (
    COLAB_DRIVE_CACHE_DIR,
    COLAB_DRIVE_ROOT,
    DEFAULT_CACHE_DIR,
    DEFAULT_NUM_WORKERS,
    DEVICE,
    DTYPE,
    INDEX_BATCH_SIZE,
    STAGE1_MODEL_ID,
)
from prepare_pinpoint import download_signatures
from utils import (
    cuda_sync,
    extract_features,
    get_peak_vram_mb,
    is_valid_sig,
    load_image,
    load_mmret_model,
    reset_cuda_peak_vram,
)

PINPOINT_REPO_URL = "https://github.com/pinterest/pinpoint-dataset.git"
EVAL_KS: tuple[int, ...] = (1, 5, 10, 25, 50)


def normalize_qid(query_id: Any) -> str:
    """Normalize ``query_00001`` to ``00001`` matching PinPoint's evaluate.py."""
    s = str(query_id)
    if s.startswith("query_"):
        return s[6:].zfill(5)
    return s.zfill(5)


def ensure_pinpoint_repo(pinpoint_dir: Path) -> Path:
    """Clone PinPoint metadata repo if ``pinpoint_licensed.parquet`` is missing."""
    parquet_path = pinpoint_dir / "pinpoint_licensed.parquet"
    if parquet_path.exists():
        return pinpoint_dir
    print(f"Cloning official PinPoint repo into {pinpoint_dir}...")
    pinpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", PINPOINT_REPO_URL, str(pinpoint_dir)],
        check=True,
    )
    return pinpoint_dir


class _QueryImageDataset(Dataset):
    """Loads unique query images and preprocesses them into tensors in parallel workers."""

    def __init__(self, sigs: list[str], img_dir: Path, processor: object) -> None:
        self.sigs = sigs
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self) -> int:
        return len(self.sigs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | None, str]:
        sig = self.sigs[idx]
        path = self.img_dir / f"{sig}.jpg"
        try:
            img = load_image(path)
            pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
            return pixel_values, sig
        except Exception:
            return None, sig


def _collate_query_imgs(
    batch: list[tuple[torch.Tensor | None, str]],
) -> tuple[torch.Tensor | None, list[str]]:
    tensors: list[torch.Tensor] = []
    sigs: list[str] = []
    for tensor, sig in batch:
        if tensor is not None:
            tensors.append(tensor)
            sigs.append(sig)
    if not tensors:
        return None, []
    return torch.stack(tensors, dim=0), sigs


def encode_unique_query_images(
    model: torch.nn.Module,
    sigs: list[str],
    img_dir: Path,
    batch_size: int,
    num_workers: int,
) -> dict[str, np.ndarray]:
    """Batch-encode all unique query images once into raw (unnormalized) float32 features."""
    dataset = _QueryImageDataset(sigs, img_dir, processor=model.processor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_query_imgs,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    sig_to_feat: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for batch_pixels, batch_sigs in tqdm(loader, desc="Encoding unique query images", unit="batch"):
            if batch_pixels is None or not batch_sigs:
                continue
            pixel_values = batch_pixels.to(device=DEVICE, dtype=DTYPE, non_blocking=True)
            feats = extract_features(model.get_image_features(pixel_values=pixel_values)).float().cpu().numpy().astype(np.float32)
            for sig, vec in zip(batch_sigs, feats):
                sig_to_feat[sig] = vec
    return sig_to_feat


def encode_all_instructions(
    model: torch.nn.Module,
    instructions: list[str],
    batch_size: int = 256,
) -> np.ndarray:
    """Batch-encode all text instructions into raw (unnormalized) float32 features."""
    all_feats: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(instructions), batch_size), desc="Encoding query texts", unit="batch"):
            batch_texts = instructions[start : start + batch_size]
            txt_inputs = model.processor(
                text=batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(DEVICE)
            feats = extract_features(model.get_text_features(**txt_inputs)).float().cpu().numpy().astype(np.float32)
            all_feats.append(feats)
    return np.vstack(all_feats)


def _to_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if not isinstance(val, list):
        return []
    return [str(x) for x in val if x is not None]


def calc_metrics_at_k(retrieved: list[str], relevant: list[str], k: int) -> tuple[float, float, float]:
    """Exact PinPoint formula for (precision@k, recall@k, ap@k)."""
    if not relevant:
        return 0.0, 0.0, 0.0
    rel_set = set(relevant)
    ret_k = retrieved[:k]
    hits = 0
    ap_sum = 0.0
    for i, item in enumerate(ret_k):
        if item in rel_set:
            hits += 1
            ap_sum += hits / (i + 1)
    precision = hits / k if k > 0 else 0.0
    recall = hits / len(relevant)
    ap = ap_sum / min(len(relevant), k)
    return precision, recall, ap


def calc_neg_recall_at_k(retrieved: list[str], negative: list[str], k: int) -> float:
    """Exact PinPoint formula for NegRecall@k."""
    if not negative:
        return 0.0
    neg_set = set(negative)
    neg_hits = sum(1 for item in retrieved[:k] if item in neg_set)
    return neg_hits / min(len(negative), k)


def aggregate_split(df: pd.DataFrame, split_name: str, ks: tuple[int, ...] = EVAL_KS) -> dict[str, Any]:
    """Aggregate mean metrics across a DataFrame slice."""
    row: dict[str, Any] = {
        "split": split_name,
        "total_queries": int(len(df)),
    }
    if len(df) == 0:
        return row
    for k in ks:
        row[f"mAP@{k}"] = float(df[f"ap@{k}"].mean())
        row[f"Recall@{k}"] = float(df[f"recall@{k}"].mean())
        row[f"Precision@{k}"] = float(df[f"precision@{k}"].mean())
        row[f"mAP@{k}_noNeg"] = float(df[f"ap@{k}_noNeg"].mean())
        row[f"NegRecall@{k}"] = float(df[f"neg_recall@{k}"].mean())
    row["delta_mAP@10_noNeg"] = row["mAP@10_noNeg"] - row["mAP@10"]

    # Linguistic sensitivity range across paraphrase groups (matching PinPoint evaluate.py: uses ap@10 / precision@10)
    grp_ranges = []
    for _, grp in df.groupby(["query_image_signature", "query_image_signature2"], dropna=False):
        if len(grp) > 1:
            grp_ranges.append(float(grp["ap@10"].max() - grp["ap@10"].min()))
    row["ling_sens_range"] = float(np.mean(grp_ranges)) if grp_ranges else 0.0
    return row


def _default_cache_dir() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_CACHE_DIR
    return DEFAULT_CACHE_DIR


def _default_eval_dir() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_ROOT / "cir_pinpoint" / "eval_stage1"
    return Path(__file__).resolve().parent / "eval_results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Stage 1 inference and evaluation on PinPoint.")
    parser.add_argument("--pinpoint-dir", type=Path, default=Path("/content/pinpoint-dataset"))
    parser.add_argument("--cache-dir", type=Path, default=_default_cache_dir(), help="Dir containing gallery.faiss & gallery_meta.json.")
    parser.add_argument("--query-img-dir", type=Path, default=Path("/content/query_images"))
    parser.add_argument("--output-dir", type=Path, default=_default_eval_dir())
    parser.add_argument("--batch-size", type=int, default=INDEX_BATCH_SIZE)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--download-workers", type=int, default=48)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ensure_pinpoint_repo(args.pinpoint_dir)

    gt_df = pd.read_parquet(args.pinpoint_dir / "pinpoint_licensed.parquet")
    print(f"Loaded PinPoint ground truth: {len(gt_df):,} queries")

    # 1. Collect and download unique query images
    unique_query_sigs: set[str] = set()
    for s1, s2 in zip(gt_df["query_image_signature"], gt_df["query_image_signature2"]):
        if is_valid_sig(s1):
            unique_query_sigs.add(s1)
        if is_valid_sig(s2):
            unique_query_sigs.add(s2)

    print(f"Unique query images needed: {len(unique_query_sigs):,}")
    avail_query_sigs = download_signatures(
        signatures=sorted(unique_query_sigs),
        img_dir=args.query_img_dir,
        max_workers=args.download_workers,
    )
    print(f"Downloaded/verified query images: {len(avail_query_sigs):,}/{len(unique_query_sigs):,}")

    # 2. Load MMRet-large & batch-encode unique query images + all instructions
    reset_cuda_peak_vram()
    model = load_mmret_model(model_id=STAGE1_MODEL_ID, device=DEVICE, dtype=DTYPE)

    cuda_sync()
    t_enc0 = time.perf_counter()
    sig_to_img_feat = encode_unique_query_images(
        model=model,
        sigs=avail_query_sigs,
        img_dir=args.query_img_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    instructions = [str(x) for x in gt_df["instruction"].tolist()]
    txt_feats = encode_all_instructions(model=model, instructions=instructions, batch_size=args.text_batch_size)
    cuda_sync()
    enc_elapsed = time.perf_counter() - t_enc0
    print(f"Encoded {len(sig_to_img_feat):,} unique query images + {len(instructions):,} texts in {enc_elapsed:.2f}s (Peak VRAM: {get_peak_vram_mb():.1f} MB)")

    # 3. Compose query vectors matching MMRet-large's native encode_multimodal
    dim = txt_feats.shape[1]
    query_vecs = np.zeros((len(gt_df), dim), dtype=np.float32)
    valid_mask = np.ones(len(gt_df), dtype=bool)

    for i, (s1, s2) in enumerate(zip(gt_df["query_image_signature"], gt_df["query_image_signature2"])):
        imgs = []
        if is_valid_sig(s1) and s1 in sig_to_img_feat:
            imgs.append(sig_to_img_feat[s1])
        if is_valid_sig(s2) and s2 in sig_to_img_feat:
            imgs.append(sig_to_img_feat[s2])

        if not imgs:
            valid_mask[i] = False
            continue

        pooled_img = np.mean(imgs, axis=0)
        composed = pooled_img + txt_feats[i]
        norm = float(np.linalg.norm(composed))
        query_vecs[i] = composed / norm if norm > 1e-12 else composed

    num_missing_q = int((~valid_mask).sum())
    if num_missing_q > 0:
        print(f"Warning: {num_missing_q} queries missing query image(s) and will have empty results.")

    # 4. Load FAISS index & run single batched search for all queries
    index_path = args.cache_dir / "gallery.faiss"
    meta_path = args.cache_dir / "gallery_meta.json"
    print(f"Loading FAISS index from {index_path}...")
    index = faiss.read_index(str(index_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gallery_sigs = [Path(p).stem for p in meta["relative_paths"]]
    assert index.ntotal == len(gallery_sigs), "FAISS index size does not match gallery_meta.json"

    t_search0 = time.perf_counter()
    scores_all, indices_all = index.search(np.ascontiguousarray(query_vecs, dtype=np.float32), 50)
    search_elapsed = time.perf_counter() - t_search0
    print(f"FAISS batched search ({len(gt_df):,} queries x {index.ntotal:,} gallery, top-50) took {search_elapsed:.2f}s")

    # 5. Compute per-query metrics for K in {1, 5, 10, 25, 50}
    official_json: dict[str, dict[str, list[str]]] = {}
    per_query_rows: list[dict[str, Any]] = []

    for i, row in tqdm(gt_df.iterrows(), total=len(gt_df), desc="Computing metrics"):
        qid = normalize_qid(row["query_id"])
        if valid_mask[i]:
            ret_sigs = [gallery_sigs[idx] for idx in indices_all[i].tolist() if idx >= 0]
            ret_scores = [round(float(sc), 5) for idx, sc in zip(indices_all[i].tolist(), scores_all[i].tolist()) if idx >= 0]
        else:
            ret_sigs = []
            ret_scores = []

        official_json[qid] = {"retrieved_items": ret_sigs}

        pos = _to_str_list(row["positive_candidates"])
        neg = _to_str_list(row.get("negative_candidates", []))
        neg_set = set(neg)
        ret_no_neg = [s for s in ret_sigs if s not in neg_set]

        pq: dict[str, Any] = {
            "query_id": qid,
            "query_image_signature": str(row["query_image_signature"]),
            "query_image_signature2": "" if not is_valid_sig(row["query_image_signature2"]) else str(row["query_image_signature2"]),
            "instruction": str(row["instruction"]),
            "is_single": bool(row["is_single"]),
            "query_category": str(row["query_category"]),
            "query_type": str(row.get("query_type", "")),
            "num_positives": len(pos),
            "num_negatives": len(neg),
            "retrieved_items": ret_sigs,
            "retrieved_scores": ret_scores,
        }

        for k in EVAL_KS:
            p, r, ap = calc_metrics_at_k(ret_sigs, pos, k)
            _, _, ap_noneg = calc_metrics_at_k(ret_no_neg, pos, k)
            nr = calc_neg_recall_at_k(ret_sigs, neg, k)
            pq[f"precision@{k}"] = p
            pq[f"recall@{k}"] = r
            pq[f"ap@{k}"] = ap
            pq[f"ap@{k}_noNeg"] = ap_noneg
            pq[f"neg_recall@{k}"] = nr

        per_query_rows.append(pq)

    per_query_df = pd.DataFrame(per_query_rows)

    # 6. Aggregate summary metrics (ALL, SINGLE, MULTI, and per-category)
    summary_rows = [
        aggregate_split(per_query_df, "ALL"),
        aggregate_split(per_query_df[per_query_df["is_single"]], "SINGLE"),
        aggregate_split(per_query_df[~per_query_df["is_single"]], "MULTI"),
    ]
    category_rows = [
        aggregate_split(grp, str(cat))
        for cat, grp in per_query_df.groupby("query_category")
    ]
    category_rows.sort(key=lambda x: x["total_queries"], reverse=True)

    summary_df = pd.DataFrame(summary_rows)
    category_df = pd.DataFrame(category_rows)

    # 7. Save all artifacts to output_dir
    json_path = args.output_dir / "mmret_large_stage1_top50.json"
    summary_csv_path = args.output_dir / "metrics_summary.csv"
    category_csv_path = args.output_dir / "metrics_by_category.csv"
    summary_json_path = args.output_dir / "metrics_summary.json"
    per_query_path = args.output_dir / "per_query_eval.parquet"

    json_path.write_text(json.dumps(official_json), encoding="utf-8")
    summary_df.to_csv(summary_csv_path, index=False)
    category_df.to_csv(category_csv_path, index=False)
    per_query_df.to_parquet(per_query_path, index=False)

    summary_payload = {
        "model_id": STAGE1_MODEL_ID,
        "gallery_size": int(index.ntotal),
        "total_queries": int(len(per_query_df)),
        "eval_ks": list(EVAL_KS),
        "splits": summary_rows,
        "by_category": category_rows,
        "timing_sec": {
            "encode": round(enc_elapsed, 2),
            "faiss_search": round(search_elapsed, 2),
            "total": round(time.perf_counter() - t0_all, 2),
        },
        "peak_vram_mb": round(get_peak_vram_mb(), 2),
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # 8. Print report & compare with official GitHub metrics.csv
    print("\n=== Stage 1 (MMRet-large) PinPoint Metrics (K = 1, 5, 10, 25, 50) ===")
    display_cols = ["split", "total_queries"] + [f"mAP@{k}" for k in EVAL_KS] + [f"Recall@{k}" for k in EVAL_KS]
    print(summary_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    gh_metrics_path = args.pinpoint_dir / "metrics.csv"
    if gh_metrics_path.exists():
        gh_df = pd.read_csv(gh_metrics_path)
        gh_row = gh_df[gh_df["model"] == "bge_vl_clip_large_retrieval_results_licensed"]
        if len(gh_row) == 1:
            gh = gh_row.iloc[0]
            ours = summary_rows[0]
            print("\n=== Comparison vs GitHub metrics.csv (bge_vl_clip_large_retrieval_results_licensed) ===")
            for metric_ours, metric_gh in [
                ("mAP@1", "mAP@1"),
                ("mAP@5", "mAP@5"),
                ("mAP@10", "mAP@10"),
                ("mAP@50", "mAP@50"),
                ("Recall@1", "recall@1"),
                ("Recall@5", "recall@5"),
                ("Recall@10", "recall@10"),
                ("Recall@50", "recall@50"),
                ("Precision@10", "precision@10"),
                ("NegRecall@10", "NegRecall@10"),
                ("mAP@10_noNeg", "mAP@10_noNeg"),
            ]:
                if metric_gh in gh:
                    diff = ours[metric_ours] - float(gh[metric_gh])
                    print(f"  {metric_ours:<14s}: Ours={ours[metric_ours]:.4f} | GitHub={float(gh[metric_gh]):.4f} | Diff={diff:+.4f}")

    print(f"\nSaved all evaluation artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
