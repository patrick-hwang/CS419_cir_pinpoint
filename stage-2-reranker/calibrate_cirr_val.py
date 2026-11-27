"""Phase 2A (L4 GPU, ~0.20-0.25 CU): Zero-Leakage Model Shootout & Alpha Calibration on CIRR Val.

Evaluates BOTH sub-4B candidates strictly on CIRR Public Validation (zero PinPoint leakage):
1. Qwen/Qwen3-VL-Reranker-2B (~2.13B, Apache-2.0, dedicated multimodal cross-encoder)
2. Qwen/Qwen3-VL-2B-Instruct (~2.13B, Apache-2.0, PinPoint paper Eq. 3-4 yes/no logit)

Computes Stage 1 (MMRet-large) baseline scores on the same CIRR Val candidates, then grid-searches
the optimal calibrated fusion weight `alpha` in {0.50, ..., 1.00} on CIRR Val and saves
`calibration_report.json` to Google Drive for Phase 2B (`run_stage2_pinpoint.py`).
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from config import (
    COLAB_NVME_CIRR_DIR,
    RERANKER_INSTRUCT_ID,
    RERANKER_PRIMARY_ID,
    STAGE1_MODEL_ID,
    default_cirr_tar_path,
    default_stage2_work_dir,
)
from fuse_and_export import fuse_scores
from rerank_engine import MultimodalRerankerEngine, load_pil_rgb

ALPHA_GRID: tuple[float, ...] = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)


def load_or_fetch_cirr_val(tar_path: Path, dest_dir: Path, max_queries: int = 150) -> tuple[list[dict[str, Any]], Path, str]:
    """Load CIRR Val queries + images from tar if non-empty, else fetch cleanly from royokong/cirr_val + cirr_imgs."""
    meta_json = dest_dir / "cirr_val_mini.json"
    img_dir = dest_dir / "images"
    if tar_path.exists() and tar_path.stat().st_size > 100_000:
        if not meta_json.exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(dest_dir)
        payload = json.loads(meta_json.read_text(encoding="utf-8"))
        if payload.get("queries"):
            return payload["queries"][:max_queries], img_dir, str(payload.get("source", "tar"))

    # Fast public HuggingFace loader: royokong/cirr_val + royokong/cirr_imgs (val split = 2,297 images)
    from datasets import load_dataset
    from PIL import Image

    print("Fetching CIRR Public Val from royokong/cirr_val & royokong/cirr_imgs ...")
    val_q = load_dataset("royokong/cirr_val", split="val")
    needed_ids: set[str] = set()
    raw_queries: list[dict[str, Any]] = []
    for idx, ex in enumerate(val_q):
        if len(raw_queries) >= max_queries:
            break
        ref_id = str(ex["candidate_id"])
        tgt_id = str(ex["target_id"])
        grp = [str(x) for x in ex["group"] if str(x) != ref_id]
        if tgt_id not in grp:
            grp = [tgt_id] + grp
        needed_ids.add(ref_id)
        needed_ids.update(grp)
        raw_queries.append(
            {
                "query_id": f"cirr_{idx:05d}",
                "reference": ref_id,
                "instruction": str(ex["caption"]).strip(),
                "positive": tgt_id,
                "group": grp,
            }
        )

    img_dir.mkdir(parents=True, exist_ok=True)
    val_imgs = load_dataset("royokong/cirr_imgs", split="val")
    saved_ids: set[str] = set()
    for row in val_imgs:
        iid = str(row["id"])
        if iid not in needed_ids:
            continue
        out_p = img_dir / f"{iid}.jpg"
        if not out_p.exists():
            pil_img: Image.Image = row["img"].convert("RGB")
            w, h = pil_img.size
            if max(w, h) > 336:
                sc = 336.0 / max(w, h)
                pil_img = pil_img.resize((max(28, int(round(w * sc))), max(28, int(round(h * sc)))), Image.Resampling.BICUBIC)
            pil_img.save(out_p, format="JPEG", quality=85)
        saved_ids.add(iid)

    all_saved_pool = sorted(saved_ids)
    rng = np.random.default_rng(42)
    final_queries: list[dict[str, Any]] = []
    for q in raw_queries:
        if q["reference"] not in saved_ids or q["positive"] not in saved_ids:
            continue
        cands = [c for c in q["group"] if c in saved_ids]
        if q["positive"] not in cands:
            cands.insert(0, q["positive"])
        # Pad up to 20 candidates with deterministic val distractors (simulates Top-20 pool with hard negatives)
        used = set(cands) | {q["reference"]}
        extras = [x for x in rng.choice(all_saved_pool, size=min(40, len(all_saved_pool)), replace=False).tolist() if x not in used]
        cands = (cands + extras)[:20]
        final_queries.append(
            {
                "query_id": q["query_id"],
                "reference": q["reference"],
                "instruction": q["instruction"],
                "positive": q["positive"],
                "candidates": cands,
            }
        )

    meta_json.write_text(json.dumps({"source": "royokong/cirr_val+cirr_imgs", "queries": final_queries}, indent=2), encoding="utf-8")
    return final_queries, img_dir, "royokong/cirr_val+cirr_imgs"


def compute_stage1_cirr_scores(queries: list[dict[str, Any]], img_dir: Path) -> dict[str, list[float]]:
    """Score CIRR Val candidate lists using Stage 1 MMRet-large (exact same composition as Stage 1)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = CLIPModel.from_pretrained(STAGE1_MODEL_ID, dtype=dtype).to(device).eval()
    processor = CLIPProcessor.from_pretrained(STAGE1_MODEL_ID)

    unique_names = sorted(
        {q["reference"] for q in queries} | {c for q in queries for c in q["candidates"]}
    )
    img_feats: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for start in range(0, len(unique_names), 64):
            batch_names = unique_names[start : start + 64]
            pils = [load_pil_rgb(img_dir / f"{n}.jpg") for n in batch_names]
            inp = processor(images=pils, return_tensors="pt").to(device)
            out = model.get_image_features(pixel_values=inp["pixel_values"].to(dtype))
            feats = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out
            feats = feats.float().cpu().numpy()
            for name, vec in zip(batch_names, feats):
                img_feats[name] = vec

        texts = [q["instruction"] for q in queries]
        txt_inp = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        txt_out = model.get_text_features(**txt_inp)
        txt_feats = (txt_out.pooler_output if hasattr(txt_out, "pooler_output") and txt_out.pooler_output is not None else txt_out).float().cpu().numpy()

    s1_by_qid: dict[str, list[float]] = {}
    for i, q in enumerate(queries):
        q_vec = img_feats[q["reference"]] + txt_feats[i]
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-12)
        scores = []
        for c in q["candidates"]:
            c_vec = img_feats[c]
            c_vec = c_vec / max(float(np.linalg.norm(c_vec)), 1e-12)
            scores.append(float(np.dot(q_vec, c_vec)))
        s1_by_qid[q["query_id"]] = scores

    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return s1_by_qid


def eval_cirr_ranking(queries: list[dict[str, Any]], scores_by_qid: dict[str, list[float]]) -> dict[str, float]:
    r1_list, r3_list, r5_list, mrr_list = [], [], [], []
    for q in queries:
        cands = q["candidates"]
        sc = scores_by_qid[q["query_id"]]
        order = sorted(range(len(cands)), key=lambda i: (-sc[i], i))
        ranked = [cands[i] for i in order]
        pos = q["positive"]
        if pos in ranked:
            rank = ranked.index(pos) + 1
            r1_list.append(1.0 if rank <= 1 else 0.0)
            r3_list.append(1.0 if rank <= 3 else 0.0)
            r5_list.append(1.0 if rank <= 5 else 0.0)
            mrr_list.append(1.0 / rank)
        else:
            r1_list.append(0.0)
            r3_list.append(0.0)
            r5_list.append(0.0)
            mrr_list.append(0.0)
    return {
        "R@1": round(float(np.mean(r1_list)), 4),
        "R@3": round(float(np.mean(r3_list)), 4),
        "R@5": round(float(np.mean(r5_list)), 4),
        "MRR": round(float(np.mean(mrr_list)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2A: Shootout & alpha calibration on CIRR Val (0% PinPoint leakage).")
    parser.add_argument("--cirr-tar", type=Path, default=default_cirr_tar_path())
    parser.add_argument("--work-dir", type=Path, default=default_stage2_work_dir())
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "vllm", "hf"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-queries", type=int, default=150)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.work_dir / "calibration_report.json"

    queries, img_dir, source_name = load_or_fetch_cirr_val(
        args.cirr_tar, COLAB_NVME_CIRR_DIR, max_queries=args.max_queries
    )
    if not queries:
        print("Warning: No CIRR Val queries loaded; writing default recommended config (Reranker-2B, alpha=0.80).")
        default_report = {
            "status": "fallback_default",
            "best_model_id": RERANKER_PRIMARY_ID,
            "best_model_mode": "reranker",
            "best_alpha": 0.80,
        }
        report_path.write_text(json.dumps(default_report, indent=2), encoding="utf-8")
        return

    print(f"Loaded {len(queries)} CIRR Val queries (source={source_name}) for zero-leakage calibration.")

    # 1. Stage 1 baseline on CIRR Val
    s1_scores = compute_stage1_cirr_scores(queries, img_dir)
    s1_metrics = eval_cirr_ranking(queries, s1_scores)
    print(f"[CIRR Val] Stage 1 MMRet-large baseline: {s1_metrics}")

    # 2. Shootout: Qwen3-VL-Reranker-2B vs Qwen3-VL-2B-Instruct
    candidates_to_test = [
        (RERANKER_PRIMARY_ID, "reranker"),
        (RERANKER_INSTRUCT_ID, "instruct"),
    ]
    results: list[dict[str, Any]] = []

    for model_id, mode in candidates_to_test:
        tm0 = time.perf_counter()
        print(f"\n--- Benchmarking {model_id} (mode={mode}) on {len(queries)} CIRR Val queries ---")
        engine = MultimodalRerankerEngine(
            model_id=model_id,
            model_mode=mode,
            backend=args.backend,
            batch_size=args.batch_size,
        )
        raw_logits_by_qid: dict[str, list[float]] = {}
        raw_probs_by_qid: dict[str, list[float]] = {}
        for q in tqdm(queries, desc=f"CIRR Val ({Path(model_id).name})", unit="q"):
            q_img = load_pil_rgb(img_dir / f"{q['reference']}.jpg")
            c_imgs = [load_pil_rgb(img_dir / f"{c}.jpg") for c in q["candidates"]]
            logits, probs = engine.score_candidates([q_img], q["instruction"], c_imgs)
            raw_logits_by_qid[q["query_id"]] = logits
            raw_probs_by_qid[q["query_id"]] = probs

        pure_metrics = eval_cirr_ranking(queries, raw_probs_by_qid)
        alpha_curve: list[dict[str, Any]] = []
        best_a = 1.0
        best_mrr = -1.0
        for a in ALPHA_GRID:
            fused_by_qid = {
                q["query_id"]: fuse_scores(s1_scores[q["query_id"]], raw_logits_by_qid[q["query_id"]], alpha=a)
                for q in queries
            }
            m = eval_cirr_ranking(queries, fused_by_qid)
            alpha_curve.append({"alpha": a, **m})
            if m["MRR"] > best_mrr:
                best_mrr = m["MRR"]
                best_a = a

        elapsed = round(time.perf_counter() - tm0, 2)
        entry = {
            "model_id": model_id,
            "model_mode": mode,
            "backend": engine.active_backend,
            "param_report": engine.param_report,
            "pure_metrics": pure_metrics,
            "best_alpha": best_a,
            "best_fused_metrics": next(x for x in alpha_curve if x["alpha"] == best_a),
            "alpha_curve": alpha_curve,
            "elapsed_sec": elapsed,
        }
        results.append(entry)
        print(f"  Pure: {pure_metrics} | Best Fused (alpha={best_a}): {entry['best_fused_metrics']} | Time: {elapsed}s")
        engine.close()

    # Pick winner by highest fused MRR (tie-break by Pure MRR)
    winner = max(results, key=lambda r: (r["best_fused_metrics"]["MRR"], r["pure_metrics"]["MRR"]))
    report = {
        "status": "calibrated",
        "cirr_source": source_name,
        "num_queries": len(queries),
        "stage1_cirr_metrics": s1_metrics,
        "best_model_id": winner["model_id"],
        "best_model_mode": winner["model_mode"],
        "best_alpha": winner["best_alpha"],
        "candidates": results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWinner on CIRR Val: {winner['model_id']} (mode={winner['model_mode']}, alpha={winner['best_alpha']})")
    print(f"Saved calibration report -> {report_path}")


if __name__ == "__main__":
    main()
