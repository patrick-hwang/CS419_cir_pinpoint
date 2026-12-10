"""Direction 2 (L4 24GB): Hard-Negative Constraint-Verification Pass on Top-K candidates.

Runs on **all 7,635 PinPoint queries by default** (`--scope all`), because the CodaBench input only
contains reference image(s) + instruction text: the `Swap` / `Negation` label is annotation-only
and is NOT available at inference time. `--scope routed` optionally applies a label-free router
(second reference image present, or negation wording in the instruction); category labels are never
used to select queries.

Per query (Top-K, default 15):
    bundle   = (query images, instruction, candidate images)
    engine   = Qwen3-VL-Reranker-2B with `instruct_override=VIOLATION_INSTRUCT`
    p_violate = P("yes")  for  "does this candidate VIOLATE the instruction?"
    S_new     = S_stage2 - beta * p_violate, re-sorted over the whole Top-50.

Fixes vs. the first draft:
1. `p_violate` is keyed by (query_id, candidate signature) instead of a positional index; the draft
   applied Stage-1-order penalties to a Stage-2-score-sorted list (silently misaligned).
2. Scoring goes through `MultimodalRerankerEngine.score_queries_superbatch` (vLLM pooling + prefix
   cache) with the Stage 2 prompt format, instead of a hand-rolled HF forward loop without the
   Qwen3 empty-think block.
3. `stage2_images_336.tar` already holds exactly the signatures this pass needs (1,237 query
   images + 56,533 Stage-1 candidates = 56,608, i.e. 100% of the unique images behind every Top-50),
   so no CDN work is required; a file that fails to extract is re-fetched and resized on demand.
4. `--beta auto` reads the CIRR-calibrated value from `calibrate_h2_beta.py` (never tuned on
   PinPoint labels); peak VRAM + the 4B parameter audit are captured before `engine.close()`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import snapshot_download
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DEFAULT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_DEFAULT / "stage-2-reranker"))

from colab_assets import ensure_images, resolve_img  # noqa: E402
from eval_utils import _to_list, export_pinpoint_results, normalize_qid  # noqa: E402
from prompt_builder import VIOLATION_INSTRUCT  # noqa: E402
from rerank_engine import MultimodalRerankerEngine, get_peak_vram_mb  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
COMBINED_PARAMS = 427_616_513 + 2_128_000_000
IS_COLAB = Path("/content").exists()
DEFAULT_BETA = 1.5

# Input-visible routing only (CodaBench gives no `query_category`): multi-image is derived from the
# number of reference images, negation from the instruction wording.
NEGATION_HINTS: tuple[str, ...] = (
    "without", " with no ", " not ", " never ", " no longer ", "remove", "removing",
    "exclude", "excluding", "avoid", "delete", "instead of", "drop the",
)


def is_routed_hard(row: dict[str, Any]) -> bool:
    """True for queries a label-free router would send to the hard-query path."""
    if not bool(row.get("is_single", True)):
        return True
    text = f" {str(row.get('instruction') or '').lower()} "
    return any(hint in text for hint in NEGATION_HINTS)


def _load_pil(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return None


def ensure_assets(repo_dir: Path, img_dir: Path) -> Path:
    """Make sure `stage2_images_336.tar` is on disk and extracted to local NVMe."""
    tar_path = repo_dir / "stage-2-reranker" / "cache" / "stage2_images_336.tar"
    if not tar_path.exists():
        print("Downloading stage2_images_336.tar from hdhphat2421/cs419-pinpoint ...")
        snapshot_download("hdhphat2421/cs419-pinpoint", repo_type="dataset", local_dir=str(repo_dir))

    marker = img_dir / ".unpacked_ok"
    if marker.exists():
        print(f"Image cache ready: {img_dir}")
        return tar_path

    img_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {tar_path} -> {img_dir} ...")
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(img_dir)
    marker.write_text("ok", encoding="utf-8")
    return tar_path


def resolve_beta(requested: str, calib_candidates: list[Path]) -> tuple[float, str]:
    if requested != "auto":
        return float(requested), "cli"
    for path in calib_candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            beta = float(payload.get("best_beta", DEFAULT_BETA))
            print(f"Using CIRR-calibrated beta={beta:.2f} from {path}")
            return beta, str(path)
    print(f"[warn] No CIRR calibration file found; falling back to beta={DEFAULT_BETA}.")
    return DEFAULT_BETA, "default"


def main() -> None:
    parser = argparse.ArgumentParser(description="H2: hard-negative constraint verification on Top-K.")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/CS419_cir_pinpoint") if IS_COLAB else REPO_DEFAULT)
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/cir_pinpoint/exp_h2_hardneg"))
    parser.add_argument("--img-dir", type=Path, default=Path("/content/stage2_imgs") if IS_COLAB else REPO_DEFAULT / "stage-2-reranker" / "cache" / "stage2_imgs")
    parser.add_argument("--top-k-verify", type=int, default=15)
    parser.add_argument("--beta", type=str, default="auto", help="'auto' (CIRR-calibrated) or a float")
    parser.add_argument("--calib-file", type=Path, default=None)
    parser.add_argument(
        "--scope",
        choices=["all", "routed"],
        default="all",
        help="'all' = every query, 'routed' = label-free hard-query router",
    )
    parser.add_argument("--max-queries", type=int, default=None, help="Optional cap for smoke tests")
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16, help="HF fallback batch size")
    parser.add_argument("--queries-per-batch", type=int, default=32, help="Queries per vLLM super-batch")
    parser.add_argument("--no-download", action="store_true", help="Do not fetch candidates missing from the tar")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.drive_dir.mkdir(parents=True, exist_ok=True)
    ensure_assets(args.repo_dir, args.img_dir)

    raw_df = pd.read_parquet(args.repo_dir / "stage-2-reranker" / "eval_results" / "raw_stage2_top50.parquet")
    gt_df = pd.read_parquet(args.repo_dir / "web-ui" / "data" / "pinpoint_licensed.parquet")
    raw_by_qid = {normalize_qid(r["query_id"]): r for r in raw_df.to_dict(orient="records")}

    gt_rows = gt_df.to_dict(orient="records")
    rows = gt_rows
    if args.scope == "routed":
        rows = [r for r in rows if is_routed_hard(r)]
    rows.sort(
        key=lambda r: (
            str(r.get("query_image_signature") or ""),
            str(r.get("query_image_signature2") or ""),
            normalize_qid(r["query_id"]),
        )
    )
    if args.max_queries is not None:
        rows = rows[: args.max_queries]
    print(f"Scope={args.scope}: verifying Top-{args.top_k_verify} of {len(rows):,} queries "
          f"({len(rows) * args.top_k_verify:,} pairs).")

    # 1. Build the scoring plan (candidate signatures stay in Stage-1 order for reference)
    plan: list[dict[str, Any]] = []
    needed_sigs: set[str] = set()
    for r in rows:
        qid = normalize_qid(r["query_id"])
        rec = raw_by_qid.get(qid)
        if rec is None:
            continue
        cand_sigs = [str(x) for x in _to_list(rec["retrieved_items"])][: args.top_k_verify]
        q1_sig = str(r.get("query_image_signature") or "")
        q2_sig = str(r.get("query_image_signature2") or "")
        plan.append(
            {
                "qid": qid,
                "q1_sig": q1_sig,
                "q2_sig": q2_sig,
                "instruction": str(r["instruction"]),
                "cand_sigs": cand_sigs,
            }
        )
        needed_sigs.add(q1_sig)
        needed_sigs.add(q2_sig)
        needed_sigs.update(cand_sigs)

    coverage = ensure_images(
        needed_sigs,
        args.img_dir,
        max_workers=args.workers,
        download=not args.no_download,
    )
    print(f"Image coverage: {coverage['coverage_pct']}% ({coverage['missing']} missing of "
          f"{coverage['requested_unique']:,}, downloaded {coverage['downloaded']:,}).")

    for item in plan:
        item["q1_path"] = resolve_img(item["q1_sig"], args.img_dir)
        item["q2_path"] = resolve_img(item["q2_sig"], args.img_dir)
        item["cand_paths"] = [resolve_img(s, args.img_dir) for s in item["cand_sigs"]]

    beta, beta_source = resolve_beta(
        args.beta,
        [p for p in [args.calib_file, args.drive_dir / "calibration_h2_beta.json",
                     args.repo_dir / "experiments" / "exp_h2_calib" / "calibration_h2_beta.json"] if p],
    )

    # 2. Score P_violate with the vLLM prefix-cached engine
    ckpt_path = Path("/content/_h2_p_violate.json") if IS_COLAB else args.drive_dir / "p_violate_cache.json"
    p_violate_map: dict[str, dict[str, float]] = {}
    if ckpt_path.exists():
        p_violate_map = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"Resuming from checkpoint with {len(p_violate_map):,} queries already scored.")

    pending = [item for item in plan if item["qid"] not in p_violate_map]
    engine: MultimodalRerankerEngine | None = None
    param_report: dict[str, Any] = {}
    backend_used = "cached"
    scoring_sec = 0.0
    pairs_scored = 0

    if pending:
        engine = MultimodalRerankerEngine(
            model_id=MODEL_ID,
            model_mode="reranker",
            backend=args.backend,
            batch_size=args.batch_size,
            instruct_override=VIOLATION_INSTRUCT,
        )
        param_report = engine.param_report
        backend_used = engine.active_backend

        for start in tqdm(range(0, len(pending), args.queries_per_batch), desc="Verifying violation"):
            chunk = pending[start : start + args.queries_per_batch]
            with ThreadPoolExecutor(max_workers=8) as loader:
                q_futs = [(loader.submit(_load_pil, it["q1_path"]), loader.submit(_load_pil, it["q2_path"])) for it in chunk]
                c_futs = [[loader.submit(_load_pil, p) for p in it["cand_paths"]] for it in chunk]
                bundles = []
                bundle_meta = []
                for it, (f1, f2), cand_futs in zip(chunk, q_futs, c_futs):
                    q_imgs = [im for im in (f1.result(), f2.result()) if im is not None]
                    if not q_imgs:
                        p_violate_map[it["qid"]] = {}
                        continue
                    bundles.append((q_imgs, it["instruction"], [f.result() for f in cand_futs]))
                    bundle_meta.append(it)

            if not bundles:
                continue
            t_inf = time.perf_counter()
            results = engine.score_queries_superbatch(bundles)
            scoring_sec += time.perf_counter() - t_inf
            for it, (_, probs) in zip(bundle_meta, results):
                p_violate_map[it["qid"]] = {sig: float(p) for sig, p in zip(it["cand_sigs"], probs)}
                pairs_scored += len(it["cand_sigs"])

            ckpt_path.write_text(json.dumps(p_violate_map), encoding="utf-8")

    peak_vram_mb = get_peak_vram_mb() if engine is not None else 0.0
    if engine is not None:
        engine.close()

    # 3. Apply S_new = S_stage2 - beta * P_violate (aligned by signature) and re-sort the Top-50
    predictions: dict[str, dict[str, Any]] = {}
    impact_rows: list[dict[str, Any]] = []
    for g in gt_rows:
        qid = normalize_qid(g["query_id"])
        rec = raw_by_qid.get(qid)
        if rec is None:
            predictions[qid] = {"retrieved_items": [], "scores": []}
            continue

        sigs = [str(x) for x in _to_list(rec["retrieved_items"])]
        s2_probs = [float(x) for x in _to_list(rec["stage2_probs"])]
        n = min(len(sigs), len(s2_probs))
        sigs, s2_probs = sigs[:n], s2_probs[:n]
        before_order = sorted(range(n), key=lambda i: (-s2_probs[i], i))

        pv = p_violate_map.get(qid, {})
        scored = [(sigs[i], s2_probs[i] - beta * float(pv.get(sigs[i], 0.0))) for i in range(n)]

        # Penalise only the Top-K by Stage 2 score, then let the whole list re-order by the new score.
        top_idx = set(before_order[: args.top_k_verify])
        final = [
            (sig, s2_probs[i] - beta * float(pv.get(sig, 0.0))) if i in top_idx else (sig, s2_probs[i])
            for i, (sig, _) in enumerate(scored)
        ]
        final.sort(key=lambda x: (-x[1], x[0]))
        predictions[qid] = {
            "retrieved_items": [s for s, _ in final],
            "scores": [round(s, 6) for _, s in final],
        }

        if qid in p_violate_map and pv:
            neg_set = {str(x) for x in _to_list(g.get("negative_candidates", []))}
            pos_set = {str(x) for x in _to_list(g.get("positive_candidates", []))}
            before_sigs = [sigs[i] for i in before_order][:10]
            after_sigs = [s for s, _ in final][:10]
            impact_rows.append(
                {
                    "query_id": qid,
                    "query_category": str(g.get("query_category") or ""),
                    "neg_before": sum(1 for s in before_sigs if s in neg_set),
                    "neg_after": sum(1 for s in after_sigs if s in neg_set),
                    "pos_before": sum(1 for s in before_sigs if s in pos_set),
                    "pos_after": sum(1 for s in after_sigs if s in pos_set),
                    "mean_p_violate_neg": (
                        sum(v for s, v in pv.items() if s in neg_set) / max(1, sum(1 for s in pv if s in neg_set))
                    ),
                    "mean_p_violate_pos": (
                        sum(v for s, v in pv.items() if s in pos_set) / max(1, sum(1 for s in pv if s in pos_set))
                    ),
                }
            )

    # 4. Diagnostics + export
    exp_dir = args.repo_dir / "experiments" / "exp_h2_hardneg"
    webui_models = args.repo_dir / "web-ui" / "data" / "models"

    impact_df = pd.DataFrame(impact_rows)
    impact = {
        "scope": args.scope,
        "beta": beta,
        "beta_source": beta_source,
        "top_k_verify": args.top_k_verify,
        "queries_verified": len(p_violate_map),
        "pairs_requested": len(plan) * args.top_k_verify,
        "pairs_scored": pairs_scored,
        "image_coverage": coverage,
        "negatives_in_top10_before": int(impact_df["neg_before"].sum()) if len(impact_df) else 0,
        "negatives_in_top10_after": int(impact_df["neg_after"].sum()) if len(impact_df) else 0,
        "positives_in_top10_before": int(impact_df["pos_before"].sum()) if len(impact_df) else 0,
        "positives_in_top10_after": int(impact_df["pos_after"].sum()) if len(impact_df) else 0,
        "queries_with_reordered_top10": int((impact_df["neg_before"] != impact_df["neg_after"]).sum()) if len(impact_df) else 0,
        "mean_p_violate_on_negatives": round(float(impact_df["mean_p_violate_neg"].mean()), 4) if len(impact_df) else 0.0,
        "mean_p_violate_on_positives": round(float(impact_df["mean_p_violate_pos"].mean()), 4) if len(impact_df) else 0.0,
        "param_audit": param_report,
        "backend": backend_used,
        "scoring_sec": round(scoring_sec, 1),
        "pairs_per_sec": round(pairs_scored / scoring_sec, 1) if scoring_sec > 0 else 0.0,
        "wall_sec": round(time.perf_counter() - t_start, 1),
    }

    export_pinpoint_results(
        predictions=predictions,
        gt_df=gt_df,
        out_dir=exp_dir,
        model_id="exp_h2_hardneg",
        display_name=f"H2: Hard-Neg Verification Top-{args.top_k_verify} ({args.scope}, b={beta:g})",
        combined_params=COMBINED_PARAMS,
        peak_vram_mb=peak_vram_mb,
        avg_latency_ms_per_query=(scoring_sec * 1000.0) / max(1, len(p_violate_map)),
        gpu_name="Unknown",
        extra_meta={"hardneg_impact": impact},
        webui_models_dir=webui_models,
    )

    if impact_rows:
        impact_df.to_parquet(exp_dir / "per_query_impact.parquet", index=False)
    (exp_dir / "hardneg_impact.json").write_text(json.dumps(impact, indent=2), encoding="utf-8")
    flat_rows = [
        {"query_id": qid, "signature": sig, "p_violate": p}
        for qid, sig_map in p_violate_map.items()
        for sig, p in sig_map.items()
    ]
    if flat_rows:
        pd.DataFrame(flat_rows).to_parquet(exp_dir / "p_violate.parquet", index=False)

    shutil.copytree(exp_dir, args.drive_dir / "exp_h2_hardneg", dirs_exist_ok=True)
    if hasattr(os, "sync"):
        os.sync()
    print(json.dumps({k: impact[k] for k in ("queries_verified", "pairs_scored", "pairs_per_sec", "negatives_in_top10_before", "negatives_in_top10_after")}, indent=2))
    print("Direction 2 (Hard-Negative Verification) completed!")


if __name__ == "__main__":
    main()
