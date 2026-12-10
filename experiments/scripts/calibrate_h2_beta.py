"""H2 beta calibration on CIRR Public Val (zero PinPoint leakage).

Sweeps ``beta`` for ``S_new = S_relevance - beta * P_violate`` where **both** scores come from the
same Qwen3-VL-Reranker-2B (2.13B) engine that H2 uses on PinPoint:

1. relevance pass  -> default `CIR_RERANKER_TASK_INSTRUCT` (identical to Stage 2 prompts)
2. violation pass  -> `VIOLATION_INSTRUCT` (``P(yes) == P_violate``)

Hard negatives are synthesised by inserting a verbatim copy of the CIRR reference image into the
candidate pool: a candidate that applies none of the requested edit must be rejected. This mirrors
PinPoint's dominant failure mode (reference-copy hard negatives) without ever reading PinPoint
labels, so the constraint "no hyper-parameter tuning on `pinpoint_licensed`" is respected.

Output: ``calibration_h2_beta.json`` with the full grid and the best beta (consumed by
``run_h2_hardneg.py --beta auto``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DEFAULT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_DEFAULT / "stage-2-reranker"))

from calibrate_cirr_val import load_or_fetch_cirr_val  # noqa: E402
from prompt_builder import VIOLATION_INSTRUCT  # noqa: E402
from rerank_engine import MultimodalRerankerEngine, get_peak_vram_mb  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
COMBINED_PARAMS = 427_616_513 + 2_128_000_000
IS_COLAB = Path("/content").exists()
BETA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def _load_pil(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return None


def _ap_at_10(ranked: list[str], positive: str, k: int = 10) -> float:
    for i, sig in enumerate(ranked[:k]):
        if sig == positive:
            return 1.0 / (i + 1)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate H2 beta on CIRR Public Val.")
    parser.add_argument("--cirr-tar", type=Path, default=None)
    parser.add_argument("--cirr-dir", type=Path, default=Path("/content/cirr_val_mini") if IS_COLAB else REPO_DEFAULT / "stage-2-reranker" / "cache" / "cirr_val_mini")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/drive/MyDrive/cir_pinpoint/exp_h2_calib"))
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--queries-per-batch", type=int, default=8)
    parser.add_argument("--betas", type=str, default=",".join(str(b) for b in BETA_GRID))
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cirr_tar = args.cirr_tar or (REPO_DEFAULT / "stage-2-reranker" / "cache" / "cirr_val_mini_336.tar")
    queries, img_dir, source = load_or_fetch_cirr_val(cirr_tar, args.cirr_dir, max_queries=args.max_queries)
    print(f"CIRR Val ({source}): {len(queries)} queries from {img_dir}")

    # Insert a verbatim reference copy as the synthetic hard negative (rank ~4, i.e. inside Top-10)
    prepared: list[dict[str, Any]] = []
    for q in queries:
        cands = [c for c in q["candidates"] if c != q["reference"]]
        insert_at = min(3, len(cands))
        cands = cands[:insert_at] + [q["reference"]] + cands[insert_at:]
        prepared.append(
            {
                "qid": q["query_id"],
                "reference": q["reference"],
                "instruction": q["instruction"],
                "positive": q["positive"],
                "candidates": cands,
            }
        )

    engine = MultimodalRerankerEngine(
        model_id=MODEL_ID,
        model_mode="reranker",
        backend=args.backend,
        batch_size=args.batch_size,
    )
    param_report = engine.param_report

    rel_scores: dict[str, dict[str, float]] = {}
    vio_scores: dict[str, dict[str, float]] = {}
    scored = 0
    pairs = 0

    for pass_name, override in (("relevance", None), ("violation", VIOLATION_INSTRUCT)):
        engine.instruct_override = override
        target = rel_scores if override is None else vio_scores
        t_pass = time.perf_counter()
        for start in range(0, len(prepared), args.queries_per_batch):
            chunk = prepared[start : start + args.queries_per_batch]
            with ThreadPoolExecutor(max_workers=8) as loader:
                bundles, meta = [], []
                for q in chunk:
                    ref_img = loader.submit(_load_pil, img_dir / f"{q['reference']}.jpg")
                    cand_futs = [loader.submit(_load_pil, img_dir / f"{c}.jpg") for c in q["candidates"]]
                    q_img = ref_img.result()
                    c_imgs = [f.result() for f in cand_futs]
                    if q_img is None:
                        continue
                    bundles.append(([q_img], q["instruction"], c_imgs))
                    meta.append(q)
            if not bundles:
                continue
            results = engine.score_queries_superbatch(bundles)
            for q, (_, probs) in zip(meta, results):
                target[q["qid"]] = {sig: float(p) for sig, p in zip(q["candidates"], probs)}
                scored += 1
                pairs += len(q["candidates"])
        print(f"[{pass_name}] {pairs:,} pairs in {time.perf_counter() - t_pass:.1f}s")

    peak_vram_mb = get_peak_vram_mb()
    engine.close()

    betas = [float(b) for b in args.betas.split(",") if b.strip()]
    grid: list[dict[str, Any]] = []
    for beta in betas:
        aps: list[float] = []
        refcopy_in_top10 = 0
        for q in prepared:
            rel = rel_scores.get(q["qid"], {})
            vio = vio_scores.get(q["qid"], {})
            if not rel:
                continue
            ranked = sorted(
                q["candidates"],
                key=lambda sig: -(rel.get(sig, 0.0) - beta * vio.get(sig, 0.0)),
            )
            aps.append(_ap_at_10(ranked, q["positive"]))
            if q["reference"] in ranked[:10]:
                refcopy_in_top10 += 1
        grid.append(
            {
                "beta": beta,
                "mAP@10": round(float(np.mean(aps)) if aps else 0.0, 4),
                "queries": len(aps),
                "refcopy_in_top10_pct": round(100.0 * refcopy_in_top10 / max(1, len(aps)), 2),
            }
        )

    best = sorted(grid, key=lambda r: (-r["mAP@10"], r["refcopy_in_top10_pct"], r["beta"]))[0]
    payload = {
        "eval_set": source,
        "queries": len(prepared),
        "pairs_scored": pairs,
        "best_beta": best["beta"],
        "grid": grid,
        "param_audit": param_report,
        "combined_billions": round(COMBINED_PARAMS / 1e9, 4),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "note": "CIRR Public Val with a verbatim reference-copy inserted as the synthetic hard negative.",
    }
    out_path = args.out_dir / "calibration_h2_beta.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.out_dir != Path("."):
        local_dir = REPO_DEFAULT / "experiments" / "exp_h2_calib"
        local_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, local_dir / "calibration_h2_beta.json")
    if hasattr(os, "sync"):
        os.sync()

    print(json.dumps({"best_beta": best["beta"], "grid": grid}, indent=2))
    print(f"Calibration written to {out_path}")


if __name__ == "__main__":
    main()
