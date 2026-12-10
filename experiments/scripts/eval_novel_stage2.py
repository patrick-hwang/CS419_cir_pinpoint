"""Evaluate a frozen CIRR-selected H3/H4 blend on PinPoint.

The caller must select ``alpha``, ``prior``, and ``h4_alpha`` on CIRR Val before running this
script. PinPoint labels are read only to calculate evaluation metrics; this script does not
search parameters or choose a best configuration.

For each candidate, this script rebuilds a unified signal on the full pool:

    base  : score from the CIRR-configured H4 run
    novel : h4_alpha * z(stage2) - prior (no stage-1 score exists for them)

Both groups are percentile-ranked and blended with the Qwen3-VL-2B-Instruct percentile rank.

Usage:
    python experiments/scripts/eval_novel_stage2.py --novel-scores experiments/_h3_ckpt/novel_stage2_logits.json --alpha <cirr_blend_alpha> --prior <cirr_novel_prior> --h4-alpha <cirr_h4_alpha> --parameter-source "CIRR Val grid search" --out experiments/exp_h3_proxy/novel_blend.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from eval_utils import normalize_qid  # noqa: E402
from ranking_utils import _load_top50, _rank_pct, _zscore  # noqa: E402

def _ap_at_k(order: list[int], rel: np.ndarray, num_rel: int, k: int) -> float:
    if num_rel == 0:
        return 0.0
    top = order[:k]
    mask = rel[top].astype(bool)
    if not mask.any():
        return 0.0
    hits = np.cumsum(mask)
    return float((hits[mask] / np.arange(1, len(top) + 1)[mask]).sum() / min(num_rel, k))


def _recall_at_k(order: list[int], rel: np.ndarray, num_rel: int, k: int) -> float:
    if num_rel == 0:
        return 0.0
    return float(rel[order[:k]].sum() / num_rel)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h3", type=Path, default=REPO / "experiments/exp_h3_proxy/n50/top50.json")
    ap.add_argument("--h4", type=Path, default=REPO / "experiments/exp_h4_cirr_tuned/top50.json")
    ap.add_argument("--raw-stage2", type=Path,
                    default=REPO / "stage-2-reranker/eval_results/raw_stage2_top50.parquet")
    ap.add_argument("--novel-scores", type=Path,
                    default=REPO / "experiments/_h3_ckpt/novel_stage2_logits.json")
    ap.add_argument("--gt", type=Path, default=REPO / "web-ui/data/pinpoint_licensed.parquet")
    ap.add_argument("--out", type=Path, default=REPO / "experiments/exp_h3_proxy/novel_blend.json")
    ap.add_argument("--alpha", type=float, required=True, help="blend alpha selected on CIRR Val")
    ap.add_argument("--prior", type=float, required=True, help="novel prior selected on CIRR Val")
    ap.add_argument("--h4-alpha", type=float, required=True, help="H4 alpha selected on CIRR Val")
    ap.add_argument("--parameter-source", required=True, help="CIRR Val selection protocol/provenance")
    ap.add_argument("--cv-folds", type=int, default=5)
    args = ap.parse_args()
    if args.cv_folds < 2:
        ap.error("--cv-folds must be at least 2")

    h3 = _load_top50(args.h3)
    h4 = _load_top50(args.h4)

    raw = pd.read_parquet(args.raw_stage2)
    base_s2: dict[str, dict[str, float]] = {}
    for rec in raw.to_dict("records"):
        qid = normalize_qid(rec["query_id"])
        base_s2[qid] = {
            str(s): float(v)
            for s, v in zip(rec["retrieved_items"], rec["stage2_logits"])
        }

    novel = json.loads(args.novel_scores.read_text(encoding="utf-8"))
    novel = {normalize_qid(q): {str(s): float(v) for s, v in d.items()} for q, d in novel.items()}

    gt = pd.read_parquet(args.gt)
    gt_by = {
        normalize_qid(r["query_id"]): (
            set(str(x) for x in r["positive_candidates"].tolist()),
            len(r["positive_candidates"]),
        )
        for r in gt.to_dict("records")
    }

    # Build per-query evaluation bundles (only queries whose novel pairs are all scored).
    bundles = []
    skipped = 0
    for qid, qmap in h3.items():
        items = list(qmap)
        if qid not in gt_by:
            skipped += 1
            continue
        pos, nrel = gt_by[qid]
        rel = np.array([s in pos for s in items])

        qwen = np.array([qmap[s] for s in items], dtype=np.float64)
        q_pct = _rank_pct(qwen, items)

        s2 = np.full(len(items), np.nan, dtype=np.float64)
        for i, s in enumerate(items):
            if s in base_s2.get(qid, {}):
                s2[i] = base_s2[qid][s]
            elif s in novel.get(qid, {}):
                s2[i] = novel[qid][s]
        missing = np.isnan(s2)
        if missing.any():
            skipped += 1
            continue
        z2 = _zscore(s2)

        h4plus = np.full(len(items), np.nan, dtype=np.float64)
        for i, s in enumerate(items):
            if s in h4.get(qid, {}):
                h4plus[i] = h4[qid][s]
            else:
                h4plus[i] = args.h4_alpha * z2[i]  # prior applied later
        novel_mask = np.array([s not in h4.get(qid, {}) for s in items])
        bundles.append((qid, items, q_pct, h4plus, novel_mask, rel, nrel))

    n_total = len(h3)
    n_eval = len(bundles)
    print(f"evaluated {n_eval:,}/{n_total:,} queries ({skipped:,} skipped: missing scores/gt)", flush=True)

    def run(alpha: float, prior: float, eval_bundles=bundles):
        map1, map10, map50, r50, nov10 = [], [], [], [], []
        for _, items, q_pct, h4plus, novel_mask, rel, nrel in eval_bundles:
            h = h4plus.copy()
            h[novel_mask] -= prior
            h_pct = _rank_pct(h, items)
            final = alpha * q_pct + (1.0 - alpha) * h_pct
            order = list(np.argsort(-final, kind="stable"))
            map1.append(_ap_at_k(order, rel, nrel, 1))
            map10.append(_ap_at_k(order, rel, nrel, 10))
            map50.append(_ap_at_k(order, rel, nrel, 50))
            r50.append(_recall_at_k(order, rel, nrel, 50))
            nov10.append(int(novel_mask[order[:10]].sum()))
        return (
            float(np.mean(map1)), float(np.mean(map10)), float(np.mean(map50)),
            float(np.mean(r50)), float(np.mean(nov10)),
        )

    metrics = dict(zip(("map1", "map10", "map50", "r50", "novel_in_top10"), run(args.alpha, args.prior)))
    print("\n=== PinPoint metrics for frozen CIRR-selected config ===")
    print(json.dumps(metrics, indent=2))

    # Descriptive CV at frozen parameters; it does not select parameters.
    rng = np.random.default_rng(42)
    idx = rng.permutation(n_eval)
    folds = np.array_split(idx, args.cv_folds)
    cv = []
    for f in folds:
        sub = [bundles[i] for i in f]
        fold_metrics = run(args.alpha, args.prior, sub)
        cv.append((fold_metrics[1], fold_metrics[3]))
    cv_m = np.array(cv)
    print(f"\n=== {args.cv_folds}-fold descriptive CV (parameters frozen) ===")
    print(f"mAP@10 = {cv_m[:,0].mean():.4f} +/- {cv_m[:,0].std():.4f}")
    print(f"R@50   = {cv_m[:,1].mean():.4f} +/- {cv_m[:,1].std():.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_eval": n_eval,
        "n_total": n_total,
        "evaluation_dataset": "PinPoint; labels used only for post-selection evaluation",
        "parameter_selection_protocol": args.parameter_source,
        "params": {"blend_alpha": args.alpha, "novel_prior": args.prior, "h4_alpha": args.h4_alpha},
        "metrics": metrics,
        "cv": {"folds": cv, "map10_mean": float(cv_m[:, 0].mean()),
               "map10_std": float(cv_m[:, 0].std()),
               "r50_mean": float(cv_m[:, 1].mean()), "r50_std": float(cv_m[:, 1].std())},
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
