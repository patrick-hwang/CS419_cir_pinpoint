"""Zero-GPU Post-Processing, Score Fusion, Evaluation & GitHub Comparison for Stage 2.

Takes `raw_stage2_top50.parquet` (containing Stage 1 cosine scores + Stage 2 raw logits/probs)
and exports TWO full PinPoint evaluation suites at 0 extra GPU CUs:
1. `stage2_pure_rerank/`       -> Pure Stage-2 reranking (matching PinPoint paper protocol)
2. `stage2_calibrated_fusion/` -> Calibrated Stage-1 + Stage-2 fusion with alpha chosen on CIRR Val

Also computes Stage 1 -> Stage 2 Reranking Impact Diagnostics (rescue rate on the 1,356
opportunity queries, hard-negative eviction rate, and comparison vs GitHub metrics.csv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DEFAULT_STAGE1_EVAL_DIR,
    DEFAULT_STAGE2_EVAL_DIR,
    EVAL_KS,
    normalize_qid,
)


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


def _zscore(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def fuse_scores(
    s1_scores: list[float],
    s2_logits: list[float],
    alpha: float,
    ref_sims: list[float] | None = None,
    tau: float = 0.86,
    lam: float = 0.0,
) -> list[float]:
    """Compute per-query z-normalized linear fusion with optional Reference-Copy Penalty."""
    a1 = np.asarray(s1_scores, dtype=np.float64)
    a2 = np.asarray(s2_logits, dtype=np.float64)
    if len(a1) != len(a2) or len(a1) == 0:
        return a2.tolist()
    if alpha >= 0.9999:
        fused = a2.copy()
    elif alpha <= 0.0001:
        fused = a1.copy()
    else:
        fused = (1.0 - alpha) * _zscore(a1) + alpha * _zscore(a2)
    if lam > 0.0 and ref_sims is not None and len(ref_sims) == len(fused):
        r = np.asarray(ref_sims, dtype=np.float64)
        penalty = np.where(r > tau, r - tau, 0.0)
        fused = fused - lam * penalty
    return fused.tolist()


def calc_metrics_at_k(retrieved: list[str], rel_set: set[str], num_rel: int, k: int) -> tuple[float, float, float]:
    if num_rel == 0:
        return 0.0, 0.0, 0.0
    hits = 0
    ap_sum = 0.0
    for i, item in enumerate(retrieved[:k]):
        if item in rel_set:
            hits += 1
            ap_sum += hits / (i + 1)
    precision = hits / k if k > 0 else 0.0
    recall = hits / num_rel
    ap = ap_sum / min(num_rel, k)
    return precision, recall, ap


def calc_neg_recall_at_k(retrieved: list[str], neg_set: set[str], num_neg: int, k: int) -> float:
    if num_neg == 0:
        return 0.0
    neg_hits = sum(1 for item in retrieved[:k] if item in neg_set)
    return neg_hits / min(num_neg, k)


def aggregate_split(df: pd.DataFrame, split_name: str, ks: tuple[int, ...] = EVAL_KS) -> dict[str, Any]:
    row: dict[str, Any] = {"split": split_name, "total_queries": int(len(df))}
    if len(df) == 0:
        return row
    for k in ks:
        row[f"mAP@{k}"] = float(df[f"ap@{k}"].mean())
        row[f"Recall@{k}"] = float(df[f"recall@{k}"].mean())
        row[f"Precision@{k}"] = float(df[f"precision@{k}"].mean())
        row[f"mAP@{k}_noNeg"] = float(df[f"ap@{k}_noNeg"].mean())
        row[f"NegRecall@{k}"] = float(df[f"neg_recall@{k}"].mean())
    row["delta_mAP@10_noNeg"] = row["mAP@10_noNeg"] - row["mAP@10"]

    grp_ranges = []
    for _, grp in df.groupby(["query_image_signature", "query_image_signature2"], dropna=False):
        if len(grp) > 1:
            grp_ranges.append(float(grp["ap@10"].max() - grp["ap@10"].min()))
    row["ling_sens_range"] = float(np.mean(grp_ranges)) if grp_ranges else 0.0
    return row


def evaluate_and_export_variant(
    raw_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    out_dir: Path,
    variant_name: str,
    alpha: float,
    use_prob_for_pure: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rerank candidates according to `alpha`, evaluate all PinPoint metrics, and save artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_by_qid = {normalize_qid(r["query_id"]): r for r in raw_df.to_dict(orient="records")}

    official_json: dict[str, dict[str, Any]] = {}
    per_query_rows: list[dict[str, Any]] = []

    # Stage 1 -> Stage 2 impact counters
    s1_opp_total = 0
    s1_opp_rescued_top10 = 0
    s1_opp_rescued_top1 = 0
    s1_neg_hits_top10 = 0
    s2_neg_hits_top10 = 0
    improved_queries = 0
    regressed_queries = 0

    for g in gt_df.to_dict(orient="records"):
        qid = normalize_qid(g["query_id"])
        pos = [str(x) for x in _to_list(g.get("positive_candidates", []))]
        neg = [str(x) for x in _to_list(g.get("negative_candidates", []))]
        pos_set = set(pos)
        neg_set = set(neg)

        rec = raw_by_qid.get(qid)
        if rec is None:
            ret_sigs: list[str] = []
            ret_scores: list[float] = []
            ret_s1: list[float] = []
            ret_s2: list[float] = []
            s1_sigs: list[str] = []
        else:
            s1_sigs = [str(x) for x in _to_list(rec["retrieved_items"])]
            s1_scores = [float(x) for x in _to_list(rec["stage1_scores"])]
            s2_logits = [float(x) for x in _to_list(rec["stage2_logits"])]
            s2_probs = [float(x) for x in _to_list(rec["stage2_probs"])]

            if alpha >= 0.9999:
                sort_vals = s2_probs if use_prob_for_pure else s2_logits
            else:
                sort_vals = fuse_scores(s1_scores, s2_logits, alpha=alpha)

            # Stable descending sort (preserves Stage 1 order on exact ties)
            order = sorted(range(len(s1_sigs)), key=lambda i: (-sort_vals[i], i))
            ret_sigs = [s1_sigs[i] for i in order]
            ret_scores = [round(float(sort_vals[i]), 5) for i in order]
            ret_s1 = [round(float(s1_scores[i]), 5) for i in order] if len(s1_scores) == len(s1_sigs) else []
            ret_s2 = [round(float(s2_probs[i]), 5) for i in order] if len(s2_probs) == len(s1_sigs) else []

        official_json[qid] = {
            "retrieved_items": ret_sigs,
            "scores": ret_scores,
            "stage1_scores": ret_s1,
            "stage2_probs": ret_s2,
        }

        ret_no_neg = [s for s in ret_sigs if s not in neg_set]
        s2_raw = g.get("query_image_signature2")
        s2_sig = "" if (s2_raw is None or str(s2_raw) in ("None", "nan", "")) else str(s2_raw)

        pq: dict[str, Any] = {
            "query_id": qid,
            "query_image_signature": str(g["query_image_signature"]),
            "query_image_signature2": s2_sig,
            "instruction": str(g["instruction"]),
            "is_single": bool(g["is_single"]),
            "query_category": str(g["query_category"]),
            "query_type": str(g.get("query_type") or ""),
            "l1_interest": str(g.get("l1_interest") or ""),
            "skin_tone_bucket": str(g.get("skin_tone_bucket") or ""),
            "is_question": bool(g.get("is_question", False)),
            "length_category": str(g.get("length_category") or ""),
            "num_positives": len(pos),
            "num_negatives": len(neg),
            "retrieved_items": ret_sigs,
            "retrieved_scores": ret_scores,
            "stage1_scores": ret_s1,
            "stage2_probs": ret_s2,
        }

        for k in EVAL_KS:
            p, r, ap = calc_metrics_at_k(ret_sigs, pos_set, len(pos), k)
            _, _, ap_noneg = calc_metrics_at_k(ret_no_neg, pos_set, len(pos), k)
            nr = calc_neg_recall_at_k(ret_sigs, neg_set, len(neg), k)
            pq[f"precision@{k}"] = p
            pq[f"recall@{k}"] = r
            pq[f"ap@{k}"] = ap
            pq[f"ap@{k}_noNeg"] = ap_noneg
            pq[f"neg_recall@{k}"] = nr

        # Stage 1 -> Stage 2 impact accounting
        if s1_sigs:
            _, s1_r10, s1_ap10 = calc_metrics_at_k(s1_sigs, pos_set, len(pos), 10)
            _, s1_r50, _ = calc_metrics_at_k(s1_sigs, pos_set, len(pos), 50)
            if s1_r10 == 0.0 and s1_r50 > 0.0:
                s1_opp_total += 1
                if pq["recall@10"] > 0.0:
                    s1_opp_rescued_top10 += 1
                if pq["recall@1"] > 0.0:
                    s1_opp_rescued_top1 += 1
            s1_neg_hits_top10 += sum(1 for s in s1_sigs[:10] if s in neg_set)
            s2_neg_hits_top10 += sum(1 for s in ret_sigs[:10] if s in neg_set)
            if pq["ap@10"] - s1_ap10 > 1e-4:
                improved_queries += 1
            elif pq["ap@10"] - s1_ap10 < -1e-4:
                regressed_queries += 1

        per_query_rows.append(pq)

    pq_df = pd.DataFrame(per_query_rows)
    summary_rows = [
        aggregate_split(pq_df, "ALL"),
        aggregate_split(pq_df[pq_df["is_single"]], "SINGLE"),
        aggregate_split(pq_df[~pq_df["is_single"]], "MULTI"),
    ]
    category_rows = sorted(
        [aggregate_split(grp, str(cat)) for cat, grp in pq_df.groupby("query_category")],
        key=lambda x: x["total_queries"],
        reverse=True,
    )

    impact = {
        "stage1_opportunity_queries": s1_opp_total,
        "rescued_into_top10": s1_opp_rescued_top10,
        "rescued_into_top10_rate": round(s1_opp_rescued_top10 / max(1, s1_opp_total), 4),
        "rescued_into_top1": s1_opp_rescued_top1,
        "rescued_into_top1_rate": round(s1_opp_rescued_top1 / max(1, s1_opp_total), 4),
        "stage1_hard_neg_hits_top10": s1_neg_hits_top10,
        "stage2_hard_neg_hits_top10": s2_neg_hits_top10,
        "hard_neg_evicted_from_top10": s1_neg_hits_top10 - s2_neg_hits_top10,
        "hard_neg_reduction_rate": round(
            (s1_neg_hits_top10 - s2_neg_hits_top10) / max(1, s1_neg_hits_top10), 4
        ),
        "improved_queries_ap10": improved_queries,
        "regressed_queries_ap10": regressed_queries,
    }

    summary_payload: dict[str, Any] = {
        "model_id": variant_name,
        "fusion_alpha": alpha,
        "total_queries": int(len(pq_df)),
        "eval_ks": list(EVAL_KS),
        "splits": summary_rows,
        "by_category": category_rows,
        "stage2_impact": impact,
    }
    if extra_meta:
        summary_payload.update(extra_meta)

    (out_dir / "top50.json").write_text(json.dumps(official_json), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(out_dir / "metrics_by_category.csv", index=False)
    pq_df.to_parquet(out_dir / "per_query_eval.parquet", index=False)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return summary_payload


def print_github_comparison(summary: dict[str, Any], gh_metrics_csv: Path | None) -> None:
    ours = summary["splits"][0]
    print(f"\n=== {summary['model_id']} (alpha={summary['fusion_alpha']:.2f}) ===")
    print(
        f"  mAP@1={ours['mAP@1']:.4f} | mAP@5={ours['mAP@5']:.4f} | mAP@10={ours['mAP@10']:.4f} | "
        f"mAP@25={ours['mAP@25']:.4f} | mAP@50={ours['mAP@50']:.4f}"
    )
    print(
        f"  R@1={ours['Recall@1']:.4f} | R@5={ours['Recall@5']:.4f} | R@10={ours['Recall@10']:.4f} | "
        f"R@25={ours['Recall@25']:.4f} | R@50={ours['Recall@50']:.4f} | NegR@10={ours['NegRecall@10']:.4f}"
    )
    imp = summary.get("stage2_impact", {})
    if imp:
        print(
            f"  Rescue Top-10: {imp['rescued_into_top10']}/{imp['stage1_opportunity_queries']} "
            f"({imp['rescued_into_top10_rate']*100:.1f}%) | "
            f"Hard-Neg Evicted: {imp['hard_neg_evicted_from_top10']} ({imp['hard_neg_reduction_rate']*100:.1f}%)"
        )
    if gh_metrics_csv and gh_metrics_csv.exists():
        gh_df = pd.read_csv(gh_metrics_csv)
        print("  --- vs GitHub metrics.csv (mAP@10 / NegRecall@10) ---")
        for row in gh_df.itertuples():
            diff = ours["mAP@10"] - float(row._5)  # mAP@10
            print(f"    {row.model:<52s} GH={row._5:.4f} | Ours-GH={diff:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse Stage 1 + Stage 2 raw scores and export evaluation artifacts.")
    parser.add_argument("--raw-parquet", type=Path, required=True)
    parser.add_argument("--gt-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE2_EVAL_DIR)
    parser.add_argument("--alpha", type=float, default=0.80, help="Fusion weight for Stage 2 (calibrated on CIRR Val).")
    parser.add_argument("--model-label", type=str, default="Qwen3-VL-Reranker-2B")
    parser.add_argument("--gh-metrics-csv", type=Path, default=None)
    args = parser.parse_args()

    raw_df = pd.read_parquet(args.raw_parquet)
    gt_df = pd.read_parquet(args.gt_parquet)

    pure_summary = evaluate_and_export_variant(
        raw_df=raw_df,
        gt_df=gt_df,
        out_dir=args.output_dir / "stage2_pure_rerank",
        variant_name=f"MMRet-Large + {args.model_label} (Pure)",
        alpha=1.0,
    )
    print_github_comparison(pure_summary, args.gh_metrics_csv)

    fused_summary = evaluate_and_export_variant(
        raw_df=raw_df,
        gt_df=gt_df,
        out_dir=args.output_dir / "stage2_calibrated_fusion",
        variant_name=f"MMRet-Large + {args.model_label} Fusion (a={args.alpha:.2f})",
        alpha=args.alpha,
    )
    print_github_comparison(fused_summary, args.gh_metrics_csv)


if __name__ == "__main__":
    main()
