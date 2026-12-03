"""Shared evaluation & export utilities matching PinPoint Web UI (Cách B) and Section 3."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EVAL_KS: tuple[int, ...] = (1, 5, 10, 25, 50)


def normalize_qid(query_id: Any) -> str:
    s = str(query_id).strip()
    if s.startswith("query_"):
        return s[6:].zfill(5)
    return s.zfill(5)


def _to_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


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


def export_pinpoint_results(
    predictions: dict[str, dict[str, Any]],
    gt_df: pd.DataFrame,
    out_dir: Path,
    model_id: str,
    display_name: str,
    combined_params: int,
    peak_vram_mb: float = 0.0,
    avg_latency_ms_per_query: float = 0.0,
    gpu_name: str = "Unknown",
    extra_meta: dict[str, Any] | None = None,
    webui_models_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    official_json: dict[str, dict[str, Any]] = {}
    per_query_rows: list[dict[str, Any]] = []

    for g in gt_df.to_dict(orient="records"):
        qid = normalize_qid(g["query_id"])
        pos = [str(x) for x in _to_list(g.get("positive_candidates", []))]
        neg = [str(x) for x in _to_list(g.get("negative_candidates", []))]
        pos_set, neg_set = set(pos), set(neg)

        pred = predictions.get(qid, {})
        ret_sigs = [str(x) for x in pred.get("retrieved_items", [])][:50]
        ret_scores = [round(float(x), 5) for x in pred.get("scores", [])][:50]
        official_json[qid] = {"retrieved_items": ret_sigs, "scores": ret_scores}

        ret_no_neg = [s for s in ret_sigs if s not in neg_set]
        s2_raw = g.get("query_image_signature2")
        s2_sig = "" if (s2_raw is None or str(s2_raw) in ("None", "nan", "")) else str(s2_raw)

        pq: dict[str, Any] = {
            "query_id": qid,
            "query_image_signature": str(g["query_image_signature"]),
            "query_image_signature2": s2_sig,
            "instruction": str(g["instruction"]),
            "is_single": bool(g["is_single"]),
            "query_category": str(g.get("query_category") or ""),
            "query_type": str(g.get("query_type") or ""),
            "l1_interest": str(g.get("l1_interest") or ""),
            "skin_tone_bucket": str(g.get("skin_tone_bucket") or ""),
            "is_question": bool(g.get("is_question", False)),
            "length_category": str(g.get("length_category") or ""),
            "num_positives": len(pos),
            "num_negatives": len(neg),
            "retrieved_items": ret_sigs,
            "retrieved_scores": ret_scores,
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

    summary_payload: dict[str, Any] = {
        "model_id": model_id,
        "display_name": display_name,
        "total_queries": int(len(pq_df)),
        "eval_ks": list(EVAL_KS),
        "splits": summary_rows,
        "by_category": category_rows,
        "diagnostics": {
            "param_audit": {
                "combined_params": int(combined_params),
                "combined_billions": round(combined_params / 1e9, 4),
                "within_4b_budget": combined_params <= 4_000_000_000,
            },
            "peak_vram_mb": round(float(peak_vram_mb), 1),
            "avg_latency_ms_per_query": round(float(avg_latency_ms_per_query), 3),
            "gpu_name": gpu_name,
        },
    }
    if extra_meta:
        summary_payload.update(extra_meta)

    (out_dir / "top50.json").write_text(json.dumps(official_json), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(out_dir / "metrics_by_category.csv", index=False)
    pq_df.to_parquet(out_dir / "per_query_eval.parquet", index=False)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    if webui_models_dir is not None:
        wdir = webui_models_dir / model_id
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "per_query_eval.parquet", wdir / "per_query_eval.parquet")
        shutil.copy2(out_dir / "metrics_summary.json", wdir / "metrics_summary.json")
        (wdir / "model_meta.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "display_name": display_name,
                    "matched_queries": int(len(pq_df)),
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    all_m = summary_rows[0]
    print(
        f"[{model_id}] mAP@1={all_m['mAP@1']:.4f} | mAP@5={all_m['mAP@5']:.4f} | "
        f"mAP@10={all_m['mAP@10']:.4f} | mAP@50={all_m['mAP@50']:.4f} | "
        f"R@10={all_m['Recall@10']:.4f} | R@50={all_m['Recall@50']:.4f} | "
        f"NegR@10={all_m['NegRecall@10']:.4f} | mAP@10_noNeg={all_m['mAP@10_noNeg']:.4f}"
    )
    return summary_payload
