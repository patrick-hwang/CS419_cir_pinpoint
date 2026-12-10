"""Apply CIRR-Val-selected hyper-parameters to PinPoint (zero-shot).

Reads ``experiments/.../cirr_full_tuning.json`` (produced by
``tune_cirr_full.py`` on CIRR Val, no PinPoint labels) and materialises the
corresponding PinPoint runs:

* ``exp_h4_cirr_tuned``        - H4 fusion + reference-copy penalty
* ``exp_h3_cirr_tuned``        - pure H3 (Qwen pool rerank at fixed N=50)
* ``exp_h3_rrf_qwen_cirr``     - self-contained H3 (RRF + Qwen blend)
* ``exp_h3h4_cirr_blend``      - H3 pool + H4/novel signal blend

Every run is written to ``experiments/<id>/`` and registered in
``web-ui/data/models/<id>/``.  No GPU is needed.

Usage:
    python experiments/scripts/apply_cirr_params.py \
        --tuning experiments/_cirr_ckpt/cirr_full_tuning.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "stage-2-reranker"))

from config import EVAL_KS, normalize_qid  # noqa: E402
from fuse_and_export import (  # noqa: E402
    aggregate_split,
    calc_metrics_at_k,
    calc_neg_recall_at_k,
)
from ranking_utils import _load_top50, _rank_pct, _rrf_vector, _to_list, _zscore  # noqa: E402

GT_PATH = REPO / "web-ui" / "data" / "pinpoint_licensed.parquet"
RAW_S2_PATH = REPO / "stage-2-reranker" / "eval_results" / "raw_stage2_top50.parquet"
NOVEL_PATH = REPO / "experiments" / "_h3_ckpt" / "novel_stage2_logits.json"
PROXY_PATH = REPO / "experiments" / "_h3_ckpt" / "proxy_search_top50.json"
H3_ROOT = REPO / "experiments" / "exp_h3_proxy"
S2_PURE_PATH = REPO / "stage-2-reranker" / "eval_results" / "stage2_pure_rerank" / "top50.json"
WEBUI_ROOT = REPO / "web-ui" / "data" / "models"
N_FIXED = 50


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _load_raw_stage2() -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    raw = pd.read_parquet(RAW_S2_PATH)
    s1: dict[str, dict[str, float]] = {}
    s2: dict[str, dict[str, float]] = {}
    probs: dict[str, dict[str, float]] = {}
    for rec in raw.to_dict("records"):
        qid = normalize_qid(rec["query_id"])
        sigs = [str(x) for x in _to_list(rec["retrieved_items"])]
        s1[qid] = {s: float(v) for s, v in zip(sigs, _to_list(rec["stage1_scores"]))}
        s2[qid] = {s: float(v) for s, v in zip(sigs, _to_list(rec["stage2_logits"]))}
        probs[qid] = {s: float(v) for s, v in zip(sigs, _to_list(rec["stage2_probs"]))}
    return s1, s2, probs


def _gt_rows() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    gt = pd.read_parquet(GT_PATH)
    by_qid: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for rec in gt.to_dict("records"):
        qid = normalize_qid(rec["query_id"])
        pos = [str(x) for x in _to_list(rec.get("positive_candidates", []))]
        neg = [str(x) for x in _to_list(rec.get("negative_candidates", []))]
        s2_raw = rec.get("query_image_signature2")
        entry = {
            "query_id": qid,
            "query_image_signature": str(rec["query_image_signature"]),
            "query_image_signature2": "" if s2_raw is None or str(s2_raw) in ("None", "nan", "") else str(s2_raw),
            "instruction": str(rec["instruction"]),
            "is_single": bool(rec["is_single"]),
            "query_category": str(rec.get("query_category") or ""),
            "query_type": str(rec.get("query_type") or ""),
            "l1_interest": str(rec.get("l1_interest") or ""),
            "skin_tone_bucket": str(rec.get("skin_tone_bucket") or ""),
            "is_question": bool(rec.get("is_question", False)),
            "length_category": str(rec.get("length_category") or ""),
            "pos": pos,
            "pos_set": set(pos),
            "neg_set": set(neg),
            "num_positives": len(pos),
            "num_negatives": len(neg),
        }
        by_qid[qid] = entry
        rows.append(entry)
    return by_qid, rows


def _evaluate_run(
    run_id: str,
    display_name: str,
    top50: dict[str, dict[str, Any]],
    by_qid: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    stage1: dict[str, dict[str, float]],
    stage2_probs: dict[str, dict[str, float]],
    source_note: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    official_json: dict[str, dict[str, Any]] = {}
    per_query_rows: list[dict[str, Any]] = []

    for g in rows:
        qid = g["query_id"]
        rec = top50.get(qid)
        if rec is None:
            ret_sigs: list[str] = []
            ret_scores: list[float] = []
        else:
            ret_sigs = [str(x) for x in rec["retrieved_items"]]
            ret_scores = [round(float(x), 5) for x in rec["scores"]]
        official_json[qid] = {"retrieved_items": ret_sigs, "scores": ret_scores}

        ret_no_neg = [s for s in ret_sigs if s not in g["neg_set"]]
        pq: dict[str, Any] = {
            "query_id": qid,
            "query_image_signature": g["query_image_signature"],
            "query_image_signature2": g["query_image_signature2"],
            "instruction": g["instruction"],
            "is_single": g["is_single"],
            "query_category": g["query_category"],
            "query_type": g["query_type"],
            "l1_interest": g["l1_interest"],
            "skin_tone_bucket": g["skin_tone_bucket"],
            "is_question": g["is_question"],
            "length_category": g["length_category"],
            "num_positives": g["num_positives"],
            "num_negatives": g["num_negatives"],
            "retrieved_items": ret_sigs,
            "retrieved_scores": ret_scores,
            "stage1_scores": [round(float(stage1.get(qid, {}).get(s, 0.0)), 5) for s in ret_sigs],
            "stage2_probs": [round(float(stage2_probs.get(qid, {}).get(s, 0.0)), 5) for s in ret_sigs],
        }
        for k in EVAL_KS:
            p, r, ap = calc_metrics_at_k(ret_sigs, g["pos_set"], g["num_positives"], k)
            _, _, ap_nn = calc_metrics_at_k(ret_no_neg, g["pos_set"], g["num_positives"], k)
            nr = calc_neg_recall_at_k(ret_sigs, g["neg_set"], g["num_negatives"], k)
            pq[f"precision@{k}"] = p
            pq[f"recall@{k}"] = r
            pq[f"ap@{k}"] = ap
            pq[f"ap@{k}_noNeg"] = ap_nn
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
    all_m = summary_rows[0]
    summary = {
        "model_id": run_id,
        "display_name": display_name,
        "source": source_note,
        "params": params,
        "label_free_on_pinpoint": True,
        "total_queries": int(len(pq_df)),
        "eval_ks": list(EVAL_KS),
        "splits": summary_rows,
        "by_category": category_rows,
        "diagnostics": {
            "peak_vram_mb": 0.0,
            "avg_latency_ms_per_query": 0.0,
            "gpu_name": "CPU (offline re-rank)",
        },
    }

    exp_dir = REPO / "experiments" / run_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "top50.json").write_text(json.dumps(official_json), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(exp_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(exp_dir / "metrics_by_category.csv", index=False)
    pq_df.to_parquet(exp_dir / "per_query_eval.parquet", index=False)
    (exp_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    web_dir = WEBUI_ROOT / run_id
    web_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exp_dir / "per_query_eval.parquet", web_dir / "per_query_eval.parquet")
    shutil.copy2(exp_dir / "metrics_summary.json", web_dir / "metrics_summary.json")
    (web_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "model_id": run_id,
                "display_name": display_name,
                "matched_queries": int(len(pq_df)),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"{run_id}: mAP@10={all_m['mAP@10']:.4f}  mAP@1={all_m['mAP@1']:.4f}  "
        f"R@50={all_m['Recall@50']:.4f}  mAP@50={all_m['mAP@50']:.4f}"
    )
    return summary


def _build_blend_top50(
    h3: dict[str, dict[str, float]],
    h4: dict[str, dict[str, float]],
    base_s2: dict[str, dict[str, float]],
    novel: dict[str, dict[str, float]],
    alpha: float,
    prior: float,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qid, qmap in h3.items():
        items = list(qmap)
        qwen = np.array([qmap[s] for s in items], dtype=np.float64)
        q_pct = _rank_pct(qwen, items)

        s2 = np.array(
            [base_s2.get(qid, {}).get(s, novel.get(qid, {}).get(s, np.nan)) for s in items],
            dtype=np.float64,
        )
        if np.isnan(s2).any():
            continue
        z2 = _zscore(s2)

        h4map = h4.get(qid, {})
        h = np.empty(len(items), dtype=np.float64)
        for i, s in enumerate(items):
            h[i] = h4map[s] if s in h4map else 0.8 * z2[i] - prior
        h_pct = _rank_pct(h, items)
        final = alpha * q_pct + (1.0 - alpha) * h_pct
        order = list(np.argsort(-final, kind="stable"))
        out[qid] = {
            "retrieved_items": [items[i] for i in order],
            "scores": [round(float(final[i]), 6) for i in order],
        }
    return out


def _build_self_top50_with_base(
    h3: dict[str, dict[str, float]],
    base_by_qid: dict[str, list[str]],
    proxy: dict[str, list[str]],
    alpha: float,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qid, qmap in h3.items():
        items = list(qmap)
        qwen = np.array([qmap[s] for s in items], dtype=np.float64)
        q_pct = _rank_pct(qwen, items)
        rrf = _rrf_vector(items, base_by_qid.get(qid, []), [str(s) for s in proxy.get(qid, [])])
        r_pct = _rank_pct(rrf, items)
        final = alpha * q_pct + (1.0 - alpha) * r_pct
        order = list(np.argsort(-final, kind="stable"))
        out[qid] = {
            "retrieved_items": [items[i] for i in order],
            "scores": [round(float(final[i]), 6) for i in order],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tuning", type=Path, default=REPO / "experiments/_cirr_ckpt/cirr_full_tuning.json")
    args = ap.parse_args()

    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    h4_cfg = tuning["h4"]["best"]
    h3 = tuning["h3"]
    n_blend = n_self = n_pure = N_FIXED
    prior = float(h3["best_blend"]["prior"])
    alpha_blend = float(h3["best_blend"]["alpha"])
    alpha_self = float(h3["best_self"]["alpha"])

    print(
        f"CIRR configs: H4 a={h4_cfg['alpha']} tau={h4_cfg['tau']} lam={h4_cfg['lam']} | "
        f"H3 N_blend={n_blend} prior={prior} alpha={alpha_blend} | "
        f"H3 N_self={n_self} alpha_self={alpha_self} | H3 N_pure={n_pure}"
    )

    # 1) H4 on PinPoint with CIRR-selected alpha/tau/lambda.
    from run_h4_local import main as run_h4_main

    run_h4_main(
        alpha=float(h4_cfg["alpha"]),
        out_id="exp_h4_cirr_tuned",
        tau=float(h4_cfg["tau"]),
        lam=float(h4_cfg["lam"]),
        alpha_source="CIRR Val grid search (zero PinPoint leakage)",
    )

    # 2) Shared artefacts for the H3 runs.
    by_qid, rows = _gt_rows()
    s1, base_s2, base_probs = _load_raw_stage2()
    novel_raw = json.loads(NOVEL_PATH.read_text(encoding="utf-8"))
    novel = {normalize_qid(q): {str(s): float(v) for s, v in d.items()} for q, d in novel_raw.items()}
    proxy = json.loads(PROXY_PATH.read_text(encoding="utf-8"))
    h4 = _load_top50(REPO / "experiments" / "exp_h4_cirr_tuned" / "top50.json")
    pure_base = _load_top50(S2_PURE_PATH)

    def load_h3(n: int) -> dict[str, dict[str, float]]:
        return _load_top50(H3_ROOT / f"n{n:02d}" / "top50.json")

    # 3) Pure H3: reuse the existing fixed-N=50 inference run.
    pure_src = H3_ROOT / f"n{n_pure:02d}"
    pure_dst = REPO / "experiments" / "exp_h3_cirr_tuned"
    pure_dst.mkdir(parents=True, exist_ok=True)
    for name in ("top50.json", "per_query_eval.parquet", "metrics_summary.json", "metrics_summary.csv", "metrics_by_category.csv"):
        if (pure_src / name).exists():
            shutil.copy2(pure_src / name, pure_dst / name)
    pure_summary = json.loads((pure_dst / "metrics_summary.json").read_text(encoding="utf-8"))
    pure_summary["model_id"] = "exp_h3_cirr_tuned"
    pure_summary["display_name"] = f"H3 pure (fixed N={n_pure}, Qwen pool rerank)"
    pure_summary["source"] = "Protocol-fixed N=50; PinPoint inference reused from exp_h3_proxy"
    (pure_dst / "metrics_summary.json").write_text(json.dumps(pure_summary, indent=2), encoding="utf-8")
    web_pure = WEBUI_ROOT / "exp_h3_cirr_tuned"
    web_pure.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pure_dst / "per_query_eval.parquet", web_pure / "per_query_eval.parquet")
    shutil.copy2(pure_dst / "metrics_summary.json", web_pure / "metrics_summary.json")
    (web_pure / "model_meta.json").write_text(
        json.dumps(
            {
                "model_id": "exp_h3_cirr_tuned",
                "display_name": pure_summary["display_name"],
                "matched_queries": int(pure_summary.get("total_queries", 0)),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    all_m = pure_summary["splits"][0]
    print(
        f"exp_h3_cirr_tuned: mAP@10={all_m['mAP@10']:.4f}  R@50={all_m['Recall@50']:.4f}  "
        f"(N={n_pure})"
    )

    # 4) Self-contained H3 (RRF + Qwen) with CIRR-selected alpha and fixed N.
    self_h3 = load_h3(n_self)
    self_top50 = _build_self_top50_with_base(
        self_h3, {q: list(pure_base.get(q, {})) for q in self_h3}, proxy, alpha_self
    )
    _evaluate_run(
        "exp_h3_rrf_qwen_cirr",
        f"H3 self-contained: RRF + Qwen (fixed N={n_self}, CIRR-tuned alpha={alpha_self})",
        self_top50,
        by_qid,
        rows,
        stage1=s1,
        stage2_probs=base_probs,
        source_note="Protocol-fixed N=50; CIRR Val selected alpha; PinPoint H3 pool reused",
        params={"N": n_self, "alpha": alpha_self, "signal": "RRF rank", "qwen": "Instruct pool prob"},
    )

    # 5) H3 + H4 blend with CIRR-selected prior/alpha and protocol-fixed N.
    blend_h3 = load_h3(n_blend)
    blend_top50 = _build_blend_top50(blend_h3, h4, base_s2, novel, alpha_blend, prior)
    _evaluate_run(
        "exp_h3h4_cirr_blend",
        f"H3+H4 blend (fixed N={n_blend}, CIRR-tuned prior={prior}, alpha={alpha_blend})",
        blend_top50,
        by_qid,
        rows,
        stage1=s1,
        stage2_probs=base_probs,
        source_note="Protocol-fixed N=50; CIRR Val selected prior/alpha; PinPoint H3 + H4 runs reused",
        params={
            "N": n_blend,
            "prior": prior,
            "alpha": alpha_blend,
            "h4_alpha": float(h4_cfg["alpha"]),
            "h4_tau": float(h4_cfg["tau"]),
            "h4_lam": float(h4_cfg["lam"]),
        },
    )

    print("\nDONE: registered exp_h4_cirr_tuned, exp_h3_cirr_tuned, exp_h3_rrf_qwen_cirr, exp_h3h4_cirr_blend")


if __name__ == "__main__":
    main()
