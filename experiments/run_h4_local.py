"""Direction 4 (0 CU, Local CPU): Score Calibration & Reference-Copy Penalty.

Reads `raw_stage2_top50.parquet` and `gallery.faiss` (MMRet-large L2-normalized vectors),
computes cos(I_cand, I_query) for every query, applies z-normalized fusion with a
Reference-Copy Penalty, and exports to `experiments/<out-id>/` plus
`web-ui/data/models/<out-id>/`. The caller must pass α, τ, and λ selected on CIRR Val.

Label-free by construction: the penalty is gated only by cos(I_cand, I_query) > tau, never by
`query_category` (the PinPoint private test ships a reference image + text query and no labels).

PinPoint labels are used only to compute evaluation metrics after ranking. They must not be
used to choose α, τ, or λ; provide the CIRR Val selection provenance explicitly.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE2_DIR = REPO_ROOT / "stage-2-reranker"
sys.path.insert(0, str(STAGE2_DIR))

from config import EVAL_KS, STAGE1_EXACT_PARAMS, assert_within_4b_budget, normalize_qid  # noqa: E402
from fuse_and_export import (  # noqa: E402
    _to_list,
    aggregate_split,
    calc_metrics_at_k,
    calc_neg_recall_at_k,
    fuse_scores,
)

def load_gallery_vectors() -> tuple[np.memmap, dict[str, int]]:
    meta_path = REPO_ROOT / "stage-1-MMRet-large" / "cache" / "gallery_meta.json"
    faiss_path = REPO_ROOT / "stage-1-MMRet-large" / "cache" / "gallery.faiss"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n, d = int(meta["num_images"]), int(meta["dimension"])
    header_bytes = faiss_path.stat().st_size - (n * d * 4)
    vecs = np.memmap(faiss_path, dtype=np.float32, mode="r", offset=header_bytes, shape=(n, d))
    sig_to_idx = {Path(p).stem: i for i, p in enumerate(meta["relative_paths"])}
    return vecs, sig_to_idx


def main(
    alpha: float | None = None,
    out_id: str = "exp_h4_cirr_tuned",
    tau: float | None = None,
    lam: float | None = None,
    alpha_source: str | None = None,
) -> None:
    if alpha is None or tau is None or lam is None:
        raise ValueError("Pass alpha, tau, and lam selected on CIRR Val; there are no PinPoint-tuned defaults.")
    if not alpha_source or not alpha_source.strip():
        raise ValueError("Pass alpha_source describing the CIRR Val selection protocol.")

    t0 = time.perf_counter()
    raw_df = pd.read_parquet(STAGE2_DIR / "eval_results" / "raw_stage2_top50.parquet")
    gt_df = pd.read_parquet(REPO_ROOT / "web-ui" / "data" / "pinpoint_licensed.parquet")
    vecs, sig_to_idx = load_gallery_vectors()

    raw_by_qid = {normalize_qid(r["query_id"]): r for r in raw_df.to_dict(orient="records")}
    official_json: dict[str, dict[str, object]] = {}
    per_query_rows: list[dict[str, object]] = []

    for g in gt_df.to_dict(orient="records"):
        qid = normalize_qid(g["query_id"])
        pos = [str(x) for x in _to_list(g.get("positive_candidates", []))]
        neg = [str(x) for x in _to_list(g.get("negative_candidates", []))]
        pos_set, neg_set = set(pos), set(neg)
        cat = str(g.get("query_category") or "")

        rec = raw_by_qid.get(qid)
        if rec is None:
            ret_sigs, ret_scores, ret_s1, ret_s2 = [], [], [], []
        else:
            s1_sigs = [str(x) for x in _to_list(rec["retrieved_items"])]
            s1_scores = [float(x) for x in _to_list(rec["stage1_scores"])]
            s2_logits = [float(x) for x in _to_list(rec["stage2_logits"])]
            s2_probs = [float(x) for x in _to_list(rec["stage2_probs"])]

            q_idxs = []
            for qcol in ("query_image_signature", "query_image_signature2"):
                qsig = str(g.get(qcol) or "")
                if qsig in sig_to_idx:
                    q_idxs.append(sig_to_idx[qsig])
            ref_sims: list[float] | None = None
            if q_idxs:
                q_vec = np.mean(vecs[q_idxs], axis=0)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm > 1e-8:
                    q_vec = q_vec / q_norm
                c_idxs = [sig_to_idx.get(s, -1) for s in s1_sigs]
                ref_sims = [
                    float(np.dot(vecs[ci], q_vec)) if ci >= 0 else 0.0
                    for ci in c_idxs
                ]

            sort_vals = fuse_scores(s1_scores, s2_logits, alpha=alpha, ref_sims=ref_sims, tau=tau, lam=lam)
            order = sorted(range(len(s1_sigs)), key=lambda i: (-sort_vals[i], i))
            ret_sigs = [s1_sigs[i] for i in order]
            ret_scores = [round(float(sort_vals[i]), 5) for i in order]
            ret_s1 = [round(float(s1_scores[i]), 5) for i in order]
            ret_s2 = [round(float(s2_probs[i]), 5) for i in order]

        official_json[qid] = {"retrieved_items": ret_sigs, "scores": ret_scores}
        ret_no_neg = [s for s in ret_sigs if s not in neg_set]
        s2_raw = g.get("query_image_signature2")
        s2_sig = "" if (s2_raw is None or str(s2_raw) in ("None", "nan", "")) else str(s2_raw)

        pq: dict[str, object] = {
            "query_id": qid,
            "query_image_signature": str(g["query_image_signature"]),
            "query_image_signature2": s2_sig,
            "instruction": str(g["instruction"]),
            "is_single": bool(g["is_single"]),
            "query_category": cat,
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
        per_query_rows.append(pq)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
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

    param_audit = assert_within_4b_budget(2_128_000_000, STAGE1_EXACT_PARAMS)
    summary_payload = {
        "model_id": out_id,
        "display_name": f"H4: Calibration + Ref-Copy Penalty (a={alpha}, tau={tau}, lam={lam})",
        "fusion_alpha": alpha,
        "fusion_alpha_source": alpha_source,
        "parameter_selection_protocol": "CIRR Val only; PinPoint labels used only for post-ranking evaluation",
        "ref_copy_tau": tau,
        "ref_copy_lambda": lam,
        "label_free": True,
        "total_queries": int(len(pq_df)),
        "eval_ks": list(EVAL_KS),
        "splits": summary_rows,
        "by_category": category_rows,
        "diagnostics": {
            "param_audit": param_audit,
            "peak_vram_mb": 0.0,
            "avg_latency_ms_per_query": round(elapsed_ms / max(1, len(pq_df)), 4),
            "gpu_name": f"CPU ({platform.processor() or 'Local'})",
        },
    }

    exp_dir = REPO_ROOT / "experiments" / out_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "top50.json").write_text(json.dumps(official_json), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(exp_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(category_rows).to_csv(exp_dir / "metrics_by_category.csv", index=False)
    pq_df.to_parquet(exp_dir / "per_query_eval.parquet", index=False)
    (exp_dir / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    webui_dir = REPO_ROOT / "web-ui" / "data" / "models" / out_id
    webui_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exp_dir / "per_query_eval.parquet", webui_dir / "per_query_eval.parquet")
    shutil.copy2(exp_dir / "metrics_summary.json", webui_dir / "metrics_summary.json")
    (webui_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "model_id": out_id,
                "display_name": summary_payload["display_name"],
                "matched_queries": int(len(pq_df)),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    all_m = summary_rows[0]
    print(f"Done in {elapsed_ms/1000:.2f}s! Exported to {exp_dir} and {webui_dir}")
    print(
        f"ALL: mAP@1={all_m['mAP@1']:.4f} | mAP@5={all_m['mAP@5']:.4f} | mAP@10={all_m['mAP@10']:.4f} | "
        f"mAP@50={all_m['mAP@50']:.4f} | R@10={all_m['Recall@10']:.4f} | R@50={all_m['Recall@50']:.4f} | "
        f"NegR@10={all_m['NegRecall@10']:.4f} | mAP@10_noNeg={all_m['mAP@10_noNeg']:.4f}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, required=True, help="fusion alpha selected on CIRR Val")
    parser.add_argument("--tau", type=float, required=True, help="reference-copy threshold selected on CIRR Val")
    parser.add_argument("--lam", type=float, required=True, help="reference-copy weight selected on CIRR Val")
    parser.add_argument("--alpha-source", required=True, help="CIRR Val selection protocol/provenance")
    parser.add_argument("--out-id", default="exp_h4_cirr_tuned", help="experiment folder name")
    args = parser.parse_args()
    main(
        alpha=args.alpha,
        out_id=args.out_id,
        tau=args.tau,
        lam=args.lam,
        alpha_source=args.alpha_source,
    )
