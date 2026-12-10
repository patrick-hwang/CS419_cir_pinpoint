"""Post-hoc analysis of the CIRR-Val tuning run (bootstrap CIs, no GPU).

Rebuilds the exact best configurations from the cached CIRR artefacts written
by ``tune_cirr_full.py`` and reports per-query bootstrap confidence intervals.
CPU only.

Usage:
    python experiments/scripts/analyze_cirr_tuning.py \
        --work-dir experiments/_cirr_ckpt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RRF_K = 60


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(arr.std())
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


def _rank_pct(scores: np.ndarray) -> np.ndarray:
    n = len(scores)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    out = np.empty(n, dtype=np.float64)
    for rank, i in enumerate(order):
        out[i] = 1.0 - rank / (n - 1)
    return out


def _ap_at_k(order: list[int], rel: np.ndarray, k: int) -> float:
    top = order[:k]
    mask = rel[top].astype(bool)
    if not mask.any():
        return 0.0
    hits = np.cumsum(mask)
    return float((hits[mask] / np.arange(1, len(top) + 1)[mask]).sum())


def _recall_at_k(order: list[int], rel: np.ndarray, k: int) -> float:
    return float(rel[order[:k]].sum())


def _pool_for(merged: list[str], base_items: list[str], inject: int, top_k: int = 50) -> list[str]:
    if inject >= top_k:
        return merged
    base_set = set(base_items)
    kept, injected = [], 0
    for sig in merged:
        if sig not in base_set:
            if injected >= inject:
                continue
            injected += 1
        kept.append(sig)
    return kept[:top_k]


def _rrf(base_items: list[str], proxy_items: list[str], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for rank, sig in enumerate(base_items, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    for rank, sig in enumerate(proxy_items, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    return scores


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _bootstrap(values: np.ndarray, reps: int = 5000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        means[i] = values[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "std": float(means.std())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("experiments/_cirr_ckpt"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    wd = args.work_dir
    tuning = _load(wd / "cirr_full_tuning.json")
    meta = _load(wd / "cirr_queries.json")
    queries = meta["queries"]
    image_ids = meta["image_ids"]
    gallery_emb = np.load(wd / "gallery_emb.npy")
    idx = {iid: i for i, iid in enumerate(image_ids)}

    stage1 = _load(wd / "stage1_top50.json")
    proxy = _load(wd / "proxy_top50.json")
    merged = _load(wd / "pool_rrf.json")
    qwen = _load(wd / "instruct_pool_scores.json")
    r2_base = _load(wd / "reranker_base_scores.json")
    r2_novel = _load(wd / "reranker_novel_scores.json")

    qids = [q["query_id"] for q in queries]
    positive = {q["query_id"]: q["positive"] for q in queries}
    base_by_qid = {qid: stage1[str(i)]["retrieved_items"] for i, qid in enumerate(qids)}
    s1_by_qid = {
        qid: dict(zip(stage1[str(i)]["retrieved_items"], stage1[str(i)]["scores"]))
        for i, qid in enumerate(qids)
    }
    proxy_by_qid = {qid: proxy[str(i)]["retrieved_items"] for i, qid in enumerate(qids)}

    # Pure stage-2 base order, exactly like the H3 run.
    base_order = {
        qid: sorted(base_by_qid[qid], key=lambda s: -r2_base[qid][s]) for qid in qids
    }
    rrf = {qid: _rrf(base_order[qid], proxy_by_qid[qid]) for qid in qids}

    h4c = tuning["h4"]["best"]
    h4_base = {}
    for qid in qids:
        items = base_by_qid[qid]
        s1 = np.array([s1_by_qid[qid][s] for s in items])
        s2 = np.array([r2_base[qid][s] for s in items])
        ref_vec = gallery_emb[idx[queries[qids.index(qid)]["reference"]]]
        ref = np.array([float(np.dot(gallery_emb[idx[s]], ref_vec)) for s in items])
        fused = (1 - h4c["alpha"]) * _zscore(s1) + h4c["alpha"] * _zscore(s2)
        fused = fused - h4c["lam"] * np.maximum(0.0, ref - h4c["tau"])
        h4_base[qid] = dict(zip(items, fused))

    h3 = tuning["h3"]
    configs = {
        "pure": {"inject": h3["best_pure"]["inject"], "alpha": 1.0, "prior": None, "signal": "qwen"},
        "self": {
            "inject": h3["best_self"]["inject"],
            "alpha": h3["best_self"]["alpha"],
            "prior": None,
            "signal": "rrf",
        },
        "blend": {
            "inject": h3["best_blend"]["inject"],
            "alpha": h3["best_blend"]["alpha"],
            "prior": h3["best_blend"]["prior"],
            "signal": "h4",
        },
    }

    results = {}
    for name, cfg in configs.items():
        inject = int(cfg["inject"])
        aps, r50s, ap1s = [], [], []
        for qid in qids:
            items = _pool_for(merged[qid], base_by_qid[qid], inject)
            rel = np.array([s == positive[qid] for s in items], dtype=np.int64)
            qv = np.array([qwen[qid][s] for s in items])
            q_pct = _rank_pct(qv)
            if cfg["signal"] == "qwen":
                final = q_pct
            elif cfg["signal"] == "rrf":
                rv = np.array([rrf[qid].get(s, 0.0) for s in items])
                final = cfg["alpha"] * q_pct + (1 - cfg["alpha"]) * _rank_pct(rv)
            else:
                r2 = np.array(
                    [r2_base[qid].get(s, r2_novel.get(qid, {}).get(s, -20.0)) for s in items]
                )
                z2 = _zscore(r2)
                h = np.empty(len(items))
                for i, s in enumerate(items):
                    h[i] = h4_base[qid][s] if s in h4_base[qid] else 0.8 * z2[i] - cfg["prior"]
                final = cfg["alpha"] * q_pct + (1 - cfg["alpha"]) * _rank_pct(h)
            order = list(np.argsort(-final, kind="stable"))
            ap1s.append(_ap_at_k(order, rel, 1))
            aps.append(_ap_at_k(order, rel, 10))
            r50s.append(_recall_at_k(order, rel, 50))
        aps, r50s, ap1s = np.array(aps), np.array(r50s), np.array(ap1s)
        results[name] = {
            "config": cfg,
            "map1": _bootstrap(ap1s),
            "map10": _bootstrap(aps),
            "r50": _bootstrap(r50s),
        }
        print(
            f"{name:6} N={inject:2d} a={cfg['alpha']:.2f} prior={cfg['prior']} "
            f"mAP@10={aps.mean():.4f} [{results[name]['map10']['lo']:.4f},{results[name]['map10']['hi']:.4f}] "
            f"R@50={r50s.mean():.4f} [{results[name]['r50']['lo']:.4f},{results[name]['r50']['hi']:.4f}]"
        )

    out = args.out or (wd / "cirr_tuning_analysis.json")
    out.write_text(json.dumps({"n": len(qids), "results": results}, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
