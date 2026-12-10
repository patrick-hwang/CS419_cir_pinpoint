"""Small ranking helpers shared by inference and fixed-parameter evaluation scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval_utils import normalize_qid

RRF_K = 60


def _to_list(val) -> list:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(arr.std())
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


def _rank_pct(scores: np.ndarray, items: list[str]) -> np.ndarray:
    """Per-query percentile rank in [0, 1], with stable pool-order tie breaking."""
    n = len(scores)
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    out = np.empty(n, dtype=np.float64)
    for rank, i in enumerate(order):
        out[i] = 1.0 - rank / (n - 1)
    return out


def _rrf_vector(items: list[str], base_items: list[str], proxy_items: list[str]) -> np.ndarray:
    rank_base = {sig: r + 1 for r, sig in enumerate(base_items)}
    rank_proxy = {sig: r + 1 for r, sig in enumerate(proxy_items)}
    out = np.zeros(len(items), dtype=np.float64)
    for i, sig in enumerate(items):
        if sig in rank_base:
            out[i] += 1.0 / (RRF_K + rank_base[sig])
        if sig in rank_proxy:
            out[i] += 1.0 / (RRF_K + rank_proxy[sig])
    return out


def _load_top50(path: Path) -> dict[str, dict[str, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        normalize_qid(qid): {
            str(sig): float(score)
            for sig, score in zip(rec["retrieved_items"], rec["scores"])
        }
        for qid, rec in raw.items()
    }
