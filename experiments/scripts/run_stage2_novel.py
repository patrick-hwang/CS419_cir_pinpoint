"""Score the H3 novel proxy candidates with the Stage-2 Qwen3-VL-Reranker-2B.

The H3 run already scored every pool candidate with Qwen3-VL-2B-Instruct, but the
H4 fusion only covers the base Top-50. This script fills that gap: it runs the
dedicated reranker on the ~147k novel (query, proxy candidate) pairs and writes
``{qid: {signature: logit}}`` with resume checkpoints.

Usage:
    python experiments/scripts/run_stage2_novel.py \
        --repo-dir /content/CS419_cir_pinpoint \
        --pairs /content/novel_pairs.json \
        --out /content/ckpt/novel_stage2_logits.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DEFAULT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_DEFAULT / "stage-2-reranker"))

from colab_assets import ensure_images, resolve_img  # noqa: E402
from eval_utils import normalize_qid  # noqa: E402
from rerank_engine import MultimodalRerankerEngine, get_peak_vram_mb, load_pil_rgb  # noqa: E402

RERANKER_ID = "Qwen/Qwen3-VL-Reranker-2B"


def _load_sig(sig: str, img_dir: Path):
    path = resolve_img(sig, img_dir)
    return load_pil_rgb(path) if path is not None else None


def _load_bundle(img_dir: Path, sig1: str, sig2: str, cand_sigs: list[str]):
    q_imgs = [im for im in (_load_sig(sig1, img_dir), _load_sig(sig2, img_dir)) if im is not None]
    c_imgs = [_load_sig(sig, img_dir) for sig in cand_sigs]
    return q_imgs, c_imgs


def _write_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-dir", type=Path, default=Path("/content/CS419_cir_pinpoint"))
    ap.add_argument("--pairs", type=Path, default=Path("/content/novel_pairs.json"))
    ap.add_argument("--out", type=Path, default=Path("/content/ckpt/novel_stage2_logits.json"))
    ap.add_argument("--img-dir", type=Path, default=Path("/content/stage2_imgs"))
    ap.add_argument("--model-id", default=RERANKER_ID)
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="vllm")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--queries-per-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    gt = pd.read_parquet(args.repo_dir / "web-ui" / "data" / "pinpoint_licensed.parquet")
    rows = {normalize_qid(r["query_id"]): r for r in gt.to_dict(orient="records")}
    pairs = {
        normalize_qid(q): [str(s) for s in sigs]
        for q, sigs in json.loads(args.pairs.read_text(encoding="utf-8")).items()
    }
    qids = sorted(q for q in pairs if q in rows)
    if args.max_queries is not None:
        qids = qids[: args.max_queries]
    total_pairs = sum(len(pairs[q]) for q in qids)
    print(f"queries={len(qids):,} pairs={total_pairs:,}", flush=True)

    needed: set[str] = set()
    for q in qids:
        row = rows[q]
        needed.add(str(row["query_image_signature"]))
        needed.add(str(row.get("query_image_signature2") or ""))
        needed.update(pairs[q])
    cov = ensure_images(needed, args.img_dir, max_workers=args.workers, download=not args.no_download)
    print(
        "coverage:",
        json.dumps({k: cov[k] for k in ("requested_unique", "already_present", "downloaded",
                                        "missing", "coverage_pct", "elapsed_sec")}),
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt: dict[str, dict[str, float]] = {}
    if args.out.exists():
        try:
            raw = json.loads(args.out.read_text(encoding="utf-8"))
            ckpt = {
                q: {s: float(v) for s, v in d.items()}
                for q, d in raw.items()
                if q in pairs and set(d) == set(pairs[q])
            }
            print(f"resumed {len(ckpt):,}/{len(qids):,} queries", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[stage2-novel] ignoring unreadable checkpoint: {exc}", flush=True)
    pending = [q for q in qids if q not in ckpt]
    print(f"scoring {len(pending):,} queries ({len(qids) - len(pending):,} already done)", flush=True)

    engine = MultimodalRerankerEngine(
        model_id=args.model_id,
        model_mode="reranker",
        backend=args.backend,
        batch_size=args.batch_size,
    )
    print(f"backend={engine.active_backend} params={engine.param_report}", flush=True)

    t0 = time.perf_counter()
    scored_pairs = 0
    for chunk_idx, start in enumerate(tqdm(range(0, len(pending), args.queries_per_batch), desc="Stage2 novel")):
        chunk = pending[start : start + args.queries_per_batch]
        with ThreadPoolExecutor(max_workers=8) as loader:
            futs = {
                q: loader.submit(
                    _load_bundle,
                    args.img_dir,
                    str(rows[q]["query_image_signature"]),
                    str(rows[q].get("query_image_signature2") or ""),
                    pairs[q],
                )
                for q in chunk
            }
            bundles, meta = [], []
            for q in chunk:
                q_imgs, c_imgs = futs[q].result()
                if not q_imgs:
                    ckpt[q] = {s: -20.0 for s in pairs[q]}
                    continue
                bundles.append((q_imgs, str(rows[q]["instruction"]), c_imgs))
                meta.append(q)
        if bundles:
            scored = engine.score_queries_superbatch(bundles)
            for q, (logits, _probs) in zip(meta, scored):
                ckpt[q] = {s: float(logit) for s, logit in zip(pairs[q], logits)}
                scored_pairs += len(pairs[q])
        if chunk_idx % 4 == 3:
            _write_json(args.out, ckpt)
            print(f"  checkpoint {len(ckpt):,} q / {scored_pairs:,} pairs", flush=True)
    _write_json(args.out, ckpt)

    elapsed = time.perf_counter() - t0
    peak = get_peak_vram_mb()
    engine.close()
    all_pairs = sum(len(v) for v in ckpt.values())
    print(
        f"scored {len(ckpt):,} queries, {all_pairs:,} pairs in {elapsed:.1f}s "
        f"({all_pairs / max(elapsed, 1):.1f} pairs/s), peak_vram_mb={peak:.1f}",
        flush=True,
    )
    print("STAGE2_NOVEL_DONE", flush=True)


if __name__ == "__main__":
    main()
