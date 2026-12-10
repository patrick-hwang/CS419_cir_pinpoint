"""Tune H4 (fusion alpha + reference-copy penalty) and H3 (novel prior,
blend alpha with protocol-fixed N=50) on CIRR Val only, then dump the configs.

Protocol (zero PinPoint leakage)
--------------------------------
1. CIRR Val queries (first ``--max-queries``) + the full 2,297-image CIRR Val
   gallery are downloaded from ``royokong/cirr_val`` / ``royokong/cirr_imgs``.
2. Stage 1 (MMRet-large) retrieves Top-50 from the CIRR gallery.
3. H3: Qwen3-VL-2B-Instruct writes a target proxy, MMRet-large encodes it,
   proxy Top-50 is RRF-merged with the Stage-1 Top-50.
4. Stage 2: Qwen3-VL-2B-Instruct scores the merged pool (the "Qwen" signal),
   Qwen3-VL-Reranker-2B scores the base Top-50 and the novel proxy candidates
   (the H4 / novel signal), exactly like the PinPoint runs.
5. All hyper-parameters are selected on CIRR Val by mAP@10.

The resulting ``cirr_full_tuning.json`` is consumed by
``experiments/scripts/apply_cirr_params.py`` to produce zero-shot PinPoint runs.

Usage (Colab L4):
    python experiments/scripts/tune_cirr_full.py \
        --work-dir /content/cirr_full --max-queries 150 --backend vllm
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO / "stage-2-reranker"))
sys.path.insert(0, str(SCRIPT_DIR))

from config import (  # noqa: E402
    RERANKER_INSTRUCT_ID,
    RERANKER_PRIMARY_ID,
    STAGE1_MODEL_ID,
)
from rerank_engine import (  # noqa: E402
    MultimodalRerankerEngine,
    get_peak_vram_mb,
    load_pil_rgb,
)

VLM_ID = RERANKER_INSTRUCT_ID
RRF_K = 60
PROXY_PROMPT = (
    "Edit instruction: {instruction}\n"
    "Describe the desired target image in one concise visual caption (under 35 words) "
    "incorporating all requested edits and excluding forbidden elements."
)


# ---------------------------------------------------------------------------
# Small numeric helpers (same definitions as the PinPoint offline sweeps)
# ---------------------------------------------------------------------------
def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(arr.std())
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


def _rank_pct(scores: np.ndarray, items: list[str]) -> np.ndarray:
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


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Data / image helpers
# ---------------------------------------------------------------------------
def _save_jpeg(pil_img, out_path: Path, max_edge: int = 336) -> None:
    from PIL import Image

    if out_path.exists():
        return
    img = pil_img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        sc = max_edge / max(w, h)
        img = img.resize(
            (max(28, int(round(w * sc))), max(28, int(round(h * sc)))),
            Image.Resampling.BICUBIC,
        )
    img.save(out_path, format="JPEG", quality=85)


def load_or_fetch_cirr(work_dir: Path, max_queries: int) -> tuple[list[dict[str, Any]], Path, list[str]]:
    """Download CIRR Val queries + the full Val gallery once, then cache metadata."""
    meta_path = work_dir / "cirr_queries.json"
    img_dir = work_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if payload.get("queries"):
            return payload["queries"][:max_queries], img_dir, payload["image_ids"]

    from datasets import load_dataset

    print("[CIRR] fetching royokong/cirr_val ...", flush=True)
    val_q = load_dataset("royokong/cirr_val", split="val")
    raw_queries: list[dict[str, Any]] = []
    for idx, ex in enumerate(val_q):
        if len(raw_queries) >= max_queries:
            break
        ref_id = str(ex["candidate_id"])
        tgt_id = str(ex["target_id"])
        grp = [str(x) for x in ex["group"] if str(x) != ref_id]
        if tgt_id not in grp:
            grp = [tgt_id] + grp
        raw_queries.append(
            {
                "query_id": f"cirr_{idx:05d}",
                "reference": ref_id,
                "instruction": str(ex["caption"]).strip(),
                "positive": tgt_id,
                "group": grp,
            }
        )

    print("[CIRR] fetching royokong/cirr_imgs (val) ...", flush=True)
    val_imgs = load_dataset("royokong/cirr_imgs", split="val")
    saved_ids: set[str] = set()
    for row in val_imgs:
        iid = str(row["id"])
        _save_jpeg(row["img"], img_dir / f"{iid}.jpg")
        saved_ids.add(iid)
    image_ids = sorted(saved_ids)
    print(f"[CIRR] gallery images: {len(image_ids):,}", flush=True)

    queries = [
        q
        for q in raw_queries
        if q["reference"] in saved_ids and q["positive"] in saved_ids
    ]
    _write_json(meta_path, {"source": "royokong/cirr_val+cirr_imgs", "queries": queries, "image_ids": image_ids})
    return queries, img_dir, image_ids


def _load_pil(path: Path):
    try:
        return load_pil_rgb(path)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# MMRet-large embeddings / retrieval
# ---------------------------------------------------------------------------
def _extract_feats(output: Any):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


def _repair_position_ids(model: Any) -> None:
    import torch

    for module_path in ("vision_model.embeddings", "text_model.embeddings"):
        submod = model
        for attr in module_path.split("."):
            submod = getattr(submod, attr, None)
            if submod is None:
                break
        if submod is not None and hasattr(submod, "position_ids"):
            buf = submod.position_ids
            expected = torch.arange(buf.shape[-1], dtype=buf.dtype, device=buf.device).expand_as(buf)
            if not torch.equal(buf, expected):
                buf.copy_(expected)


def embed_gallery(img_dir: Path, image_ids: list[str], cache: Path) -> np.ndarray:
    if cache.exists():
        emb = np.load(cache)
        if emb.shape[0] == len(image_ids):
            print(f"[MMRet] loaded gallery embeddings {emb.shape}", flush=True)
            return emb

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(STAGE1_MODEL_ID)
    model = CLIPModel.from_pretrained(STAGE1_MODEL_ID, dtype=dtype).to(device).eval()
    _repair_position_ids(model)

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(image_ids), 64):
            batch = image_ids[start : start + 64]
            pils = [_load_pil(img_dir / f"{iid}.jpg") for iid in batch]
            kept = [(iid, im) for iid, im in zip(batch, pils) if im is not None]
            if not kept:
                continue
            inp = processor(images=[im for _, im in kept], return_tensors="pt").to(device)
            feats = _extract_feats(model.get_image_features(pixel_values=inp["pixel_values"].to(dtype))).float()
            arr = feats.cpu().numpy()
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            # Missing images get a zero vector (never retrieved).
            full = np.zeros((len(batch), arr.shape[1]), dtype=np.float32)
            pos = {iid: i for i, (iid, _) in enumerate(kept)}
            for j, iid in enumerate(batch):
                if iid in pos:
                    full[j] = arr[pos[iid]]
            chunks.append(full)
            if start % 512 == 0:
                print(f"  embedded {min(start + 64, len(image_ids)):,}/{len(image_ids):,}", flush=True)

    emb = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(cache, emb)
    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb


def embed_texts(texts: list[str], cache: Path) -> np.ndarray:
    if cache.exists():
        emb = np.load(cache)
        if emb.shape[0] == len(texts):
            return emb

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(STAGE1_MODEL_ID)
    model = CLIPModel.from_pretrained(STAGE1_MODEL_ID, dtype=dtype).to(device).eval()
    _repair_position_ids(model)

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            inp = processor(text=texts[start : start + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            feats = _extract_feats(model.get_text_features(**inp)).float()
            chunks.append(feats.cpu().numpy())
    emb = np.concatenate(chunks, axis=0).astype(np.float32)
    np.save(cache, emb)
    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb


def encode_query_vectors(
    queries: list[dict[str, Any]],
    image_ids: list[str],
    gallery_emb: np.ndarray,
    text_emb: np.ndarray,
) -> np.ndarray:
    idx = {iid: i for i, iid in enumerate(image_ids)}
    out = np.empty((len(queries), gallery_emb.shape[1]), dtype=np.float32)
    for i, q in enumerate(queries):
        v = gallery_emb[idx[q["reference"]]] + text_emb[i]
        out[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    return out


def topk_from_emb(q_vecs: np.ndarray, gallery_emb: np.ndarray, image_ids: list[str], k: int) -> dict[str, dict[str, Any]]:
    scores = q_vecs @ gallery_emb.T
    out: dict[str, dict[str, Any]] = {}
    for i in range(scores.shape[0]):
        order = np.argsort(-scores[i], kind="stable")[:k]
        out[str(i)] = {
            "retrieved_items": [image_ids[j] for j in order],
            "scores": [float(scores[i, j]) for j in order],
        }
    return out


# ---------------------------------------------------------------------------
# H3 proxy generation / encoding
# ---------------------------------------------------------------------------
def generate_proxies(
    queries: list[dict[str, Any]],
    img_dir: Path,
    cache: Path,
    batch_size: int = 8,
    max_new_tokens: int = 45,
) -> dict[str, str]:
    if cache.exists():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if all(q["query_id"] in cached for q in queries):
            print(f"[H3] loaded {len(cached):,} cached proxies", flush=True)
            return cached

    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proxies: dict[str, str] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    pending = [q for q in queries if q["query_id"] not in proxies]
    if not pending:
        return proxies

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device == "cuda" else torch.float32
    )
    processor = AutoProcessor.from_pretrained(VLM_ID, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM_ID, torch_dtype=dtype, device_map="auto" if device == "cuda" else None, trust_remote_code=True
    ).eval()

    with torch.inference_mode():
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            msgs = []
            for q in chunk:
                content = [{"type": "image", "image": str(img_dir / f"{q['reference']}.jpg")}]
                content.append({"type": "text", "text": PROXY_PROMPT.format(instruction=q["instruction"])})
                msgs.append([{"role": "user", "content": content}])
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            images, videos, _ = process_vision_info(msgs, return_video_kwargs=True)
            inputs = processor(text=texts, images=images, videos=videos, padding=True, return_tensors="pt").to(device)
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            generated = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            for q, gen in zip(chunk, generated):
                proxies[q["query_id"]] = gen.strip() or q["instruction"]
            _write_json(cache, proxies)
            print(f"  proxies {min(start + batch_size, len(pending)):,}/{len(pending):,}", flush=True)

    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    return proxies


def encode_proxies(
    queries: list[dict[str, Any]],
    proxies: dict[str, str],
    image_ids: list[str],
    gallery_emb: np.ndarray,
    cache: Path,
) -> np.ndarray:
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(queries):
            return arr

    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(STAGE1_MODEL_ID)
    model = CLIPModel.from_pretrained(STAGE1_MODEL_ID, dtype=dtype).to(device).eval()
    _repair_position_ids(model)
    idx = {iid: i for i, iid in enumerate(image_ids)}
    texts = [proxies.get(q["query_id"]) or q["instruction"] for q in queries]

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            inp = processor(text=texts[start : start + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            chunks.append(_extract_feats(model.get_text_features(**inp)).float().cpu().numpy())
        text_vecs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, gallery_emb.shape[1]), dtype=np.float32)

    out = np.empty_like(text_vecs)
    for i, q in enumerate(queries):
        v = gallery_emb[idx[q["reference"]]] + text_vecs[i]
        out[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    np.save(cache, out)
    del model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def rrf_merge(base_items: list[str], proxy_items: list[str], k: int = RRF_K, top_n: int = 50) -> tuple[list[str], dict[str, float]]:
    scores: dict[str, float] = {}
    for rank, sig in enumerate(base_items, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    for rank, sig in enumerate(proxy_items, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    merged = [sig for sig, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]]
    return merged, scores


def pool_for(merged: list[str], base_items: list[str], inject: int, top_k: int = 50) -> list[str]:
    if inject >= top_k:
        return merged
    base_set = set(base_items)
    kept: list[str] = []
    injected = 0
    for sig in merged:
        if sig not in base_set:
            if injected >= inject:
                continue
            injected += 1
        kept.append(sig)
    return kept[:top_k]


# ---------------------------------------------------------------------------
# Stage-2 scoring
# ---------------------------------------------------------------------------
def score_queries(
    engine: MultimodalRerankerEngine,
    queries: list[dict[str, Any]],
    img_dir: Path,
    items_by_qid: dict[str, list[str]],
    cache: Path,
    desc: str,
    queries_per_batch: int = 16,
    return_logits: bool = False,
) -> dict[str, dict[str, float]]:
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        if all(
            q["query_id"] in raw and set(raw[q["query_id"]]) == set(items_by_qid[q["query_id"]])
            for q in queries
        ):
            print(f"[stage2:{desc}] loaded {len(raw):,} cached queries", flush=True)
            return raw

    out: dict[str, dict[str, float]] = {}
    if cache.exists():
        try:
            out = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    pending = [
        q for q in queries
        if q["query_id"] not in out or set(out[q["query_id"]]) != set(items_by_qid[q["query_id"]])
    ]
    print(f"[stage2:{desc}] scoring {len(pending):,}/{len(queries):,} queries", flush=True)

    for start in range(0, len(pending), queries_per_batch):
        chunk = pending[start : start + queries_per_batch]
        with ThreadPoolExecutor(max_workers=8) as loader:
            futs = {}
            for q in chunk:
                qid = q["query_id"]
                q_img = loader.submit(_load_pil, img_dir / f"{q['reference']}.jpg")
                c_imgs = [loader.submit(_load_pil, img_dir / f"{sig}.jpg") for sig in items_by_qid[qid]]
                futs[qid] = (q_img, c_imgs)
            bundles, meta = [], []
            for q in chunk:
                qid = q["query_id"]
                q_img, c_futs = futs[qid]
                q_pil = q_img.result()
                c_pils = [f.result() for f in c_futs]
                if q_pil is None:
                    out[qid] = {sig: -20.0 for sig in items_by_qid[qid]}
                    continue
                bundles.append(([q_pil], q["instruction"], c_pils))
                meta.append(qid)
        if bundles:
            scored = engine.score_queries_superbatch(bundles)
            for qid, (logits, probs) in zip(meta, scored):
                vals = logits if return_logits else probs
                out[qid] = {sig: float(v) for sig, v in zip(items_by_qid[qid], vals)}
        _write_json(cache, out)
        done = min(start + queries_per_batch, len(pending))
        if done % (queries_per_batch * 4) == 0 or done == len(pending):
            print(f"  {desc} {done:,}/{len(pending):,}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def eval_order_metrics(items: list[str], rel: np.ndarray, order: list[int]) -> tuple[float, float, float]:
    return (
        _ap_at_k(order, rel, 1),
        _ap_at_k(order, rel, 10),
        _recall_at_k(order, rel, 50),
    )


def tune_h4(
    base_items_by_qid: dict[str, list[str]],
    s1_by_qid: dict[str, dict[str, float]],
    s2_by_qid: dict[str, dict[str, float]],
    refsim_by_qid: dict[str, dict[str, float]],
    positive_by_qid: dict[str, str],
) -> dict[str, Any]:
    qids = list(base_items_by_qid)
    alphas = np.round(np.arange(0.20, 0.901, 0.05), 3)
    taus = [0.80, 0.85, 0.86, 0.90, 0.95]
    lams = [0.0, 0.1, 0.2, 0.3]

    best: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for alpha in alphas:
        for tau in taus:
            for lam in lams:
                aps, r50s, ap1s = [], [], []
                for qid in qids:
                    items = base_items_by_qid[qid]
                    s1 = np.array([s1_by_qid[qid][s] for s in items], dtype=np.float64)
                    s2 = np.array([s2_by_qid[qid][s] for s in items], dtype=np.float64)
                    ref = np.array([refsim_by_qid[qid][s] for s in items], dtype=np.float64)
                    fused = (1.0 - alpha) * _zscore(s1) + alpha * _zscore(s2)
                    fused = fused - lam * np.maximum(0.0, ref - tau)
                    order = list(np.argsort(-fused, kind="stable"))
                    rel = np.array([s == positive_by_qid[qid] for s in items], dtype=np.int64)
                    ap1, ap10, r50 = eval_order_metrics(items, rel, order)
                    ap1s.append(ap1)
                    aps.append(ap10)
                    r50s.append(r50)
                row = {
                    "alpha": float(alpha),
                    "tau": float(tau),
                    "lam": float(lam),
                    "map1": float(np.mean(ap1s)),
                    "map10": float(np.mean(aps)),
                    "r50": float(np.mean(r50s)),
                }
                rows.append(row)
                if best is None or (row["map10"], row["r50"]) > (best["map10"], best["r50"]):
                    best = row
    rows.sort(key=lambda r: (r["map10"], r["r50"]), reverse=True)
    return {"best": best, "top10": rows[:10], "grid_size": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/cirr_full"))
    ap.add_argument("--max-queries", type=int, default=150)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--queries-per-batch", type=int, default=16)
    ap.add_argument("--proxy-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=45)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    queries, img_dir, image_ids = load_or_fetch_cirr(args.work_dir, args.max_queries)
    print(f"[CIRR] {len(queries)} queries, {len(image_ids)} gallery images", flush=True)

    gallery_emb = embed_gallery(img_dir, image_ids, args.work_dir / "gallery_emb.npy")
    text_emb = embed_texts([q["instruction"] for q in queries], args.work_dir / "text_emb.npy")
    q_vecs = encode_query_vectors(queries, image_ids, gallery_emb, text_emb)

    stage1_path = args.work_dir / "stage1_top50.json"
    if stage1_path.exists():
        stage1_raw = json.loads(stage1_path.read_text(encoding="utf-8"))
    else:
        stage1_raw = topk_from_emb(q_vecs, gallery_emb, image_ids, args.top_k)
        _write_json(stage1_path, stage1_raw)
    base_by_qid = {
        q["query_id"]: stage1_raw[str(i)]["retrieved_items"] for i, q in enumerate(queries)
    }
    s1_base_by_qid = {
        q["query_id"]: dict(zip(stage1_raw[str(i)]["retrieved_items"], stage1_raw[str(i)]["scores"]))
        for i, q in enumerate(queries)
    }
    print("[stage1] done", flush=True)

    proxies = generate_proxies(
        queries, img_dir, args.work_dir / "proxies.json",
        batch_size=args.proxy_batch_size, max_new_tokens=args.max_new_tokens,
    )
    proxy_vecs = encode_proxies(queries, proxies, image_ids, gallery_emb, args.work_dir / "proxy_vecs.npy")
    proxy_raw = topk_from_emb(proxy_vecs, gallery_emb, image_ids, args.top_k)
    _write_json(args.work_dir / "proxy_top50.json", proxy_raw)
    proxy_by_qid = {q["query_id"]: proxy_raw[str(i)]["retrieved_items"] for i, q in enumerate(queries)}

    # Stage 2a: Reranker scores the base Top-50.  H3 on PinPoint uses the pure
    # stage-2 order as the base side of RRF (same set, different order), so we
    # need these scores before building the pool.
    engine = MultimodalRerankerEngine(
        model_id=RERANKER_PRIMARY_ID, model_mode="reranker", backend=args.backend, batch_size=args.batch_size
    )
    print(f"[stage2:reranker] backend={engine.active_backend}", flush=True)
    rerank_base_by_qid = score_queries(
        engine, queries, img_dir, base_by_qid, args.work_dir / "reranker_base_scores.json",
        "reranker-base", args.queries_per_batch, return_logits=True,
    )

    base_order_by_qid = {
        qid: sorted(base_by_qid[qid], key=lambda s: -rerank_base_by_qid[qid][s])
        for qid in base_by_qid
    }

    merged_by_qid: dict[str, list[str]] = {}
    rrf_by_qid: dict[str, dict[str, float]] = {}
    for q in queries:
        qid = q["query_id"]
        merged, rrf_scores = rrf_merge(base_order_by_qid[qid], proxy_by_qid[qid], top_n=args.top_k)
        merged_by_qid[qid] = merged
        rrf_by_qid[qid] = rrf_scores
    _write_json(args.work_dir / "pool_rrf.json", merged_by_qid)
    print("[RRF] done", flush=True)

    # Stage 2b: Reranker scores the novel proxy candidates.
    novel_by_qid = {
        qid: [s for s in merged_by_qid[qid] if s not in set(base_by_qid[qid])] for qid in merged_by_qid
    }
    rerank_novel_by_qid = score_queries(
        engine, queries, img_dir, novel_by_qid, args.work_dir / "reranker_novel_scores.json",
        "reranker-novel", args.queries_per_batch, return_logits=True,
    )
    engine.close()
    gc.collect()

    # Stage 2c: Instruct scores the merged pool (the "Qwen" signal).
    engine = MultimodalRerankerEngine(
        model_id=VLM_ID, model_mode="instruct", backend=args.backend, batch_size=args.batch_size
    )
    print(f"[stage2:instruct] backend={engine.active_backend}", flush=True)
    qwen_by_qid = score_queries(
        engine, queries, img_dir, merged_by_qid, args.work_dir / "instruct_pool_scores.json",
        "instruct-pool", args.queries_per_batch,
    )
    engine.close()
    gc.collect()

    # Reference-copy similarity for every base candidate.
    idx = {iid: i for i, iid in enumerate(image_ids)}
    refsim_by_qid: dict[str, dict[str, float]] = {}
    for q in queries:
        qid = q["query_id"]
        ref_vec = gallery_emb[idx[q["reference"]]]
        refsim_by_qid[qid] = {
            s: float(np.dot(gallery_emb[idx[s]], ref_vec)) for s in base_by_qid[qid]
        }

    positive_by_qid = {q["query_id"]: q["positive"] for q in queries}

    # H4 grid.
    h4 = tune_h4(base_by_qid, s1_base_by_qid, rerank_base_by_qid, refsim_by_qid, positive_by_qid)
    print(f"[H4] best: {json.dumps(h4['best'])}", flush=True)

    # H3 grids.
    h3 = tune_h3_v2(
        merged_by_qid, base_by_qid, s1_base_by_qid, qwen_by_qid, rrf_by_qid,
        rerank_base_by_qid, rerank_novel_by_qid, refsim_by_qid, positive_by_qid, h4["best"],
    )
    print(f"[H3] best pure: {json.dumps(h3['best_pure'])}", flush=True)
    print(f"[H3] best self: {json.dumps(h3['best_self'])}", flush=True)
    print(f"[H3] best blend: {json.dumps(h3['best_blend'])}", flush=True)

    payload = {
        "dataset": "CIRR Val (royokong/cirr_val + royokong/cirr_imgs)",
        "protocol": "hyper-parameters selected on CIRR Val only; PinPoint is never read",
        "num_queries": len(queries),
        "num_gallery_images": len(image_ids),
        "top_k": args.top_k,
        "h4": h4,
        "h3": h3,
        "peak_vram_mb": get_peak_vram_mb(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    _write_json(args.work_dir / "cirr_full_tuning.json", payload)
    print(f"\nwrote {args.work_dir / 'cirr_full_tuning.json'}", flush=True)
    print("CIRR_FULL_TUNING_DONE", flush=True)


def tune_h3_v2(
    merged_by_qid: dict[str, list[str]],
    base_by_qid: dict[str, list[str]],
    s1_base_by_qid: dict[str, dict[str, float]],
    qwen_by_qid: dict[str, dict[str, float]],
    rrf_by_qid: dict[str, dict[str, float]],
    rerank_base_by_qid: dict[str, dict[str, float]],
    rerank_novel_by_qid: dict[str, dict[str, float]],
    refsim_by_qid: dict[str, dict[str, float]],
    positive_by_qid: dict[str, str],
    h4_best: dict[str, Any],
) -> dict[str, Any]:
    qids = list(merged_by_qid)
    # N=50 is fixed by the experiment protocol; only blend/prior parameters are tuned here.
    injects = [50]
    priors = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    alphas = np.round(np.arange(0.0, 1.0001, 0.02), 4)

    pools = {
        inject: {qid: pool_for(merged_by_qid[qid], base_by_qid[qid], inject) for qid in qids}
        for inject in injects
    }

    # Per-query static pieces.
    static: dict[str, dict[str, Any]] = {}
    for qid in qids:
        base_items = base_by_qid[qid]
        s1 = np.array([s1_base_by_qid[qid][s] for s in base_items], dtype=np.float64)
        s2b = np.array([rerank_base_by_qid[qid][s] for s in base_items], dtype=np.float64)
        ref = np.array([refsim_by_qid[qid][s] for s in base_items], dtype=np.float64)
        fused = (1.0 - h4_best["alpha"]) * _zscore(s1) + h4_best["alpha"] * _zscore(s2b)
        fused = fused - h4_best["lam"] * np.maximum(0.0, ref - h4_best["tau"])
        static[qid] = {
            "base_h4": dict(zip(base_items, fused)),
            "base_set": set(base_items),
        }

    best_blend: dict[str, Any] | None = None
    best_self: dict[str, Any] | None = None
    best_pure: dict[str, Any] | None = None
    blend_rows: list[dict[str, Any]] = []
    self_rows: list[dict[str, Any]] = []
    pure_rows: list[dict[str, Any]] = []

    for inject in injects:
        for prior in priors:
            for alpha in alphas:
                aps, r50s, ap1s, nov10 = [], [], [], []
                for qid in qids:
                    items = pools[inject][qid]
                    rel = np.array([s == positive_by_qid[qid] for s in items], dtype=np.int64)
                    qwen = np.array([qwen_by_qid[qid][s] for s in items], dtype=np.float64)
                    q_pct = _rank_pct(qwen, items)
                    rrf = np.array([rrf_by_qid[qid].get(s, 0.0) for s in items], dtype=np.float64)
                    r_pct = _rank_pct(rrf, items)
                    # H4-plus signal: base uses the H4 score; novel uses 0.8*z2 - prior.
                    r2 = np.array(
                        [
                            rerank_base_by_qid[qid].get(
                                s, rerank_novel_by_qid.get(qid, {}).get(s, -20.0)
                            )
                            for s in items
                        ],
                        dtype=np.float64,
                    )
                    z2 = _zscore(r2)
                    base_h4 = static[qid]["base_h4"]
                    h = np.empty(len(items), dtype=np.float64)
                    for i, s in enumerate(items):
                        # Base: stored H4 score. Novel: 0.8*z(reranker logit) - prior.
                        h[i] = base_h4[s] if s in base_h4 else 0.8 * z2[i] - prior
                    h_pct = _rank_pct(h, items)
                    final = alpha * q_pct + (1.0 - alpha) * h_pct
                    order = list(np.argsort(-final, kind="stable"))
                    ap1, ap10, r50 = eval_order_metrics(items, rel, order)
                    ap1s.append(ap1)
                    aps.append(ap10)
                    r50s.append(r50)
                    nov10.append(sum(1 for i in order[:10] if items[i] not in static[qid]["base_set"]))
                row = {
                    "inject": inject, "prior": float(prior), "alpha": float(alpha),
                    "map1": float(np.mean(ap1s)), "map10": float(np.mean(aps)),
                    "r50": float(np.mean(r50s)), "novel_in_top10": float(np.mean(nov10)),
                }
                blend_rows.append(row)
                if best_blend is None or (row["map10"], row["r50"]) > (best_blend["map10"], best_blend["r50"]):
                    best_blend = row

        # Self-contained H3: RRF rank + Qwen rank.
        for alpha in alphas:
            aps, r50s, ap1s = [], [], []
            for qid in qids:
                items = pools[inject][qid]
                rel = np.array([s == positive_by_qid[qid] for s in items], dtype=np.int64)
                qwen = np.array([qwen_by_qid[qid][s] for s in items], dtype=np.float64)
                q_pct = _rank_pct(qwen, items)
                rrf = np.array([rrf_by_qid[qid].get(s, 0.0) for s in items], dtype=np.float64)
                r_pct = _rank_pct(rrf, items)
                final = alpha * q_pct + (1.0 - alpha) * r_pct
                order = list(np.argsort(-final, kind="stable"))
                ap1, ap10, r50 = eval_order_metrics(items, rel, order)
                ap1s.append(ap1)
                aps.append(ap10)
                r50s.append(r50)
            row = {
                "inject": inject, "alpha": float(alpha),
                "map1": float(np.mean(ap1s)), "map10": float(np.mean(aps)), "r50": float(np.mean(r50s)),
            }
            self_rows.append(row)
            if best_self is None or (row["map10"], row["r50"]) > (best_self["map10"], best_self["r50"]):
                best_self = row

        # Pure H3: Qwen only, with the protocol-fixed N=50 pool.
        aps, r50s, ap1s = [], [], []
        for qid in qids:
            items = pools[inject][qid]
            rel = np.array([s == positive_by_qid[qid] for s in items], dtype=np.int64)
            qwen = np.array([qwen_by_qid[qid][s] for s in items], dtype=np.float64)
            order = list(np.argsort(-qwen, kind="stable"))
            ap1, ap10, r50 = eval_order_metrics(items, rel, order)
            ap1s.append(ap1)
            aps.append(ap10)
            r50s.append(r50)
        row = {
            "inject": inject, "alpha": 1.0,
            "map1": float(np.mean(ap1s)), "map10": float(np.mean(aps)), "r50": float(np.mean(r50s)),
        }
        pure_rows.append(row)
        if best_pure is None or (row["map10"], row["r50"]) > (best_pure["map10"], best_pure["r50"]):
            best_pure = row

    blend_rows.sort(key=lambda r: (r["map10"], r["r50"]), reverse=True)
    self_rows.sort(key=lambda r: (r["map10"], r["r50"]), reverse=True)
    return {
        "best_pure": best_pure,
        "best_self": best_self,
        "best_blend": best_blend,
        "top10_pure": pure_rows,
        "top10_self": self_rows[:10],
        "top10_blend": blend_rows[:10],
    }


if __name__ == "__main__":
    main()
