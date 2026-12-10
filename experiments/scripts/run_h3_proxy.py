"""Direction 3 (L4 24GB): Stage 1.5 VLM Target Proxy that lifts Recall@50 on hard queries.

Runs on **all 7,635 PinPoint queries by default** (`--scope all`) because the CodaBench input only
contains reference image(s) + instruction text — the `Multi-Image` / `Negation` label is
annotation-only and unavailable at inference time. `--scope routed` optionally limits inference
to a label-free query router; `--scope all` is the full submission-compatible path. Injection
depth is fixed at N=50 by the experiment protocol.

Per query:
  A. Qwen3-VL-2B-Instruct writes a ~35-token description of the *target* image (batched generation).
  B. MMRet-large text encoder embeds that proxy together with the mean embedding of the reference
     image(s), exactly like `indexer.py::encode_query` (`sum(mean(img), text)`, normalised once);
     FAISS searches the existing 109,597-image index (no re-indexing).
  C. RRF merge of the Stage 1 Top-50 and the Proxy Top-50 -> a recall-enriched Top-50 pool.
  D. Qwen3-VL-2B-Instruct re-scores that pool (yes/no logit) through the shared vLLM engine; the
     untouched queries keep the base Top-50 (`--base pure|fused_h4`).

Fixes vs. the first draft:
1. Every gallery candidate the proxy step introduces lies *outside* `stage2_images_336.tar` (that
   tar covers only the 1,237 query images + the 56,533 Stage-1 candidates), so those images are
   downloaded and resized to 336px on demand, bounded by the inject cap, instead of silently
   receiving `-1e9` and never being able to appear.
2. Re-scoring goes through `MultimodalRerankerEngine.score_queries_superbatch` (one batched
   1-token generation per chunk, prefix cache) instead of a hand-rolled HF loop with batch=10.
3. Proxy generation is batched (left-padded) instead of one generate() call per query.
4. `proxy_coverage.json` records coverage, pool growth and novel-candidate counts; the RRF-only
   ranking is exported too, so the recall gain of the proxy step is measurable on its own.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoProcessor, CLIPModel, CLIPProcessor, Qwen3VLForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DEFAULT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_DEFAULT / "stage-2-reranker"))

from colab_assets import ensure_images, resolve_img  # noqa: E402
from eval_utils import _to_list, export_pinpoint_results, normalize_qid  # noqa: E402
from rerank_engine import MultimodalRerankerEngine, get_peak_vram_mb  # noqa: E402
from routing import is_routed_hard  # noqa: E402

VLM_ID = "Qwen/Qwen3-VL-2B-Instruct"
MMRET_ID = "JUNJIE99/MMRet-large"
COMBINED_PARAMS = 427_616_513 + 2_128_000_000
IS_COLAB = Path("/content").exists()

# Routing lives in `routing.py` (torch-free) so `preflight_h3.py` measures the same scope.


BASE_TOP50 = {
    "pure": Path("stage-2-reranker/eval_results/stage2_pure_rerank/top50.json"),
    "fused_h4": Path("experiments/exp_h4_cirr_tuned/top50.json"),
}

PROXY_PROMPT = (
    "Edit instruction: {instruction}\n"
    "Describe the desired target image in one concise visual caption (under 35 words) "
    "incorporating all requested edits and excluding forbidden elements."
)


def _load_pil(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception:
        return None


def ensure_assets(repo_dir: Path, img_dir: Path) -> tuple[Path, Path, Path]:
    tar_path = repo_dir / "stage-2-reranker" / "cache" / "stage2_images_336.tar"
    faiss_path = repo_dir / "stage-1-MMRet-large" / "cache" / "gallery.faiss"
    meta_path = repo_dir / "stage-1-MMRet-large" / "cache" / "gallery_meta.json"
    if not (tar_path.exists() and faiss_path.exists() and meta_path.exists()):
        print("Downloading heavy cache (faiss + images tar) from hdhphat2421/cs419-pinpoint ...")
        snapshot_download("hdhphat2421/cs419-pinpoint", repo_type="dataset", local_dir=str(repo_dir))

    marker = img_dir / ".unpacked_ok"
    if not marker.exists():
        img_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {tar_path} -> {img_dir} ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(img_dir)
        marker.write_text("ok", encoding="utf-8")
    return tar_path, faiss_path, meta_path


def generate_proxies(
    rows: list[dict[str, Any]],
    img_dir: Path,
    cache_path: Path,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, str]:
    proxies: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = [r for r in rows if normalize_qid(r["query_id"]) not in proxies]
    if not pending:
        print("All target proxies already cached.")
        return proxies

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    processor = AutoProcessor.from_pretrained(VLM_ID, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM_ID,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    ).eval()

    with torch.inference_mode():
        for start in tqdm(range(0, len(pending), batch_size), desc="Generating target proxies"):
            chunk = pending[start : start + batch_size]
            msgs_batch: list[list[dict[str, Any]]] = []
            for r in chunk:
                content: list[dict[str, Any]] = []
                q1 = resolve_img(str(r["query_image_signature"]), img_dir)
                q2 = resolve_img(str(r.get("query_image_signature2") or ""), img_dir)
                if q1 is not None:
                    content.append({"type": "image", "image": str(q1)})
                if q2 is not None:
                    content.append({"type": "image", "image": str(q2)})
                content.append({"type": "text", "text": PROXY_PROMPT.format(instruction=r["instruction"])})
                msgs_batch.append([{"role": "user", "content": content}])

            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_batch]
            images, videos, _ = process_vision_info(msgs_batch, return_video_kwargs=True)
            inputs = processor(text=texts, images=images, videos=videos, padding=True, return_tensors="pt").to(device)
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            generated = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            for r, gen in zip(chunk, generated):
                qid = normalize_qid(r["query_id"])
                proxies[qid] = (gen.strip() or str(r["instruction"]))
            cache_path.write_text(json.dumps(proxies, indent=2), encoding="utf-8")

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return proxies


def generate_proxies_vllm(
    rows: list[dict[str, Any]],
    img_dir: Path,
    cache_path: Path,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, str]:
    """Caption target proxies through vLLM: one batched generate per chunk instead of per query.

    Same cache file/format as the HF path, so the two backends resume from each other.
    """
    from vllm import LLM, SamplingParams

    proxies: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = [r for r in rows if normalize_qid(r["query_id"]) not in proxies]
    if not pending:
        print("All target proxies already cached.")
        return proxies

    processor = AutoProcessor.from_pretrained(VLM_ID, trust_remote_code=True)
    llm = LLM(
        model=VLM_ID,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.55,
        dtype="bfloat16",
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    try:
        for start in tqdm(range(0, len(pending), batch_size), desc="Generating target proxies (vLLM)"):
            chunk = pending[start : start + batch_size]
            inputs: list[dict[str, Any]] = []
            for r in chunk:
                content: list[dict[str, Any]] = []
                images: list[Image.Image] = []
                for sig in (str(r["query_image_signature"]), str(r.get("query_image_signature2") or "")):
                    pil = _load_pil(resolve_img(sig, img_dir))
                    if pil is not None:
                        content.append({"type": "image", "image": sig})
                        images.append(pil)
                content.append({"type": "text", "text": PROXY_PROMPT.format(instruction=r["instruction"])})
                prompt_text = processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": images}})
            outputs = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
            for r, out in zip(chunk, outputs):
                qid = normalize_qid(r["query_id"])
                proxies[qid] = (out.outputs[0].text.strip() or str(r["instruction"]))
            cache_path.write_text(json.dumps(proxies, indent=2), encoding="utf-8")
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return proxies


def _extract_feats(output: Any) -> torch.Tensor:
    """Unwrap CLIP feature outputs exactly like stage-1 `utils.extract_features`."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


def _repair_position_ids(model: Any) -> None:
    """Re-init non-persistent CLIP `position_ids` buffers (transformers >= 5.x quirk).

    Stage 1 ships the same repair in `utils._repair_nonpersistent_position_ids`; without it a
    freshly-instantiated CLIP can hit an out-of-bounds lookup on CUDA.
    """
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


def encode_proxies(
    qids: list[str],
    proxies: dict[str, str],
    rows_by_qid: dict[str, dict[str, Any]],
    img_dir: Path,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode proxy captions in the Stage 1 embedding space (768-d, L2-normalised).

    Follows `stage-1-MMRet-large/indexer.py::encode_query` exactly: raw image features are
    mean-pooled, summed with the *raw* text features, and normalised **once** at the end.
    Pre-normalising the text first would re-weight the two modalities and put proxy vectors
    in a slightly different distribution than the gallery was indexed with.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(MMRET_ID)
    model = CLIPModel.from_pretrained(MMRET_ID, dtype=dtype).to(device).eval()
    _repair_position_ids(model)
    texts = [proxies.get(qid) or str(rows_by_qid[qid]["instruction"]) for qid in qids]

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inp = processor(text=texts[start : start + batch_size], padding=True, truncation=True, return_tensors="pt").to(device)
            feats = _extract_feats(model.get_text_features(**inp)).float()
            chunks.append(feats.cpu().numpy())
        text_vecs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 768), dtype=np.float32)

        unique_sigs = sorted(
            {
                sig
                for qid in qids
                for sig in (
                    str(rows_by_qid[qid]["query_image_signature"]),
                    str(rows_by_qid[qid].get("query_image_signature2") or ""),
                )
                if sig and sig.lower() not in ("none", "nan")
            }
        )
        img_vecs: dict[str, np.ndarray] = {}
        for start in range(0, len(unique_sigs), 64):
            batch_sigs = unique_sigs[start : start + 64]
            pils, kept_sigs = [], []
            for sig in batch_sigs:
                pil = _load_pil(resolve_img(sig, img_dir))
                if pil is not None:
                    pils.append(pil)
                    kept_sigs.append(sig)
            if not pils:
                continue
            inp = processor(images=pils, return_tensors="pt").to(device)
            feats = _extract_feats(model.get_image_features(pixel_values=inp["pixel_values"].to(dtype))).float()
            for sig, vec in zip(kept_sigs, feats.cpu().numpy()):
                img_vecs[sig] = vec
        for i, qid in enumerate(qids):
            row = rows_by_qid[qid]
            acc, count = np.zeros(text_vecs.shape[1], dtype=np.float32), 0
            for sig in (str(row["query_image_signature"]), str(row.get("query_image_signature2") or "")):
                if sig in img_vecs:
                    acc += img_vecs[sig]
                    count += 1
            if count:
                text_vecs[i] = text_vecs[i] + acc / count

        norms = np.linalg.norm(text_vecs, axis=1, keepdims=True)
        text_vecs = text_vecs / np.maximum(norms, 1e-12)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.ascontiguousarray(text_vecs, dtype=np.float32)


def register_webui_model(src_dir: Path, webui_models: Path, model_id: str) -> None:
    dst = webui_models / model_id
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("per_query_eval.parquet", "metrics_summary.json", "model_meta.json"):
        if (src_dir / name).exists():
            shutil.copy2(src_dir / name, dst / name)
    meta_path = dst / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["model_id"] = model_id
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def rrf_merge(s1_sigs: list[str], proxy_sigs: list[str], k: int = 60, top_n: int = 50) -> list[str]:
    scores: dict[str, float] = {}
    for rank, sig in enumerate(s1_sigs, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    for rank, sig in enumerate(proxy_sigs, start=1):
        scores[sig] = scores.get(sig, 0.0) + 1.0 / (k + rank)
    return [sig for sig, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]]


def main() -> None:
    parser = argparse.ArgumentParser(description="H3: Stage 1.5 target-proxy recall expansion.")
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/CS419_cir_pinpoint") if IS_COLAB else REPO_DEFAULT)
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/cir_pinpoint/exp_h3_proxy") if IS_COLAB else REPO_DEFAULT / "experiments" / "exp_h3_proxy",
    )
    parser.add_argument("--img-dir", type=Path, default=Path("/content/stage2_imgs") if IS_COLAB else REPO_DEFAULT / "stage-2-reranker" / "cache" / "stage2_imgs")
    parser.add_argument("--base", choices=["pure", "fused_h4"], default="pure")
    parser.add_argument(
        "--scope",
        choices=["all", "routed"],
        default="all",
        help="'all' = every query; 'routed' = label-free query router",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-queries", type=int, default=None, help="Optional cap for smoke tests")
    parser.add_argument("--proxy-batch-size", type=int, default=8)
    parser.add_argument(
        "--proxy-backend",
        choices=["auto", "vllm", "hf"],
        default="auto",
        help="caption generator: vLLM (batched, ~10x faster) with HF fallback on 'auto'",
    )
    parser.add_argument("--max-new-tokens", type=int, default=45)
    parser.add_argument("--queries-per-batch", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16, help="HF fallback batch size")
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    if args.top_k != 50:
        parser.error("H3 injection depth is fixed at N=50; --top-k must remain 50")
    inject_cap = 50

    t_start = time.perf_counter()
    args.drive_dir.mkdir(parents=True, exist_ok=True)
    tar_path, faiss_path, meta_path = ensure_assets(args.repo_dir, args.img_dir)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    gallery_sigs = [Path(p).stem for p in meta["relative_paths"]]
    index = faiss.read_index(str(faiss_path))

    gt_df = pd.read_parquet(args.repo_dir / "web-ui" / "data" / "pinpoint_licensed.parquet")
    raw_df = pd.read_parquet(args.repo_dir / "stage-2-reranker" / "eval_results" / "raw_stage2_top50.parquet")
    raw_by_qid = {normalize_qid(r["query_id"]): r for r in raw_df.to_dict(orient="records")}
    base_path = args.repo_dir / BASE_TOP50[args.base]
    base_top50: dict[str, Any] = json.loads(base_path.read_text(encoding="utf-8"))
    print(f"Base Top-50: {args.base} ({base_path})")

    rows = gt_df.to_dict(orient="records")
    if args.scope == "routed":
        rows = [r for r in rows if is_routed_hard(r)]
    rows.sort(
        key=lambda r: (
            str(r.get("query_image_signature") or ""),
            str(r.get("query_image_signature2") or ""),
            normalize_qid(r["query_id"]),
        )
    )
    if args.max_queries is not None:
        rows = rows[: args.max_queries]
    rows_by_qid = {normalize_qid(r["query_id"]): r for r in rows}
    qids = list(rows_by_qid.keys())
    print(f"Scope={args.scope}: {len(qids):,} queries to expand.")

    # 1. Target proxies (cache lives on Drive: a /content cache dies with the Colab session)
    proxy_cache = args.drive_dir / "target_proxies.json"
    t_proxy = time.perf_counter()
    if args.proxy_backend == "hf":
        proxies = generate_proxies(rows, args.img_dir, proxy_cache, args.proxy_batch_size, args.max_new_tokens)
    else:
        try:
            proxies = generate_proxies_vllm(rows, args.img_dir, proxy_cache, args.proxy_batch_size, args.max_new_tokens)
        except Exception as exc:
            if args.proxy_backend == "vllm":
                raise
            print(f"[H3] vLLM captioning unavailable ({exc}); falling back to HF (slow path).")
            proxies = generate_proxies(rows, args.img_dir, proxy_cache, args.proxy_batch_size, args.max_new_tokens)
    proxy_sec = time.perf_counter() - t_proxy

    # 2. Proxy vectors + FAISS Top-50 (no re-indexing of the gallery)
    t_enc = time.perf_counter()
    proxy_vecs = encode_proxies(qids, proxies, rows_by_qid, args.img_dir)
    _, proxy_idxs = index.search(proxy_vecs, args.top_k)
    encode_sec = time.perf_counter() - t_enc

    proxy_cands: dict[str, list[str]] = {}
    for qi, qid in enumerate(qids):
        proxy_cands[qid] = [gallery_sigs[int(ci)] for ci in proxy_idxs[qi] if ci >= 0]

    # 2b. Persist the proxy artefacts so later fusion/N experiments re-run on CPU at ~0 CU
    np.save(args.drive_dir / "proxy_fused_vecs.npy", proxy_vecs)
    (args.drive_dir / "proxy_search_top50.json").write_text(json.dumps(proxy_cands), encoding="utf-8")
    (args.drive_dir / "proxy_qids.json").write_text(json.dumps(qids), encoding="utf-8")

    # 3. RRF merge with the base Top-50; the user-fixed injection depth is N=50.
    merged_full: dict[str, list[str]] = {}
    novel_counts: list[int] = []
    for qid in qids:
        base_items = base_top50.get(qid, {}).get("retrieved_items", [])[: args.top_k]
        merged_full[qid] = rrf_merge(base_items, proxy_cands[qid], top_n=args.top_k)
        novel_counts.append(len(set(merged_full[qid]) - set(base_items)))

    def pool_for(qid: str, inject: int) -> list[str]:
        if inject >= args.top_k:
            return merged_full[qid]
        base_items = base_top50.get(qid, {}).get("retrieved_items", [])[: args.top_k]
        base_set = set(base_items)
        kept: list[str] = []
        injected = 0
        for sig in merged_full[qid]:
            if sig not in base_set:
                if injected >= inject:
                    continue
                injected += 1
            kept.append(sig)
        return kept[: args.top_k]

    print(f"Injection depth fixed by user: N={inject_cap}")
    pools: dict[str, list[str]] = {qid: pool_for(qid, inject_cap) for qid in qids}

    # 4. Make sure every pool candidate has a 336px image before scoring
    needed: set[str] = set()
    for qid in qids:
        row = rows_by_qid[qid]
        needed.add(str(row["query_image_signature"]))
        needed.add(str(row.get("query_image_signature2") or ""))
        needed.update(pools[qid])
    coverage = ensure_images(needed, args.img_dir, max_workers=args.workers, download=not args.no_download)
    print(f"Image coverage: {coverage['coverage_pct']}% ({coverage['missing']} missing of {coverage['requested_unique']:,}).")

    # 5. Preserve RRF-only predictions for analysis; they do not choose parameters.

    # 6. Re-score the pool with Qwen3-VL-2B-Instruct (yes/no logit) through the vLLM engine
    engine = MultimodalRerankerEngine(
        model_id=VLM_ID,
        model_mode="instruct",
        backend=args.backend,
        batch_size=args.batch_size,
    )
    param_report = engine.param_report
    backend_used = engine.active_backend

    ckpt_path = args.drive_dir / "rerank_scores_partial.json"
    rerank_scores: dict[str, list[float]] = {}
    if ckpt_path.exists():
        try:
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            rerank_scores = {
                qid: [float(x) for x in scores]
                for qid, scores in cached.items()
                if qid in rows_by_qid and len(scores) == len(pools[qid])
            }
            print(f"Resumed {len(rerank_scores):,}/{len(qids):,} re-scored queries from {ckpt_path}")
        except Exception as exc:
            print(f"[H3] ignoring unreadable rerank checkpoint ({exc})")
            rerank_scores = {}
    pending = [qid for qid in qids if qid not in rerank_scores]
    print(f"Re-scoring {len(pending):,} queries ({len(qids) - len(pending):,} already checkpointed)")
    t_rerank = time.perf_counter()
    for chunk_idx, start in enumerate(tqdm(range(0, len(pending), args.queries_per_batch), desc="Re-scoring RRF pools")):
        chunk_qids = pending[start : start + args.queries_per_batch]
        with ThreadPoolExecutor(max_workers=8) as loader:
            q_futs = {
                qid: (
                    loader.submit(_load_pil, resolve_img(str(rows_by_qid[qid]["query_image_signature"]), args.img_dir)),
                    loader.submit(_load_pil, resolve_img(str(rows_by_qid[qid].get("query_image_signature2") or ""), args.img_dir)),
                )
                for qid in chunk_qids
            }
            c_futs = {
                qid: [loader.submit(_load_pil, resolve_img(sig, args.img_dir)) for sig in pools[qid]]
                for qid in chunk_qids
            }
            bundles, meta_qids = [], []
            for qid in chunk_qids:
                f1, f2 = q_futs[qid]
                q_imgs = [im for im in (f1.result(), f2.result()) if im is not None]
                if not q_imgs:
                    rerank_scores[qid] = [0.0] * len(pools[qid])
                    continue
                bundles.append((q_imgs, str(rows_by_qid[qid]["instruction"]), [f.result() for f in c_futs[qid]]))
                meta_qids.append(qid)
        if not bundles:
            continue
        results = engine.score_queries_superbatch(bundles)
        for qid, (_, probs) in zip(meta_qids, results):
            rerank_scores[qid] = [float(p) for p in probs]
        if chunk_idx % 8 == 7:
            ckpt_path.write_text(json.dumps(rerank_scores), encoding="utf-8")
    ckpt_path.write_text(json.dumps(rerank_scores), encoding="utf-8")
    rerank_sec = time.perf_counter() - t_rerank

    peak_vram_mb = get_peak_vram_mb()
    engine.close()

    score_by_qid: dict[str, dict[str, float]] = {}
    for qid in qids:
        pool = pools[qid]
        sc = rerank_scores.get(qid, [0.0] * len(pool))
        score_by_qid[qid] = {sig: float(s) for sig, s in zip(pool, sc)}

    def build_predictions(use_rerank: bool) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {qid: dict(v) for qid, v in base_top50.items()}
        for qid in qids:
            pool = pools[qid]
            scores = (
                [score_by_qid[qid].get(sig, 0.0) for sig in pool]
                if use_rerank
                else [1.0 / (60 + rank) for rank in range(1, len(pool) + 1)]
            )
            order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
            out[qid] = {
                "retrieved_items": [pool[i] for i in order],
                "scores": [round(scores[i], 6) for i in order],
            }
        return out

    # 7. Export the fixed N=50 inference output. PinPoint labels are used only by the
    #    post-ranking metrics writer; no parameter is selected from those metrics.
    exp_dir = args.repo_dir / "experiments" / "exp_h3_proxy"
    webui_models = args.repo_dir / "web-ui" / "data" / "models"
    diagnostics = {
        "base": args.base,
        "scope": args.scope,
        "proxy_query_mode": "composed",
        "inject_cap": inject_cap,
        "parameter_selection_protocol": "N=50 fixed by user; no PinPoint parameter selection",
        "rerank_model_id": VLM_ID,
        "backend": backend_used,
        "param_audit": param_report,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "proxy_gen_sec": round(proxy_sec, 1),
        "encode_search_sec": round(encode_sec, 1),
        "rerank_sec": round(rerank_sec, 1),
        "mean_novel_candidates_in_pool": round(float(np.mean(novel_counts)) if novel_counts else 0.0, 2),
        "image_coverage": coverage,
    }

    n_dir = exp_dir / f"n{inject_cap:02d}"
    n_diag = {**diagnostics, "inject_cap": inject_cap}
    export_pinpoint_results(
        predictions=build_predictions(use_rerank=False),
        gt_df=gt_df,
        out_dir=n_dir / "rrf_only",
        model_id=f"exp_h3_proxy_n{inject_cap:02d}_rrf",
        display_name=f"H3 N={inject_cap} (RRF only, composed, base={args.base})",
        combined_params=COMBINED_PARAMS,
        peak_vram_mb=peak_vram_mb,
        avg_latency_ms_per_query=(proxy_sec + encode_sec) * 1000.0 / max(1, len(qids)),
        extra_meta={"diagnostics": n_diag},
    )
    summary = export_pinpoint_results(
        predictions=build_predictions(use_rerank=True),
        gt_df=gt_df,
        out_dir=n_dir,
        model_id=f"exp_h3_proxy_n{inject_cap:02d}",
        display_name=f"H3 N={inject_cap} ({args.scope}, composed, base={args.base})",
        combined_params=COMBINED_PARAMS,
        peak_vram_mb=peak_vram_mb,
        avg_latency_ms_per_query=(proxy_sec + encode_sec + rerank_sec) * 1000.0 / max(1, len(qids)),
        extra_meta={"diagnostics": n_diag},
    )
    pool_sizes = [len(pools[qid]) for qid in qids]
    print(
        f"N={inject_cap} fixed; mean pool={float(np.mean(pool_sizes)):.2f}; "
        f"PinPoint post-eval mAP@10={summary['splits'][0]['mAP@10']:.4f}"
    )
    register_webui_model(n_dir, webui_models, f"exp_h3_proxy_n{inject_cap:02d}")

    coverage_payload = {
        "scope": args.scope,
        "queries": len(qids),
        "proxies_generated": sum(1 for qid in qids if qid in proxies),
        "top_k": args.top_k,
        "proxy_query_mode": "composed",
        "inject_cap": inject_cap,
        "parameter_selection_protocol": "N=50 fixed by user; no PinPoint parameter selection",
        "mean_novel_candidates_in_pool": diagnostics["mean_novel_candidates_in_pool"],
        "queries_with_new_candidates": int(sum(1 for c in novel_counts if c > 0)),
        "image_coverage": coverage,
        "artifacts": [
            "target_proxies.json",
            "proxy_fused_vecs.npy",
            "proxy_search_top50.json",
            "proxy_qids.json",
        ],
        "timings_sec": {"proxy": diagnostics["proxy_gen_sec"], "encode_search": diagnostics["encode_search_sec"], "rerank": diagnostics["rerank_sec"]},
    }
    (exp_dir / "proxy_coverage.json").write_text(json.dumps(coverage_payload, indent=2), encoding="utf-8")

    drive_target = args.drive_dir / "exp_h3_proxy"
    if drive_target.resolve() != exp_dir.resolve():
        shutil.copytree(exp_dir, drive_target, dirs_exist_ok=True)
    else:
        print(f"Drive copy skipped: --drive-dir already is {exp_dir}")
    if hasattr(os, "sync"):
        os.sync()
    print(json.dumps(coverage_payload, indent=2))
    print("Direction 3 (Stage 1.5 Target Proxy) completed!")


if __name__ == "__main__":
    main()
