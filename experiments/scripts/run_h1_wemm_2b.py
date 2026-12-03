"""Direction 1 (A100-40GB / L4): All-In Stage 1 with tencent/WeMM-Embedding-2B.

- Encodes the 109,597-image gallery in 22 shards with Drive checkpoints.
- Encodes 7,635 interleaved queries (<img1>, optional <img2>, instruction).
- Searches Top-50 via FAISS IndexFlatIP (2048-d) and evaluates Matryoshka slices (1024, 512, 256-d).
- Exports standard PinPoint artifacts + Web UI Cách B directories.
- Use --pilot for a label-free check before the full run. Use transformers==5.2.0
  and qwen-vl-utils==0.0.14 for both runs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from huggingface_hub import model_info
from PIL import Image
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from eval_utils import export_pinpoint_results, normalize_qid  # noqa: E402

MODEL_ID = "tencent/WeMM-Embedding-2B"
CDN_TEMPLATE = "https://i.pinimg.com/736x/{s0}/{s1}/{s2}/{sig}.jpg"
SHARD_SIZE = 5000
TOP_K = 50
EMBEDDING_DIM = 2048
MATRYOSHKA_DIMS = (2048, 1024, 512, 256)
QUERY_COLUMNS = ("query_id", "query_image_signature", "query_image_signature2", "instruction")


def download_one(sig: str, out_dir: Path, session: requests.Session) -> tuple[str, Path | None]:
    dst = out_dir / f"{sig}.jpg"
    if dst.exists() and dst.stat().st_size > 0:
        return sig, dst
    url = CDN_TEMPLATE.format(s0=sig[:2], s1=sig[2:4], s2=sig[4:6], sig=sig)
    for _ in range(3):
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 200:
                with Image.open(io.BytesIO(r.content)) as image:
                    image.load()
                dst.write_bytes(r.content)
                return sig, dst
            if r.status_code in (404, 410):
                break
        except (OSError, ValueError, requests.RequestException):
            continue
    return sig, None


def download_batch(sigs: list[str], out_dir: Path, workers: int = 48) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)
    results: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for sig, path in ex.map(lambda s: download_one(s, out_dir, session), sigs):
            if path is not None:
                results[sig] = path
    return results


def require_images(sigs: list[str], directory: Path, description: str) -> dict[str, Path]:
    images = download_batch(sigs, directory)
    missing = [sig for sig in sigs if sig not in images]
    if missing:
        raise RuntimeError(f"{description}: {len(missing)}/{len(sigs)} images unavailable; examples: {missing[:12]}")
    return images


def validate_vectors(vectors: np.ndarray, count: int) -> None:
    if vectors.shape != (count, EMBEDDING_DIM) or vectors.dtype != np.float32:
        raise ValueError(f"Expected {count} float32 embeddings of size {EMBEDDING_DIM}, got {vectors.shape} {vectors.dtype}")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Embeddings contain invalid values or are not normalized")


def checkpoint_key(model_revision: str, items: list) -> dict[str, Any]:
    return {
        "encoder": f"{MODEL_ID}@{model_revision}:bf16:736x:v1",
        "versions": {name: version(name) for name in ("transformers", "qwen-vl-utils", "torch")},
        "inputs_sha256": hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest(),
    }


def load_checkpoint(path: Path, key: dict[str, Any], count: int) -> np.ndarray | None:
    manifest = path.with_suffix(".json")
    if not path.is_file() or not manifest.is_file():
        return None
    try:
        if json.loads(manifest.read_text(encoding="utf-8")) == key:
            vectors = np.load(path, allow_pickle=False)
            validate_vectors(vectors, count)
            return vectors
    except (OSError, EOFError, ValueError) as exc:
        print(f"Rebuilding {path.name}: {exc}")
    return None


def save_checkpoint(path: Path, key: dict[str, Any], vectors: np.ndarray) -> None:
    manifest = path.with_suffix(".json")
    manifest.unlink(missing_ok=True)
    with path.with_suffix(".npy.tmp").open("wb") as f:
        np.save(f, vectors, allow_pickle=False)
    path.with_suffix(".npy.tmp").replace(path)
    manifest.with_suffix(".json.tmp").write_text(json.dumps(key), encoding="utf-8")
    manifest.with_suffix(".json.tmp").replace(manifest)


def encode_messages_batch(
    messages_list: list[list[dict[str, Any]]],
    processor: Any,
    model: Any,
) -> np.ndarray:
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in messages_list
    ]
    images, videos, video_kwargs = process_vision_info(
        messages_list,
        image_patch_size=16,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    if videos is not None:
        videos, video_metadata = zip(*videos)
        videos, video_metadata = list(videos), list(video_metadata)
    else:
        video_metadata = None

    inputs = processor(
        text=texts,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        padding=True,
        return_tensors="pt",
        **(video_kwargs or {}),
    ).to("cuda")

    with torch.inference_mode():
        emb = model.embedding(**inputs)
        emb = F.normalize(emb.float(), p=2, dim=-1)
    return emb.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/CS419_cir_pinpoint"))
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/cir_pinpoint/exp_wemm_2b"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pilot", action="store_true", help="Check a small corpus and both query shapes without scoring labels")
    parser.add_argument("--revision", help="Hugging Face model commit to reuse from the pilot report")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

    run_dir = args.drive_dir / "pilot" if args.pilot else args.drive_dir
    shards_dir = run_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # PinPoint labels are opened only after inference.
    meta_path = args.repo_dir / "stage-1-MMRet-large" / "cache" / "gallery_meta.json"
    gt_path = args.repo_dir / "web-ui" / "data" / "pinpoint_licensed.parquet"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    corpus_sigs = [Path(p).stem for p in meta["relative_paths"]]
    query_df = pd.read_parquet(gt_path, columns=list(QUERY_COLUMNS))
    valid_second = query_df["query_image_signature2"].notna() & ~query_df["query_image_signature2"].isin(["", "None", "nan"])
    if args.pilot:
        corpus_sigs = corpus_sigs[:128]
        query_df = pd.concat([query_df[~valid_second].head(24), query_df[valid_second].head(24)])
    query_df = query_df.astype(object).where(query_df.notna(), None)
    rows = query_df.to_dict(orient="records")
    q_ids = [normalize_qid(row["query_id"]) for row in rows]
    query_images = sorted({
        sig for row in rows for sig in (row["query_image_signature"], row["query_image_signature2"])
        if isinstance(sig, str) and sig not in ("", "None", "nan")
    })
    print(f"Loaded {len(corpus_sigs):,} corpus signatures; {len(rows):,} queries need {len(query_images):,} distinct images.")

    # 2. Load WeMM-Embedding-2B
    revision = args.revision or model_info(MODEL_ID).sha
    if not revision:
        raise RuntimeError(f"Could not resolve a model revision for {MODEL_ID}")
    print(f"Loading {MODEL_ID}@{revision} in bfloat16...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=revision,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    ).cuda().eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {MODEL_ID}: {total_params:,} params ({total_params/1e9:.4f}B)")
    if total_params > 4_000_000_000:
        raise RuntimeError("Model exceeds the 4B parameter budget")

    # 3. Encode corpus in 22 shards
    num_shards = (len(corpus_sigs) + SHARD_SIZE - 1) // SHARD_SIZE
    corpus_matrix = np.empty((len(corpus_sigs), EMBEDDING_DIM), dtype=np.float32)
    for shard_idx in range(num_shards):
        start = shard_idx * SHARD_SIZE
        batch_sigs = corpus_sigs[start : start + SHARD_SIZE]
        path = shards_dir / f"shard_{shard_idx:04d}.npy"
        key = checkpoint_key(revision, batch_sigs)
        vectors = load_checkpoint(path, key, len(batch_sigs))
        if vectors is None:
            desc = f"Shard {shard_idx + 1}/{num_shards}"
            with tempfile.TemporaryDirectory(prefix="wemm_gallery_") as tmp:
                paths = require_images(batch_sigs, Path(tmp), desc)
                batches = []
                for i in tqdm(range(0, len(batch_sigs), args.batch_size), desc=desc):
                    messages = [
                        [{"role": "user", "content": [{"type": "image", "image": str(paths[sig])}]}]
                        for sig in batch_sigs[i : i + args.batch_size]
                    ]
                    batches.append(encode_messages_batch(messages, processor, model))
            vectors = np.concatenate(batches)
            validate_vectors(vectors, len(batch_sigs))
            save_checkpoint(path, key, vectors)
        else:
            print(f"Using checkpoint {path.name} ({len(vectors)} images)")
        corpus_matrix[start : start + len(batch_sigs)] = vectors
    print(f"Corpus matrix shape: {corpus_matrix.shape}")

    # 4. Encode 7,635 queries (interleaved)
    q_cache_npy = run_dir / "query_vecs_2048.npy"
    q_key = checkpoint_key(revision, rows)
    q_vecs = load_checkpoint(q_cache_npy, q_key, len(rows))
    q_elapsed_ms = 0.0
    if q_vecs is None:
        with tempfile.TemporaryDirectory(prefix="wemm_queries_") as tmp:
            q_dl_map = require_images(query_images, Path(tmp), "Query inputs")
            q_vecs_list = []
            t_q0 = time.perf_counter()
            for i in tqdm(range(0, len(rows), args.batch_size), desc="Encoding queries"):
                msgs = []
                for row in rows[i : i + args.batch_size]:
                    content = [{"type": "image", "image": str(q_dl_map[row["query_image_signature"]])}]
                    second = row["query_image_signature2"]
                    if second in q_dl_map:
                        content.append({"type": "image", "image": str(q_dl_map[second])})
                    content.append({"type": "text", "text": row["instruction"]})
                    msgs.append([{"role": "user", "content": content}])
                q_vecs_list.append(encode_messages_batch(msgs, processor, model))
            q_elapsed_ms = (time.perf_counter() - t_q0) * 1000.0
        q_vecs = np.concatenate(q_vecs_list)
        validate_vectors(q_vecs, len(rows))
        save_checkpoint(q_cache_npy, q_key, q_vecs)

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    if args.pilot:
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(corpus_matrix)
        scores, idxs = index.search(q_vecs, TOP_K)
        if idxs.shape != (len(rows), TOP_K) or (idxs < 0).any() or not np.isfinite(scores).all():
            raise RuntimeError("Pilot could not retrieve 50 valid results for every query")
        report = {
            "model_id": MODEL_ID, "revision": revision, "params": total_params,
            "gpu": gpu_name, "batch_size": args.batch_size, "peak_vram_mb": round(peak_vram_mb, 1),
            "corpus_images": len(corpus_sigs), "queries": len(rows), "query_images": len(query_images),
            "top_k": TOP_K, "query_encode_seconds": q_elapsed_ms / 1000,
        }
        (run_dir / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    # 5. FAISS Search & Matryoshka Slicing (0 extra GPU)
    exp_root = args.repo_dir / "experiments"
    webui_models = args.repo_dir / "web-ui" / "data" / "models"
    gt_df = pd.read_parquet(gt_path)

    for dim in MATRYOSHKA_DIMS:
        c_sub = corpus_matrix[:, :dim].copy()
        q_sub = q_vecs[:, :dim].copy()
        faiss.normalize_L2(c_sub)
        faiss.normalize_L2(q_sub)

        index = faiss.IndexFlatIP(dim)
        index.add(c_sub)
        if dim == 2048:
            faiss.write_index(index, str(run_dir / "gallery_wemm_2048.faiss"))
            (run_dir / "gallery_wemm_ids.json").write_text(json.dumps(corpus_sigs), encoding="utf-8")

        t_s0 = time.perf_counter()
        scores, idxs = index.search(q_sub, TOP_K)
        search_ms = (time.perf_counter() - t_s0) * 1000.0

        preds = {}
        for qi, qid in enumerate(q_ids):
            preds[qid] = {
                "retrieved_items": [corpus_sigs[int(ci)] for ci in idxs[qi] if ci >= 0],
                "scores": [float(sc) for sc, ci in zip(scores[qi], idxs[qi]) if ci >= 0],
            }

        slug = f"exp_wemm_2b_{dim}d"
        export_pinpoint_results(
            predictions=preds,
            gt_df=gt_df,
            out_dir=exp_root / slug,
            model_id=slug,
            display_name=f"H1: WeMM-Embedding-2B ({dim}-d)",
            combined_params=total_params,
            peak_vram_mb=peak_vram_mb,
            avg_latency_ms_per_query=(q_elapsed_ms + search_ms) / max(1, len(q_ids)),
            gpu_name=gpu_name,
            extra_meta={"model_revision": revision, "primary_dimension": EMBEDDING_DIM, "top_k": TOP_K},
            webui_models_dir=webui_models,
        )
        shutil.copytree(exp_root / slug, run_dir / slug, dirs_exist_ok=True)
    os.sync()
    print("Direction 1 (WeMM-Embedding-2B + Matryoshka) completed!")


if __name__ == "__main__":
    main()
