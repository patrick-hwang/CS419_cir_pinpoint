"""Phase 1 (CPU-Only Runtime, ~0.02 CU): Download, resize, and pack Stage 2 images into a single .tar on Google Drive.

Why Phase 1 runs on a CPU-Only Colab runtime (~0.08 CU/hr) instead of GPU (~2.0+ CU/hr):
- Downloading 57,770 images (1,237 unique query images + 56,533 unique Stage-1 top-50 candidates)
  is 100% network/CPU bound. Running it on CPU saves ~1.0-2.5 CUs of idle GPU time.
- Resizing images to max_edge=336 (multiple of Qwen3-VL's 28px patch grid) compresses the full
  image set into a single ~1.2-1.5 GB sequential .tar archive on Google Drive.
- In Phase 2 (L4 GPU), copying that single .tar to local NVMe `/content/` takes ~8 seconds and
  eliminates Google Drive FUSE random-read latency completely.
- Also packs a small CIRR Public Validation subset (zero-leakage calibration set) if requested.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from config import (
    DEFAULT_STAGE1_EVAL_DIR,
    PACK_JPEG_QUALITY,
    PACK_MAX_EDGE,
    PINPOINT_REPO_URL,
    TOP_K_RERANK,
    default_cirr_tar_path,
    default_image_tar_path,
    is_valid_sig,
    normalize_qid,
    signature_to_url,
)


def _make_session(pool_size: int = 64) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (CS419-CIR-PinPoint-Stage2/1.0)"})
    return session


def resize_to_jpeg_bytes(raw_bytes: bytes, max_edge: int = PACK_MAX_EDGE, quality: int = PACK_JPEG_QUALITY) -> bytes:
    """Decode image, convert to RGB, resize keeping aspect ratio <= max_edge, return JPEG bytes."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            new_w = max(28, int(round(w * scale)))
            new_h = max(28, int(round(h * scale)))
            img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def ensure_pinpoint_parquet(pinpoint_dir: Path) -> Path:
    parquet_path = pinpoint_dir / "pinpoint_licensed.parquet"
    if parquet_path.exists():
        return parquet_path
    pinpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", PINPOINT_REPO_URL, str(pinpoint_dir)], check=True)
    return parquet_path


def collect_pinpoint_signatures(
    gt_parquet: Path,
    stage1_top50_json: Path,
    top_k: int = TOP_K_RERANK,
) -> tuple[list[str], dict[str, int]]:
    """Collect all unique query images + top-K candidate signatures from Stage 1."""
    gt_df = pd.read_parquet(gt_parquet)
    preds: dict[str, Any] = json.loads(stage1_top50_json.read_text(encoding="utf-8"))

    query_sigs: set[str] = set()
    for s1, s2 in zip(gt_df["query_image_signature"], gt_df["query_image_signature2"]):
        if is_valid_sig(s1):
            query_sigs.add(str(s1))
        if is_valid_sig(s2):
            query_sigs.add(str(s2))

    cand_sigs: set[str] = set()
    for _, val in preds.items():
        items = val.get("retrieved_items", []) if isinstance(val, dict) else val
        for s in items[:top_k]:
            if is_valid_sig(s):
                cand_sigs.add(str(s))

    all_sigs = sorted(query_sigs | cand_sigs)
    stats = {
        "unique_query_images": len(query_sigs),
        "unique_candidate_images": len(cand_sigs),
        "total_unique_images": len(all_sigs),
        "top_k": top_k,
    }
    return all_sigs, stats


def pack_pinpoint_images(
    signatures: list[str],
    output_tar: Path,
    max_edge: int = PACK_MAX_EDGE,
    quality: int = PACK_JPEG_QUALITY,
    workers: int = 48,
    local_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Download & pack all PinPoint signatures into a single uncompressed .tar (already JPEG-compressed)."""
    t0 = time.perf_counter()
    output_tar.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: if output_tar already exists and has a matching manifest, check existing members
    existing_sigs: set[str] = set()
    if output_tar.exists() and output_tar.stat().st_size > 0:
        try:
            with tarfile.open(output_tar, "r") as tf:
                for m in tf.getmembers():
                    if m.name.endswith(".jpg"):
                        existing_sigs.add(Path(m.name).stem)
            print(f"Found existing tar with {len(existing_sigs):,} images: {output_tar}")
        except Exception as exc:
            print(f"Existing tar unreadable ({exc}); rebuilding from scratch.")
            existing_sigs.clear()

    missing = [s for s in signatures if s not in existing_sigs]
    if not missing:
        print(f"All {len(signatures):,} images already packed in {output_tar}.")
        return {
            "total_requested": len(signatures),
            "packed": len(existing_sigs),
            "failed": 0,
            "tar_size_mb": round(output_tar.stat().st_size / (1024 ** 2), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    session = _make_session(pool_size=max(64, workers + 16))
    failed: list[str] = []

    def _fetch_one(sig: str) -> tuple[str, bytes | None]:
        # Optional local disk reuse if images already exist locally
        if local_cache_dir is not None:
            local_p = local_cache_dir / f"{sig}.jpg"
            if local_p.exists() and local_p.stat().st_size > 0:
                try:
                    return sig, resize_to_jpeg_bytes(local_p.read_bytes(), max_edge=max_edge, quality=quality)
                except Exception:
                    pass
        url = signature_to_url(sig)
        try:
            resp = session.get(url, timeout=12)
            if resp.status_code != 200:
                return sig, None
            jpeg = resize_to_jpeg_bytes(resp.content, max_edge=max_edge, quality=quality)
            return sig, jpeg
        except Exception:
            return sig, None

    # Write to a local temp tar on /content first (fast NVMe), then atomic move to Drive
    is_drive = str(output_tar).startswith("/content/drive")
    work_tar = Path("/content/_tmp_stage2_images.tar") if is_drive else output_tar.with_suffix(".tar.tmp")
    if existing_sigs and output_tar.exists():
        # Append mode directly if resuming
        import shutil
        shutil.copy2(output_tar, work_tar)
        tar_mode = "a"
    else:
        tar_mode = "w"

    written = 0
    with tarfile.open(work_tar, tar_mode) as tf:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_fetch_one, sig) for sig in missing]
            for fut in tqdm(as_completed(futures), total=len(missing), desc="Packing PinPoint images", unit="img"):
                sig, data = fut.result()
                if data is None:
                    failed.append(sig)
                    continue
                info = tarfile.TarInfo(name=f"{sig}.jpg")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
                written += 1

    # Atomic move to final destination (Drive or local)
    if is_drive:
        import shutil
        tmp_drive = output_tar.with_suffix(".tar.tmp")
        shutil.copy2(work_tar, tmp_drive)
        os.replace(tmp_drive, output_tar)
        work_tar.unlink(missing_ok=True)
    else:
        os.replace(work_tar, output_tar)

    manifest = {
        "total_requested": len(signatures),
        "already_present": len(existing_sigs),
        "newly_packed": written,
        "total_packed": len(existing_sigs) + written,
        "failed_count": len(failed),
        "failed_sample": failed[:20],
        "max_edge": max_edge,
        "jpeg_quality": quality,
        "tar_size_mb": round(output_tar.stat().st_size / (1024 ** 2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    manifest_path = output_tar.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Packed {manifest['total_packed']:,}/{len(signatures):,} images -> {output_tar} ({manifest['tar_size_mb']} MB)")
    return manifest


def pack_cirr_val_mini(
    output_tar: Path,
    num_queries: int = 150,
    max_edge: int = PACK_MAX_EDGE,
    quality: int = PACK_JPEG_QUALITY,
) -> dict[str, Any]:
    """Download a compact CIRR Validation subset (zero-leakage calibration set for model & alpha selection).

    Uses HuggingFace `datasets` (streaming) to fetch `num_queries` CIRR validation triplets along
    with their 6-image hard candidate sets (`img_set`), resizing all images to `max_edge=336` and
    saving metadata + images into `output_tar`.
    """
    t0 = time.perf_counter()
    if output_tar.exists() and output_tar.stat().st_size > 100_000:
        print(f"CIRR Val mini pack already exists: {output_tar}")
        return {"status": "cached", "tar_path": str(output_tar)}

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Please `pip install datasets` to pack CIRR Val mini.") from exc

    # Try well-known public HuggingFace CIRR mirrors with embedded images
    hf_candidates = [
        ("lmms-lab/CIRR", "val"),
        ("TIGER-Lab/MMEB-eval", "CIRR"),
        ("VLM2Vec/CIRR", "val"),
    ]
    ds = None
    used_source = ""
    for repo_id, split_or_cfg in hf_candidates:
        try:
            print(f"Trying HuggingFace CIRR source: {repo_id} ({split_or_cfg})...")
            if repo_id == "TIGER-Lab/MMEB-eval":
                ds = load_dataset(repo_id, split_or_cfg, split="test", streaming=True)
            else:
                ds = load_dataset(repo_id, split=split_or_cfg, streaming=True)
            # Peek one item to validate schema
            _ = next(iter(ds))
            used_source = f"{repo_id}:{split_or_cfg}"
            break
        except Exception as exc:
            print(f"  Unavailable ({exc}), trying next source...")
            ds = None

    if ds is None:
        print(
            "Warning: Could not stream CIRR images from HuggingFace mirrors. "
            "You can still run Stage 2 on PinPoint directly, or pass --cirr-dir if you have CIRR locally."
        )
        return {"status": "unavailable"}

    output_tar.parent.mkdir(parents=True, exist_ok=True)
    work_tar = Path("/content/_tmp_cirr_val.tar") if str(output_tar).startswith("/content/drive") else output_tar.with_suffix(".tar.tmp")

    records: list[dict[str, Any]] = []
    saved_imgs: set[str] = set()

    def _save_pil_to_tar(tf: tarfile.TarFile, name: str, pil_img: Image.Image) -> None:
        if name in saved_imgs:
            return
        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG", quality=95)
        jpeg = resize_to_jpeg_bytes(buf.getvalue(), max_edge=max_edge, quality=quality)
        info = tarfile.TarInfo(name=f"images/{name}.jpg")
        info.size = len(jpeg)
        tf.addfile(info, io.BytesIO(jpeg))
        saved_imgs.add(name)

    with tarfile.open(work_tar, "w") as tf:
        for idx, ex in enumerate(ds):
            if len(records) >= num_queries:
                break
            # Support MMEB-eval schema (qry_text, qry_img, tgt_img list) or standard CIRR schema
            if "qry_img" in ex and "tgt_img" in ex:
                q_img = ex["qry_img"]
                t_imgs = ex["tgt_img"] if isinstance(ex["tgt_img"], list) else [ex["tgt_img"]]
                if q_img is None or len(t_imgs) < 2:
                    continue
                q_id = f"cirr_{idx:05d}"
                ref_name = f"{q_id}_ref"
                _save_pil_to_tar(tf, ref_name, q_img)
                cand_names: list[str] = []
                for c_i, c_img in enumerate(t_imgs[:20]):
                    if c_img is None:
                        continue
                    c_name = f"{q_id}_c{c_i:02d}"
                    _save_pil_to_tar(tf, c_name, c_img)
                    cand_names.append(c_name)
                if not cand_names:
                    continue
                records.append(
                    {
                        "query_id": q_id,
                        "reference": ref_name,
                        "instruction": str(ex.get("qry_text") or ex.get("caption") or "").strip(),
                        "positive": cand_names[0],
                        "candidates": cand_names,
                    }
                )
            elif "reference_image" in ex and "target_image" in ex:
                q_id = f"cirr_{idx:05d}"
                ref_name = f"{q_id}_ref"
                pos_name = f"{q_id}_pos"
                _save_pil_to_tar(tf, ref_name, ex["reference_image"])
                _save_pil_to_tar(tf, pos_name, ex["target_image"])
                records.append(
                    {
                        "query_id": q_id,
                        "reference": ref_name,
                        "instruction": str(ex.get("caption") or ex.get("instruction") or "").strip(),
                        "positive": pos_name,
                        "candidates": [pos_name],
                    }
                )

        # If candidates only had 1 positive per row, build a shared distractor pool from other targets
        if records and all(len(r["candidates"]) == 1 for r in records):
            all_pos = [r["positive"] for r in records]
            for i, r in enumerate(records):
                distractors = [p for j, p in enumerate(all_pos) if j != i][:19]
                r["candidates"] = [r["positive"]] + distractors

        meta_bytes = json.dumps({"source": used_source, "queries": records}, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name="cirr_val_mini.json")
        info.size = len(meta_bytes)
        tf.addfile(info, io.BytesIO(meta_bytes))

    if str(output_tar).startswith("/content/drive"):
        import shutil
        tmp_drive = output_tar.with_suffix(".tar.tmp")
        shutil.copy2(work_tar, tmp_drive)
        os.replace(tmp_drive, output_tar)
        work_tar.unlink(missing_ok=True)
    else:
        os.replace(work_tar, output_tar)

    stats = {
        "status": "ok",
        "source": used_source,
        "num_queries": len(records),
        "num_images": len(saved_imgs),
        "tar_size_mb": round(output_tar.stat().st_size / (1024 ** 2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"Packed CIRR Val mini ({len(records)} queries, {len(saved_imgs)} images) -> {output_tar} ({stats['tar_size_mb']} MB)")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 (CPU): Download & pack Stage 2 images into .tar on Drive.")
    parser.add_argument("--pinpoint-dir", type=Path, default=Path("/content/pinpoint-dataset"))
    parser.add_argument(
        "--stage1-json",
        type=Path,
        default=DEFAULT_STAGE1_EVAL_DIR / "mmret_large_stage1_top50.json",
        help="Path to Stage 1 mmret_large_stage1_top50.json.",
    )
    parser.add_argument("--output-tar", type=Path, default=default_image_tar_path())
    parser.add_argument("--cirr-tar", type=Path, default=default_cirr_tar_path())
    parser.add_argument("--top-k", type=int, default=TOP_K_RERANK)
    parser.add_argument("--max-edge", type=int, default=PACK_MAX_EDGE)
    parser.add_argument("--quality", type=int, default=PACK_JPEG_QUALITY)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--local-cache-dir", type=Path, default=None)
    parser.add_argument("--skip-cirr", action="store_true")
    parser.add_argument("--cirr-queries", type=int, default=150)
    args = parser.parse_args()

    gt_parquet = ensure_pinpoint_parquet(args.pinpoint_dir)
    if not args.stage1_json.exists():
        raise FileNotFoundError(f"Stage 1 top-50 JSON not found: {args.stage1_json}")

    all_sigs, stats = collect_pinpoint_signatures(
        gt_parquet=gt_parquet,
        stage1_top50_json=args.stage1_json,
        top_k=args.top_k,
    )
    print(f"PinPoint Stage 2 image manifest: {json.dumps(stats)}")
    pack_pinpoint_images(
        signatures=all_sigs,
        output_tar=args.output_tar,
        max_edge=args.max_edge,
        quality=args.quality,
        workers=args.workers,
        local_cache_dir=args.local_cache_dir,
    )

    if not args.skip_cirr:
        pack_cirr_val_mini(
            output_tar=args.cirr_tar,
            num_queries=args.cirr_queries,
            max_edge=args.max_edge,
            quality=args.quality,
        )

    os.sync() if hasattr(os, "sync") else None
    print("Phase 1 CPU packing complete!")


if __name__ == "__main__":
    main()
