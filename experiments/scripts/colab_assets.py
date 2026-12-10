"""Shared Colab asset helpers: PinPoint CDN download + 336px JPEG cache for the H2/H3 scripts.

Deliberately torch-free and ``config``-free: ``stage-1-MMRet-large/`` and ``stage-2-reranker/``
both ship a module named ``config``, so importing either package from ``experiments/scripts/``
would shadow the other one on ``sys.path``. Everything needed here is duplicated instead.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

PINPOINT_CDN_TEMPLATE = "https://i.pinimg.com/736x/{s0}/{s1}/{s2}/{sig}.jpg"
PACK_MAX_EDGE = 336
PACK_JPEG_QUALITY = 85
_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def is_valid_sig(sig: object) -> bool:
    return isinstance(sig, str) and len(sig) >= 6 and sig != "None" and sig.lower() != "nan"


def signature_to_url(sig: str) -> str:
    return PINPOINT_CDN_TEMPLATE.format(s0=sig[:2], s1=sig[2:4], s2=sig[4:6], sig=sig)


def resolve_img(sig: str, img_dir: Path) -> Path | None:
    """Return the cached image path for ``sig`` if it exists, else ``None``."""
    if not is_valid_sig(sig):
        return None
    for ext in _IMG_EXTS:
        p = img_dir / f"{sig}{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def make_session(pool_size: int = 64) -> requests.Session:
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
    session.headers.update({"User-Agent": "Mozilla/5.0 (CS419-CIR-PinPoint-H2H3/1.0)"})
    return session


def _resize_jpeg(raw: bytes, max_edge: int = PACK_MAX_EDGE, quality: int = PACK_JPEG_QUALITY) -> bytes:
    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            img = img.resize(
                (max(28, int(round(w * scale))), max(28, int(round(h * scale)))),
                Image.Resampling.BICUBIC,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def _fetch_one(
    sig: str,
    img_dir: Path,
    session: requests.Session,
    timeout: int,
    max_edge: int,
    quality: int,
) -> tuple[str, bool]:
    if resolve_img(sig, img_dir) is not None:
        return sig, True
    try:
        resp = session.get(signature_to_url(sig), timeout=timeout)
        if resp.status_code == 200 and len(resp.content) > 100:
            data = _resize_jpeg(resp.content, max_edge=max_edge, quality=quality)
            out_path = img_dir / f"{sig}.jpg"
            tmp_path = img_dir / f"{sig}.tmp"
            tmp_path.write_bytes(data)
            tmp_path.replace(out_path)
            return sig, True
    except Exception:
        pass
    return sig, False


def missing_signatures(signatures: Iterable[str], img_dir: Path) -> list[str]:
    wanted = {str(s) for s in signatures if is_valid_sig(str(s))}
    return sorted(s for s in wanted if resolve_img(s, img_dir) is None)


def ensure_images(
    signatures: Iterable[str],
    img_dir: Path,
    max_workers: int = 48,
    timeout: int = 12,
    max_edge: int = PACK_MAX_EDGE,
    quality: int = PACK_JPEG_QUALITY,
    download: bool = True,
) -> dict:
    """Make sure every signature has a 336px JPEG in ``img_dir``; return a coverage report."""
    t0 = time.perf_counter()
    img_dir.mkdir(parents=True, exist_ok=True)
    wanted = {str(s) for s in signatures if is_valid_sig(str(s))}
    present = {s for s in wanted if resolve_img(s, img_dir) is not None}
    missing = sorted(wanted - present)
    downloaded = 0

    if missing and download:
        session = make_session(pool_size=max_workers)
        tasks = [(s, img_dir, session, timeout, max_edge, quality) for s in missing]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_fetch_one, *t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading missing 336px images"):
                _, ok = fut.result()
                downloaded += int(ok)
        still_missing = missing_signatures(missing, img_dir)
    else:
        still_missing = missing

    return {
        "requested_unique": len(wanted),
        "already_present": len(present),
        "downloaded": downloaded,
        "missing": len(still_missing),
        "coverage_pct": round(100.0 * (len(wanted) - len(still_missing)) / max(1, len(wanted)), 2),
        "missing_sigs_sample": still_missing[:20],
        "download_enabled": bool(download),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
