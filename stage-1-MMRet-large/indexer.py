"""Portable Stage 1 gallery indexer & query engine using MMRet-large + FAISS IndexFlatIP."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Sequence, Union

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_NUM_WORKERS,
    DEVICE,
    DTYPE,
    INDEX_BATCH_SIZE,
    STAGE1_MODEL_ID,
)
from utils import ImageSource, extract_features, load_image, load_images, load_mmret_model


class _ImagePathDataset(Dataset):
    """Dataset that loads RGB images and preprocesses them into tensors in worker processes."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        relative_paths: Sequence[str],
        processor: object,
    ) -> None:
        self.image_paths = list(image_paths)
        self.relative_paths = list(relative_paths)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[Optional[torch.Tensor], str]:
        path = self.image_paths[idx]
        rel = self.relative_paths[idx]
        try:
            img = load_image(path)
            pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
            return pixel_values, rel
        except Exception:
            return None, rel


def _collate_valid_images(
    batch: list[tuple[Optional[torch.Tensor], str]],
) -> tuple[Optional[torch.Tensor], list[str]]:
    tensors: list[torch.Tensor] = []
    rels: list[str] = []
    for tensor, rel in batch:
        if tensor is not None:
            tensors.append(tensor)
            rels.append(rel)
    if not tensors:
        return None, []
    return torch.stack(tensors, dim=0), rels


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    tmp_path = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


class GalleryIndexer:
    """Builds, persists (with portable relative paths), and queries a FAISS IndexFlatIP."""

    def __init__(
        self,
        model_id: str = STAGE1_MODEL_ID,
        device: str = DEVICE,
        dtype: torch.dtype = DTYPE,
        cache_dir: Union[str, Path] = DEFAULT_CACHE_DIR,
        load_model: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.cache_dir / "gallery.faiss"
        self.meta_path = self.cache_dir / "gallery_meta.json"
        self.shard_dir = self.cache_dir / "shards"

        self.model = None
        if load_model:
            self.ensure_model_loaded()

        self.index: Optional[faiss.IndexFlatIP] = None
        self.relative_paths: list[str] = []
        self.image_root: Optional[Path] = None

    def ensure_model_loaded(self) -> None:
        """Lazily load ``MMRet-large`` onto the configured device if not already loaded."""
        if self.model is None:
            self.model = load_mmret_model(
                model_id=self.model_id,
                device=self.device,
                dtype=self.dtype,
            )

    def shard_paths(self, shard_idx: int) -> tuple[Path, Path]:
        """Return ``(emb_npy_path, meta_json_path)`` for a shard index."""
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        return (
            self.shard_dir / f"shard_{shard_idx:04d}.npy",
            self.shard_dir / f"shard_{shard_idx:04d}.json",
        )

    def is_shard_done(self, shard_idx: int, start: int, end: int) -> bool:
        """Check whether a shard checkpoint exists and matches ``(start, end, model_id)``."""
        emb_path, meta_path = self.shard_paths(shard_idx)
        if not emb_path.exists() or not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return (
            meta.get("start") == start
            and meta.get("end") == end
            and meta.get("model_id", self.model_id) == self.model_id
            and isinstance(meta.get("relative_paths"), list)
        )

    def encode_shard(
        self,
        image_root: Path,
        relative_paths: Sequence[str],
        batch_size: int = INDEX_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        desc: str = "Encoding shard",
    ) -> tuple[np.ndarray, list[str]]:
        """Encode a single shard of images using a parallel DataLoader."""
        self.ensure_model_loaded()
        chunk_rels = list(relative_paths)
        chunk_abs = [image_root / rel for rel in chunk_rels]
        dataset = _ImagePathDataset(chunk_abs, chunk_rels, processor=self.model.processor)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_collate_valid_images,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )

        chunk_embeds: list[np.ndarray] = []
        chunk_valid_rels: list[str] = []
        pbar = tqdm(loader, desc=desc, unit="batch")
        with torch.inference_mode():
            for batch_pixels, batch_rels in pbar:
                if batch_pixels is None or not batch_rels:
                    continue
                pixel_values = batch_pixels.to(
                    device=self.device,
                    dtype=self.dtype,
                    non_blocking=True,
                )
                embeds = extract_features(self.model.get_image_features(pixel_values=pixel_values))
                embeds = F.normalize(embeds.float(), p=2, dim=-1)
                chunk_embeds.append(embeds.cpu().numpy().astype(np.float32))
                chunk_valid_rels.extend(batch_rels)

        if not chunk_embeds:
            return np.empty((0, 0), dtype=np.float32), []
        return np.vstack(chunk_embeds), chunk_valid_rels

    def save_shard(
        self,
        shard_idx: int,
        start: int,
        end: int,
        embeddings: np.ndarray,
        relative_paths: list[str],
    ) -> None:
        """Atomically persist a shard's embeddings and metadata to disk (e.g. Google Drive)."""
        emb_path, meta_path = self.shard_paths(shard_idx)
        _atomic_save_npy(emb_path, embeddings)
        _atomic_write_json(
            meta_path,
            {
                "model_id": self.model_id,
                "start": start,
                "end": end,
                "num_images": len(relative_paths),
                "relative_paths": relative_paths,
            },
        )

    def assemble_index_from_shards(
        self,
        num_shards: int,
        image_root: Optional[Union[str, Path]] = None,
    ) -> tuple[faiss.IndexFlatIP, list[str]]:
        """Assemble all completed shards into ``gallery.faiss`` and ``gallery_meta.json``."""
        all_embeds: list[np.ndarray] = []
        valid_rels: list[str] = []

        for shard_idx in range(num_shards):
            emb_path, meta_path = self.shard_paths(shard_idx)
            if not emb_path.exists() or not meta_path.exists():
                raise FileNotFoundError(
                    f"Missing shard {shard_idx:04d} in {self.shard_dir}. Cannot assemble final index."
                )
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rels = meta["relative_paths"]
            if rels:
                arr = np.load(emb_path)
                if arr.size > 0:
                    all_embeds.append(arr)
                    valid_rels.extend(rels)

        if not all_embeds:
            raise ValueError("Cannot build FAISS index: zero valid images were encoded across all shards.")

        embeddings = np.vstack(all_embeds)
        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

        tmp_index_path = self.index_path.with_suffix(".faiss.tmp")
        faiss.write_index(index, str(tmp_index_path))
        os.replace(tmp_index_path, self.index_path)

        _atomic_write_json(
            self.meta_path,
            {
                "model_id": self.model_id,
                "dimension": dim,
                "num_images": len(valid_rels),
                "relative_paths": valid_rels,
            },
        )

        self.index = index
        self.relative_paths = valid_rels
        self.image_root = Path(image_root).resolve() if image_root is not None else None
        return self.index, self.relative_paths

    def build_index(
        self,
        image_root: Union[str, Path],
        relative_paths: Sequence[str],
        batch_size: int = INDEX_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
        force_rebuild: bool = False,
    ) -> tuple[faiss.IndexFlatIP, list[str]]:
        """Build and persist a portable FAISS IndexFlatIP from an existing image folder."""
        root = Path(image_root).resolve()
        total = len(relative_paths)
        num_shards = 0

        for shard_idx, start in enumerate(range(0, total, checkpoint_every)):
            num_shards += 1
            end = min(start + checkpoint_every, total)
            if not force_rebuild and self.is_shard_done(shard_idx, start, end):
                continue

            shard_arr, shard_rels = self.encode_shard(
                image_root=root,
                relative_paths=relative_paths[start:end],
                batch_size=batch_size,
                num_workers=num_workers,
                desc=f"Encoding shard {shard_idx} ({start}..{end}/{total})",
            )
            self.save_shard(shard_idx, start, end, shard_arr, shard_rels)

        return self.assemble_index_from_shards(num_shards=num_shards, image_root=root)

    def load_cache(
        self,
        image_root: Optional[Union[str, Path]] = None,
    ) -> tuple[faiss.IndexFlatIP, list[str]]:
        """Load an existing FAISS index and portable metadata from ``cache_dir``."""
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"Cached FAISS index not found in {self.cache_dir}."
            )
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(self.index_path))
        self.relative_paths = meta["relative_paths"]
        self.image_root = Path(image_root).resolve() if image_root is not None else None
        return self.index, self.relative_paths

    def encode_query(
        self,
        query_images: Union[ImageSource, Sequence[ImageSource]],
        instruction: str,
    ) -> np.ndarray:
        """Encode single-image or multi-image + text instruction into an L2-normalized vector.

        Matches ``MMRet-large``'s native ``encode_multimodal`` behavior: raw image and
        text features are summed before a single final L2 normalization. For multi-image
        queries, raw reference image features are mean-pooled prior to summing.
        """
        self.ensure_model_loaded()

        if isinstance(query_images, (str, Path, Image.Image)):
            ref_sources: list[ImageSource] = [query_images]
        else:
            ref_sources = list(query_images)

        if not ref_sources:
            raise ValueError("query_images must contain at least one image.")

        pil_refs = load_images(ref_sources)
        with torch.inference_mode():
            img_inputs = self.model.processor(images=pil_refs, return_tensors="pt")
            pixel_values = img_inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
            ref_embeds = extract_features(self.model.get_image_features(pixel_values=pixel_values)).float()
            pooled_img_embed = ref_embeds.mean(dim=0, keepdim=True)

            txt_inputs = self.model.processor(
                text=[instruction],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.device)
            txt_embed = extract_features(self.model.get_text_features(**txt_inputs)).float()

            composed = F.normalize(pooled_img_embed + txt_embed, p=2, dim=-1)

        return composed.cpu().numpy().astype(np.float32)

    def search(
        self,
        query_images: Union[ImageSource, Sequence[ImageSource]],
        instruction: str,
        top_n: int = 50,
    ) -> list[dict[str, Union[int, float, str]]]:
        """Retrieve top-N candidates via FAISS inner-product similarity."""
        if self.index is None or not self.relative_paths:
            raise RuntimeError("Index is not loaded. Call build_index() or load_cache() first.")

        k = min(top_n, len(self.relative_paths))
        query_vec = self.encode_query(query_images=query_images, instruction=instruction)
        scores, indices = self.index.search(np.ascontiguousarray(query_vec, dtype=np.float32), k)

        candidates: list[dict[str, Union[int, float, str]]] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if idx < 0:
                continue
            rel_path = self.relative_paths[idx]
            resolved = str(self.image_root / rel_path) if self.image_root is not None else rel_path
            candidates.append(
                {
                    "index": idx,
                    "relative_path": rel_path,
                    "image_path": resolved,
                    "stage1_score": float(score),
                }
            )
        return candidates
