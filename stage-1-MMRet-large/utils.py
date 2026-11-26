"""Shared utilities for MMRet-large loading, image I/O, VRAM tracking, and PinPoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from config import PINPOINT_CDN_TEMPLATE

ImageSource = Union[str, Path, Image.Image]


def count_parameters(model: nn.Module) -> int:
    """Return exact unquantized parameter count using raw ``p.numel()``."""
    return sum(p.numel() for p in model.parameters())


def reset_cuda_peak_vram() -> None:
    """Synchronize CUDA and reset peak memory allocation statistics."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> float:
    """Return peak CUDA memory allocated in megabytes (0.0 if CPU-only)."""
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


def cuda_sync() -> None:
    """Synchronize CUDA stream for accurate latency timing."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_image(source: ImageSource) -> Image.Image:
    """Load an image path or PIL Image and convert it to RGB."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    with Image.open(source) as img:
        return img.convert("RGB")


def load_images(sources: Sequence[ImageSource]) -> list[Image.Image]:
    """Load a sequence of image sources as RGB PIL Images."""
    return [load_image(src) for src in sources]


def signature_to_url(signature: str) -> str:
    """Convert a PinPoint image signature into its Pinterest CDN URL."""
    return PINPOINT_CDN_TEMPLATE.format(
        s0=signature[:2],
        s1=signature[2:4],
        s2=signature[4:6],
        sig=signature,
    )


def is_valid_sig(sig: object) -> bool:
    """Return True if ``sig`` is a non-empty valid signature string."""
    return isinstance(sig, str) and len(sig) >= 6 and sig != "None" and sig.lower() != "nan"


def _repair_nonpersistent_position_ids(model: nn.Module) -> None:
    """Re-initialize non-persistent ``position_ids`` buffers if left uninitialized.

    Transformers >= 5.x instantiates models before loading weights and can leave
    ``persistent=False`` buffers (such as CLIP ``position_ids``) with uninitialized
    memory, which triggers CUDA index-out-of-bounds asserts during lookup.
    """
    for module_path in ("vision_model.embeddings", "text_model.embeddings"):
        submod = model
        for attr in module_path.split("."):
            submod = getattr(submod, attr, None)
            if submod is None:
                break
        if submod is not None and hasattr(submod, "position_ids"):
            buf = submod.position_ids
            seq_len = buf.shape[-1]
            expected = torch.arange(seq_len, dtype=buf.dtype, device=buf.device).expand_as(buf)
            if not torch.equal(buf, expected):
                buf.copy_(expected)


def extract_features(output: object) -> torch.Tensor:
    """Extract a feature Tensor from CLIPModel outputs across transformers 4.x and 5.x."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


def load_mmret_model(model_id: str, device: str, dtype: torch.dtype) -> nn.Module:
    """Load ``MMRet-large`` using standard ``CLIPModel`` + ``CLIPProcessor``.

    Using HuggingFace's built-in ``CLIPModel`` avoids incompatibilities between
    the legacy remote ``modeling_MMRet_CLIP.py`` file and ``transformers >= 5.x``
    (where the remote text encoder collapses embeddings), while loading the
    exact same 590 weights of ``JUNJIE99/MMRet-large``.
    """
    model = CLIPModel.from_pretrained(model_id, dtype=dtype)
    model.processor = CLIPProcessor.from_pretrained(model_id)
    model = model.to(device).eval()
    return model
