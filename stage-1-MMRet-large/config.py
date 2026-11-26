"""Configuration constants for Stage 1 (MMRet-large + FAISS) indexing and retrieval."""

from pathlib import Path
import torch

# Stage 1 model identifier
STAGE1_MODEL_ID: str = "JUNJIE99/MMRet-large"

# Runtime device & precision (fp16 on T4 GPU, fp32 on CPU)
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Indexing & DataLoader defaults (tuned for Colab T4 16GB VRAM)
INDEX_BATCH_SIZE: int = 128
DEFAULT_NUM_WORKERS: int = 2
DEFAULT_CHECKPOINT_EVERY: int = 5000
TOP_N_STAGE1: int = 50

# PinPoint dataset CDN template
PINPOINT_CDN_TEMPLATE: str = (
    "https://i.pinimg.com/736x/{s0}/{s1}/{s2}/{sig}.jpg"
)

# Default directories relative to stage-1-MMRet-large/
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "pinpoint_images"
DEFAULT_CACHE_DIR: Path = PROJECT_ROOT / "cache"
COLAB_DRIVE_ROOT: Path = Path("/content/drive/MyDrive")
COLAB_DRIVE_CACHE_DIR: Path = COLAB_DRIVE_ROOT / "cir_pinpoint" / "faiss_cache"
