"""Configuration constants and 4B parameter budget guardrails for Stage 2 Reranker."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Strict CS419 Parameter Budget (combined neural parameters <= 4.0B)
# ---------------------------------------------------------------------------
MAX_COMBINED_PARAMS: int = 4_000_000_000
STAGE1_MODEL_ID: str = "JUNJIE99/MMRet-large"
STAGE1_EXACT_PARAMS: int = 427_616_513  # CLIP-ViT-Large/14 (MMRet-large)

# Candidate Stage 2 models (all <= 3.57B remaining budget, Apache-2.0)
RERANKER_PRIMARY_ID: str = "Qwen/Qwen3-VL-Reranker-2B"      # ~2.13B params
RERANKER_INSTRUCT_ID: str = "Qwen/Qwen3-VL-2B-Instruct"    # ~2.13B params

# ---------------------------------------------------------------------------
# Image resolution & token budget (multiples of 28px patch grid for Qwen3-VL)
# 336x336 -> ~144 visual tokens after 2x2 merger (3-4x fewer tokens than 736px)
# ---------------------------------------------------------------------------
PACK_MAX_EDGE: int = 336
PACK_JPEG_QUALITY: int = 85
MIN_PIXELS: int = 28 * 28 * 4       # 3,136
MAX_PIXELS: int = 336 * 336         # 112,896 (~144 visual tokens per image)

# ---------------------------------------------------------------------------
# Reranking depth & checkpointing
# ---------------------------------------------------------------------------
TOP_K_RERANK: int = 50
EVAL_KS: tuple[int, ...] = (1, 5, 10, 25, 50)
CHECKPOINT_EVERY_QUERIES: int = 500

# ---------------------------------------------------------------------------
# Paths (Local repo + Google Colab Drive / NVMe)
# ---------------------------------------------------------------------------
STAGE2_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = STAGE2_ROOT.parent
DEFAULT_STAGE1_EVAL_DIR: Path = REPO_ROOT / "stage-1-MMRet-large" / "eval_results" / "eval_stage1"
DEFAULT_STAGE2_EVAL_DIR: Path = STAGE2_ROOT / "eval_results"

COLAB_DRIVE_ROOT: Path = Path("/content/drive/MyDrive")
COLAB_DRIVE_PROJECT_DIR: Path = COLAB_DRIVE_ROOT / "cir_pinpoint"
COLAB_DRIVE_STAGE2_DIR: Path = COLAB_DRIVE_PROJECT_DIR / "stage2_reranker"
COLAB_DRIVE_IMAGE_TAR: Path = COLAB_DRIVE_PROJECT_DIR / "stage2_images_336.tar"
COLAB_DRIVE_CIRR_TAR: Path = COLAB_DRIVE_PROJECT_DIR / "cirr_val_mini_336.tar"

COLAB_NVME_IMG_DIR: Path = Path("/content/stage2_imgs")
COLAB_NVME_CIRR_DIR: Path = Path("/content/cirr_val_mini")
COLAB_UNASSIGN_SENTINEL: Path = Path("/content/UNASSIGN_NOW")

PINPOINT_CDN_TEMPLATE: str = "https://i.pinimg.com/736x/{s0}/{s1}/{s2}/{sig}.jpg"
PINPOINT_REPO_URL: str = "https://github.com/pinterest/pinpoint-dataset.git"


def default_stage2_work_dir() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_STAGE2_DIR
    return DEFAULT_STAGE2_EVAL_DIR


def default_image_tar_path() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_IMAGE_TAR
    return STAGE2_ROOT / "cache" / "stage2_images_336.tar"


def default_cirr_tar_path() -> Path:
    if COLAB_DRIVE_ROOT.exists():
        return COLAB_DRIVE_CIRR_TAR
    return STAGE2_ROOT / "cache" / "cirr_val_mini_336.tar"


def signature_to_url(sig: str) -> str:
    return PINPOINT_CDN_TEMPLATE.format(s0=sig[:2], s1=sig[2:4], s2=sig[4:6], sig=sig)


def is_valid_sig(sig: object) -> bool:
    return isinstance(sig, str) and len(sig) >= 6 and sig != "None" and sig.lower() != "nan"


def normalize_qid(query_id: object) -> str:
    s = str(query_id).strip()
    if s.startswith("query_"):
        return s[6:].zfill(5)
    return s.zfill(5)


def assert_within_4b_budget(stage2_params: int, stage1_params: int = STAGE1_EXACT_PARAMS) -> dict[str, int | float | bool]:
    """Verify combined Stage 1 + Stage 2 parameter count stays strictly <= 4.0B."""
    total = int(stage1_params) + int(stage2_params)
    within = total <= MAX_COMBINED_PARAMS
    report = {
        "stage1_params": int(stage1_params),
        "stage2_params": int(stage2_params),
        "combined_params": total,
        "combined_billions": round(total / 1e9, 4),
        "budget_limit": MAX_COMBINED_PARAMS,
        "headroom_params": MAX_COMBINED_PARAMS - total,
        "within_4b_budget": within,
    }
    if not within:
        raise ValueError(
            f"4B budget exceeded! Stage 1 ({stage1_params:,}) + Stage 2 ({stage2_params:,}) "
            f"= {total:,} > {MAX_COMBINED_PARAMS:,}."
        )
    return report
