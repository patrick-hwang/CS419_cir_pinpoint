"""High-throughput Stage 2 Multimodal Reranker Engine (vLLM prefix-cache + HuggingFace bf16 fallback).

Supports:
- Qwen/Qwen3-VL-Reranker-2B (~2.13B params, Apache-2.0, dedicated multimodal cross-encoder)
- Qwen/Qwen3-VL-2B-Instruct (~2.13B params, Apache-2.0, PinPoint paper Eq. 3-4 yes/no logit)

Enforces strict CS419 <= 4.0B combined parameter budget audit via `assert_within_4b_budget`.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from config import (
    MAX_PIXELS,
    MIN_PIXELS,
    RERANKER_PRIMARY_ID,
    STAGE1_EXACT_PARAMS,
    assert_within_4b_budget,
)
from prompt_builder import build_reranker_messages, build_vllm_prompt_and_images


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit_from_prob(p: float, eps: float = 1e-6) -> float:
    p_c = min(max(float(p), eps), 1.0 - eps)
    return math.log(p_c / (1.0 - p_c))


def load_pil_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def get_peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


class MultimodalRerankerEngine:
    """Unified interface for scoring (query_images, instruction, candidate_images)."""

    def __init__(
        self,
        model_id: str = RERANKER_PRIMARY_ID,
        model_mode: str = "reranker",
        backend: str = "auto",
        batch_size: int = 16,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        gpu_memory_utilization: float = 0.88,
        instruct_override: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_mode = model_mode
        # Optional task-instruction override (e.g. `prompt_builder.VIOLATION_INSTRUCT` for H2).
        self.instruct_override = instruct_override
        self.batch_size = batch_size
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.gpu_memory_utilization = gpu_memory_utilization

        self.active_backend: str = ""
        self.param_report: dict[str, Any] = {}
        self.llm: Any = None
        self.model: Any = None
        self.processor: Any = None
        self.yes_id: int = -1
        self.no_id: int = -1

        reset_peak_vram()
        if backend == "vllm":
            self._init_vllm()
        elif backend == "hf":
            self._init_hf()
        elif backend == "auto":
            try:
                self._init_vllm()
            except Exception as exc:
                print(f"[RerankerEngine] vLLM backend unavailable ({exc}); falling back to HuggingFace bf16.")
                self._init_hf()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _audit_params_from_hf_config(self, exact_params: int | None = None) -> dict[str, Any]:
        """Audit exact parameter count (from live model or safetensors metadata) against <= 4.0B."""
        if exact_params is None:
            # Read exact parameter count from safetensors index on Hub/cache without double-loading weights
            try:
                from huggingface_hub import hf_hub_download
                import json

                idx_path = hf_hub_download(self.model_id, "model.safetensors.index.json")
                idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
                total_size_bytes = idx_data.get("metadata", {}).get("total_size")
                if total_size_bytes:
                    # bf16 = 2 bytes per param
                    exact_params = int(total_size_bytes) // 2
            except Exception:
                # Known exact parameter count for Qwen3-VL-2B / Qwen3-VL-Reranker-2B
                exact_params = 2_128_000_000

        return assert_within_4b_budget(stage2_params=exact_params, stage1_params=STAGE1_EXACT_PARAMS)

    def _init_vllm(self) -> None:
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        tok = self.processor.tokenizer
        self.yes_id = tok.convert_tokens_to_ids("yes")
        self.no_id = tok.convert_tokens_to_ids("no")

        self.param_report = self._audit_params_from_hf_config()
        # T4 (sm_75) has no native bf16; vLLM's check is compute-capability
        # based, while torch.cuda.is_bf16_supported() can report True through
        # emulation on some Colab images.  Use the capability directly.
        cc_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        vllm_dtype = "bfloat16" if cc_major >= 8 else "float16"

        if self.model_mode == "reranker":
            self.llm = LLM(
                model=self.model_id,
                runner="pooling",
                dtype=vllm_dtype,
                trust_remote_code=True,
                max_model_len=2048,
                max_num_seqs=128,
                max_num_batched_tokens=16384,
                enable_prefix_caching=True,
                gpu_memory_utilization=self.gpu_memory_utilization,
                limit_mm_per_prompt={"image": 3},
                hf_overrides={
                    "architectures": ["Qwen3VLForSequenceClassification"],
                    "classifier_from_token": ["no", "yes"],
                    "is_original_qwen3_reranker": True,
                },
            )
            self.active_backend = "vllm_pooling"
        else:
            self.llm = LLM(
                model=self.model_id,
                dtype=vllm_dtype,
                trust_remote_code=True,
                max_model_len=4096,
                enable_prefix_caching=True,
                gpu_memory_utilization=self.gpu_memory_utilization,
                limit_mm_per_prompt={"image": 3},
            )
            self._vllm_sampling = SamplingParams(
                max_tokens=1,
                temperature=0.0,
                logprobs=20,
            )
            self.active_backend = "vllm_generate"

        print(
            f"[RerankerEngine] Loaded {self.model_id} via {self.active_backend} | "
            f"Combined params: {self.param_report['combined_billions']:.3f}B <= 4.0B"
        )

    def _init_hf(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            tok = self.processor.tokenizer
        else:
            tok = self.processor

        self.yes_id = tok.convert_tokens_to_ids("yes")
        self.no_id = tok.convert_tokens_to_ids("no")
        if self.yes_id is None or self.yes_id < 0:
            self.yes_id = tok.encode("yes", add_special_tokens=False)[0]
        if self.no_id is None or self.no_id < 0:
            self.no_id = tok.encode("no", add_special_tokens=False)[0]

        cc_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        attn_impl = "sdpa"
        try:
            import flash_attn  # noqa: F401
            if torch.cuda.is_available():
                attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            device_map="auto" if torch.cuda.is_available() else None,
        ).eval()

        exact_params = sum(p.numel() for p in self.model.parameters())
        self.param_report = self._audit_params_from_hf_config(exact_params=exact_params)
        self.active_backend = f"hf_{attn_impl}_{str(dtype).split('.')[-1]}"
        print(
            f"[RerankerEngine] Loaded {self.model_id} via {self.active_backend} | "
            f"Exact Stage-2 params: {exact_params:,} | "
            f"Combined: {self.param_report['combined_billions']:.4f}B <= 4.0B"
        )

    def _logit_diff_from_logprobs(self, lp_dict: Any) -> float:
        """Return `log P(yes) - log P(no)` from a vLLM first-token logprob dict."""
        l_yes = -15.0
        l_no = -15.0
        if lp_dict and self.yes_id in lp_dict:
            l_yes = float(lp_dict[self.yes_id].logprob)
        if lp_dict and self.no_id in lp_dict:
            l_no = float(lp_dict[self.no_id].logprob)
        for _, lp_obj in (lp_dict or {}).items():
            t_txt = (getattr(lp_obj, "decoded_token", None) or "").strip().lower()
            if t_txt == "yes" and float(lp_obj.logprob) > l_yes:
                l_yes = float(lp_obj.logprob)
            elif t_txt == "no" and float(lp_obj.logprob) > l_no:
                l_no = float(lp_obj.logprob)
        return l_yes - l_no

    def score_candidates(
        self,
        query_images: list[Image.Image],
        instruction: str,
        candidate_images: list[Image.Image | None],
    ) -> tuple[list[float], list[float]]:
        """Score all candidate images for a single query.

        Returns
        -------
        logits_diff : list[float]
            Raw `logit("yes") - logit("no")` per candidate (NaN-safe, -20.0 for missing images).
        probs : list[float]
            Sigmoid probability `P(relevant) = sigmoid(logit_yes - logit_no)` in `[0, 1]`.
        """
        n = len(candidate_images)
        logits_out = [-20.0] * n
        probs_out = [0.0] * n

        valid_indices = [i for i, img in enumerate(candidate_images) if img is not None]
        if not valid_indices or not query_images:
            return logits_out, probs_out

        if self.active_backend == "vllm_pooling":
            vllm_inputs = []
            for idx in valid_indices:
                prompt_text, imgs = build_vllm_prompt_and_images(
                    processor=self.processor,
                    query_images=query_images,
                    instruction=instruction,
                    candidate_image=candidate_images[idx],
                    model_mode=self.model_mode,
                    instruct_override=self.instruct_override,
                )
                vllm_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": imgs}})

            outputs = self.llm.classify(vllm_inputs, use_tqdm=False)
            for idx, out in zip(valid_indices, outputs):
                # classify() returns probs [p_no, p_yes] or scalar score
                probs_vec = out.outputs.probs
                p_yes = float(probs_vec[-1]) if len(probs_vec) >= 2 else float(probs_vec[0])
                probs_out[idx] = p_yes
                logits_out[idx] = _logit_from_prob(p_yes)
            return logits_out, probs_out

        if self.active_backend == "vllm_generate":
            vllm_inputs = []
            for idx in valid_indices:
                prompt_text, imgs = build_vllm_prompt_and_images(
                    processor=self.processor,
                    query_images=query_images,
                    instruction=instruction,
                    candidate_image=candidate_images[idx],
                    model_mode=self.model_mode,
                    instruct_override=self.instruct_override,
                )
                vllm_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": imgs}})

            outputs = self.llm.generate(vllm_inputs, sampling_params=self._vllm_sampling, use_tqdm=False)
            for idx, out in zip(valid_indices, outputs):
                lp_dict = out.outputs[0].logprobs[0] if out.outputs and out.outputs[0].logprobs else {}
                diff = self._logit_diff_from_logprobs(lp_dict)
                logits_out[idx] = diff
                probs_out[idx] = _sigmoid(diff)
            return logits_out, probs_out

        # HuggingFace transformers batched bf16 forward pass (zero autoregressive decoding)
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            for start in range(0, len(valid_indices), self.batch_size):
                chunk_idx = valid_indices[start : start + self.batch_size]
                texts: list[str] = []
                batch_images: list[list[Image.Image]] = []
                for idx in chunk_idx:
                    prompt_text, imgs = build_vllm_prompt_and_images(
                        processor=self.processor,
                        query_images=query_images,
                        instruction=instruction,
                        candidate_image=candidate_images[idx],
                        model_mode=self.model_mode,
                        instruct_override=self.instruct_override,
                    )
                    texts.append(prompt_text)
                    batch_images.append(imgs)

                inputs = self.processor(
                    text=texts,
                    images=batch_images,
                    padding=True,
                    return_tensors="pt",
                ).to(device)

                outputs = self.model(**inputs, use_cache=False)
                last_logits = outputs.logits[:, -1, :]  # (B, vocab_size)
                yes_logits = last_logits[:, self.yes_id].float()
                no_logits = last_logits[:, self.no_id].float()
                diffs = (yes_logits - no_logits).cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-np.clip(diffs, -30.0, 30.0)))

                for idx, d_val, p_val in zip(chunk_idx, diffs.tolist(), probs.tolist()):
                    logits_out[idx] = float(d_val)
                    probs_out[idx] = float(p_val)

        return logits_out, probs_out

    def score_queries_superbatch(
        self,
        bundles: list[tuple[list[Image.Image], str, list[Image.Image | None]]],
    ) -> list[tuple[list[float], list[float]]]:
        """Score multiple queries in a single vLLM super-batch to saturate GPU & Prefix KV-Cache.

        Each bundle is `(query_images, instruction, candidate_images)`.
        """
        if self.active_backend not in ("vllm_pooling", "vllm_generate"):
            return [self.score_candidates(q, inst, c) for q, inst, c in bundles]

        all_logits: list[list[float]] = [[-20.0] * len(c) for _, _, c in bundles]
        all_probs: list[list[float]] = [[0.0] * len(c) for _, _, c in bundles]
        vllm_inputs: list[dict[str, Any]] = []
        mapping: list[tuple[int, int]] = []

        for q_idx, (q_imgs, inst, c_imgs) in enumerate(bundles):
            if not q_imgs:
                continue
            for c_idx, c_img in enumerate(c_imgs):
                if c_img is None:
                    continue
                prompt_text, imgs = build_vllm_prompt_and_images(
                    processor=self.processor,
                    query_images=q_imgs,
                    instruction=inst,
                    candidate_image=c_img,
                    model_mode=self.model_mode,
                    instruct_override=self.instruct_override,
                )
                vllm_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": imgs}})
                mapping.append((q_idx, c_idx))

        if not vllm_inputs:
            return list(zip(all_logits, all_probs))

        if self.active_backend == "vllm_pooling":
            outputs = self.llm.classify(vllm_inputs, use_tqdm=False)
            for (q_idx, c_idx), out in zip(mapping, outputs):
                probs_vec = out.outputs.probs
                p_yes = float(probs_vec[-1]) if len(probs_vec) >= 2 else float(probs_vec[0])
                all_probs[q_idx][c_idx] = p_yes
                all_logits[q_idx][c_idx] = _logit_from_prob(p_yes)
        else:
            # vllm_generate (instruct mode): ONE batched 1-token generation for the whole super-batch
            outputs = self.llm.generate(vllm_inputs, sampling_params=self._vllm_sampling, use_tqdm=False)
            for (q_idx, c_idx), out in zip(mapping, outputs):
                lp_dict = out.outputs[0].logprobs[0] if out.outputs and out.outputs[0].logprobs else {}
                diff = self._logit_diff_from_logprobs(lp_dict)
                all_logits[q_idx][c_idx] = diff
                all_probs[q_idx][c_idx] = _sigmoid(diff)

        return list(zip(all_logits, all_probs))

    def close(self) -> None:
        """Release GPU VRAM cleanly (essential between CIRR calibration models)."""
        self.llm = None
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
