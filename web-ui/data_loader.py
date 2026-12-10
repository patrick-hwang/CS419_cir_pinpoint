"""Multi-model data store, automatic evaluator, and Ground Truth comparison engine for PinPoint Web UI."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PINPOINT_RAW_BASE = "https://raw.githubusercontent.com/pinterest/pinpoint-dataset/main"
PINPOINT_CDN_TEMPLATE = "https://i.pinimg.com/736x/{s0}/{s1}/{s2}/{sig}.jpg"
EVAL_KS: tuple[int, ...] = (1, 5, 10, 25, 50)
BUILTIN_MODEL_ID = "mmret_large_stage1"
BUILTIN_STAGE2_PURE_ID = "stage2_pure_rerank"
BUILTIN_STAGE2_FUSED_ID = "stage2_calibrated_fusion"

# Official GitHub baseline metadata for CS419 <= 4B parameter compliance labeling
GITHUB_MODEL_META: dict[str, dict[str, str]] = {
    "gpt5_text_premerge_reranked_standardized": {"label": "GPT-5 Premerge + Qwen2.5-VL-7B", "params": "Proprietary + 7B", "tier": "api"},
    "gpt5_text_premerge_standardized": {"label": "GPT-5 Text Premerge", "params": "Proprietary API", "tier": "api"},
    "gpt5_text_postmerge_standardized": {"label": "GPT-5 Text Postmerge", "params": "Proprietary API", "tier": "api"},
    "bge_vl_mllm_s1_retrieval_results_licensed_reranked": {"label": "BGE-VL-MLLM-S1 + Qwen2.5-VL-7B", "params": "~15B (8B+7B)", "tier": "over4b"},
    "bge_vl_mllm_s1_retrieval_results_licensed": {"label": "BGE-VL-MLLM-S1", "params": "~8.0B", "tier": "over4b"},
    "bge_vl_mllm_s2_retrieval_results_licensed": {"label": "BGE-VL-MLLM-S2", "params": "~8.0B", "tier": "over4b"},
    "bge_vl_clip_large_retrieval_results_licensed": {"label": "BGE-VL-CLIP-Large (MMRet-L)", "params": "0.43B", "tier": "sub4b"},
    "metaclip2_retrieval_results_combined": {"label": "MetaCLIP 2 (Combined)", "params": "~0.9B", "tier": "sub4b"},
    "metaclip2_slerp_retrieval_results_licensed": {"label": "MetaCLIP 2 (SLERP)", "params": "~0.9B", "tier": "sub4b"},
    "metaclip2_retrieval_results_text_only": {"label": "MetaCLIP 2 (Text Only)", "params": "~0.9B", "tier": "sub4b"},
    "metaclip2_retrieval_results_image_only": {"label": "MetaCLIP 2 (Image Only)", "params": "~0.9B", "tier": "sub4b"},
}


def signature_to_url(sig: str) -> str:
    if not sig or len(sig) < 6:
        return ""
    return PINPOINT_CDN_TEMPLATE.format(s0=sig[:2], s1=sig[2:4], s2=sig[4:6], sig=sig)


def _to_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if not isinstance(val, list):
        return []
    return [str(x) for x in val if x is not None]


def normalize_qid(query_id: Any) -> str:
    s = str(query_id).strip()
    if s.startswith("query_"):
        return s[6:].zfill(5)
    return s.zfill(5)


def slugify_model_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or f"model_{int(time.time())}"


def ensure_file_from_github(local_path: Path, remote_filename: str) -> Path:
    """Download ``remote_filename`` from pinterest/pinpoint-dataset if not cached locally."""
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{PINPOINT_RAW_BASE}/{remote_filename}"
    print(f"Downloading {remote_filename} from GitHub -> {local_path} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(local_path)
    return local_path


def calc_metrics_at_k(retrieved: list[str], relevant_set: set[str], num_rel: int, k: int) -> tuple[float, float, float]:
    """Exact PinPoint formula for (precision@k, recall@k, ap@k)."""
    if num_rel == 0:
        return 0.0, 0.0, 0.0
    ret_k = retrieved[:k]
    hits = 0
    ap_sum = 0.0
    for i, item in enumerate(ret_k):
        if item in relevant_set:
            hits += 1
            ap_sum += hits / (i + 1)
    precision = hits / k if k > 0 else 0.0
    recall = hits / num_rel
    ap = ap_sum / min(num_rel, k)
    return precision, recall, ap


def calc_neg_recall_at_k(retrieved: list[str], neg_set: set[str], num_neg: int, k: int) -> float:
    if num_neg == 0:
        return 0.0
    neg_hits = sum(1 for item in retrieved[:k] if item in neg_set)
    return neg_hits / min(num_neg, k)


def aggregate_split(df: pd.DataFrame, split_name: str, ks: tuple[int, ...] = EVAL_KS) -> dict[str, Any]:
    row: dict[str, Any] = {
        "split": split_name,
        "total_queries": int(len(df)),
    }
    if len(df) == 0:
        return row
    for k in ks:
        row[f"mAP@{k}"] = float(df[f"ap@{k}"].mean())
        row[f"Recall@{k}"] = float(df[f"recall@{k}"].mean())
        row[f"Precision@{k}"] = float(df[f"precision@{k}"].mean())
        row[f"mAP@{k}_noNeg"] = float(df[f"ap@{k}_noNeg"].mean())
        row[f"NegRecall@{k}"] = float(df[f"neg_recall@{k}"].mean())
    row["delta_mAP@10_noNeg"] = row["mAP@10_noNeg"] - row["mAP@10"]

    grp_ranges = []
    for _, grp in df.groupby(["query_image_signature", "query_image_signature2"], dropna=False):
        if len(grp) > 1:
            grp_ranges.append(float(grp["ap@10"].max() - grp["ap@10"].min()))
    row["ling_sens_range"] = float(np.mean(grp_ranges)) if grp_ranges else 0.0
    return row


def discover_builtin_eval_dir(explicit_dir: Path | None = None) -> Path | None:
    web_root = Path(__file__).resolve().parent
    cir_root = web_root.parent
    candidates = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.extend(
        [
            cir_root / "stage-1-MMRet-large" / "eval_results" / "eval_stage1",
            cir_root / "stage-1-MMRet-large" / "eval_results",
            web_root / "data" / "eval_stage1",
        ]
    )
    for cand in candidates:
        if (cand / "per_query_eval.parquet").exists() and (cand / "metrics_summary.json").exists():
            return cand
    return None


def discover_builtin_stage2_dirs() -> list[tuple[str, str, Path]]:
    """Auto-discover Stage 2 Pure & Calibrated Fusion evaluation folders if present."""
    cir_root = Path(__file__).resolve().parent.parent
    s2_base = cir_root / "stage-2-reranker" / "eval_results"
    found: list[tuple[str, str, Path]] = []
    specs = [
        (BUILTIN_STAGE2_FUSED_ID, "MMRet-Large + Qwen3-VL-Reranker-2B Fusion (a=0.50)", s2_base / "stage2_calibrated_fusion"),
        (BUILTIN_STAGE2_PURE_ID, "MMRet-Large + Qwen3-VL-Reranker-2B (Pure)", s2_base / "stage2_pure_rerank"),
    ]
    for mid, default_name, folder in specs:
        if (folder / "per_query_eval.parquet").exists() and (folder / "metrics_summary.json").exists():
            try:
                sm = json.loads((folder / "metrics_summary.json").read_text(encoding="utf-8"))
                dname = str(sm.get("model_id") or default_name)
            except Exception:
                dname = default_name
            found.append((mid, dname, folder))
    return found


class ModelRunData:
    """Holds evaluated per-query records and aggregated summary for a single model."""

    def __init__(
        self,
        model_id: str,
        display_name: str,
        builtin: bool,
        summary: dict[str, Any],
        by_qid: dict[str, dict[str, Any]],
        source_dir: Path,
    ) -> None:
        self.model_id = model_id
        self.display_name = display_name
        self.builtin = builtin
        self.summary = summary
        self.by_qid = by_qid
        self.source_dir = source_dir


class PinPointStore:
    """Multi-model store uniting ground truth, Stage 1 results, and user-added model runs."""

    def __init__(self, eval_dir: Path | None = None, data_dir: Path | None = None) -> None:
        self.web_root = Path(__file__).resolve().parent
        self.data_dir = data_dir or (self.web_root / "data")
        self.models_dir = self.data_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.builtin_eval_dir = discover_builtin_eval_dir(eval_dir)

        gt_path = ensure_file_from_github(self.data_dir / "pinpoint_licensed.parquet", "pinpoint_licensed.parquet")
        gh_metrics_path = ensure_file_from_github(self.data_dir / "metrics.csv", "metrics.csv")

        self.gh_baselines: list[dict[str, Any]] = pd.read_csv(gh_metrics_path).to_dict(orient="records")

        # Load Ground Truth once
        gt_df = pd.read_parquet(gt_path)
        self.gt_meta_list: list[dict[str, Any]] = []
        self.gt_by_qid: dict[str, dict[str, Any]] = {}
        self.paraphrase_groups: dict[tuple[str, str], list[str]] = {}
        categories_set: set[str] = set()

        for row in gt_df.to_dict(orient="records"):
            qid = normalize_qid(row["query_id"])
            s1 = str(row["query_image_signature"])
            s2_raw = row.get("query_image_signature2")
            s2 = "" if (s2_raw is None or str(s2_raw) in ("None", "nan", "")) else str(s2_raw)
            pos = _to_str_list(row.get("positive_candidates", []))
            negative_labels = row.get("negative_candidates")
            neg = _to_str_list(negative_labels)
            cat = str(row["query_category"])
            qtype = str(row.get("query_type") or "")

            entry = {
                "query_id": qid,
                "query_image_signature": s1,
                "query_image_signature2": s2,
                "instruction": str(row["instruction"]),
                "is_single": bool(row["is_single"]),
                "query_category": cat,
                "query_type": qtype,
                "l1_interest": str(row.get("l1_interest") or "Unknown"),
                "skin_tone_bucket": str(row.get("skin_tone_bucket") or "N/A"),
                "is_question": bool(row.get("is_question", False)),
                "length_category": str(row.get("length_category") or "Unknown"),
                "positives": pos,
                "negatives": neg,
                "num_positives": len(pos),
                "num_negatives": len(neg),
                # The PinPoint evaluator counts all label slots in the NegRecall denominator.
                "negative_label_count": len(negative_labels) if negative_labels is not None else 0,
            }
            self.gt_meta_list.append(entry)
            self.gt_by_qid[qid] = entry
            categories_set.add(cat)
            self.paraphrase_groups.setdefault((s1, s2), []).append(qid)

        self.categories: list[str] = sorted(categories_set)
        self.models: dict[str, ModelRunData] = {}
        self.reload_all_models()

    def _load_model_from_cache_dir(
        self,
        model_id: str,
        display_name: str,
        builtin: bool,
        folder: Path,
    ) -> ModelRunData:
        summary = json.loads((folder / "metrics_summary.json").read_text(encoding="utf-8"))
        pq_df = pd.read_parquet(folder / "per_query_eval.parquet")
        by_qid: dict[str, dict[str, Any]] = {}
        for row in pq_df.to_dict(orient="records"):
            qid = normalize_qid(row["query_id"])
            ret_items = _to_str_list(row.get("retrieved_items", []))
            ret_scores_raw = row.get("retrieved_scores", [])
            if hasattr(ret_scores_raw, "tolist"):
                ret_scores_raw = ret_scores_raw.tolist()
            ret_scores = [float(x) for x in ret_scores_raw] if ret_scores_raw is not None else []
            s1_raw = row.get("stage1_scores", [])
            if hasattr(s1_raw, "tolist"):
                s1_raw = s1_raw.tolist()
            s1_scores = [float(x) for x in s1_raw] if s1_raw is not None else []
            s2_raw = row.get("stage2_probs", [])
            if hasattr(s2_raw, "tolist"):
                s2_raw = s2_raw.tolist()
            s2_probs = [float(x) for x in s2_raw] if s2_raw is not None else []
            by_qid[qid] = {
                "retrieved_items": ret_items,
                "retrieved_scores": ret_scores,
                "stage1_scores": s1_scores,
                "stage2_probs": s2_probs,
                "ap@1": float(row["ap@1"]),
                "ap@5": float(row["ap@5"]),
                "ap@10": float(row["ap@10"]),
                "ap@25": float(row["ap@25"]),
                "ap@50": float(row["ap@50"]),
                "recall@1": float(row["recall@1"]),
                "recall@5": float(row["recall@5"]),
                "recall@10": float(row["recall@10"]),
                "recall@25": float(row["recall@25"]),
                "recall@50": float(row["recall@50"]),
                "precision@10": float(row["precision@10"]),
                "neg_recall@10": float(row["neg_recall@10"]),
                "ap@10_noNeg": float(row["ap@10_noNeg"]),
            }
        return ModelRunData(
            model_id=model_id,
            display_name=display_name,
            builtin=builtin,
            summary=summary,
            by_qid=by_qid,
            source_dir=folder,
        )

    def _evaluate_predictions_dict(
        self,
        raw_preds: dict[str, Any],
        model_id: str,
        display_name: str,
        target_dir: Path,
    ) -> ModelRunData:
        """Validate and evaluate a PinPoint prediction JSON against ground truth, caching parquet & summary."""
        if not isinstance(raw_preds, dict) or len(raw_preds) == 0:
            raise ValueError("File JSON phải là một object ánh xạ từ query_id sang {'retrieved_items': [...]}.")

        norm_preds: dict[str, tuple[list[str], list[float]]] = {}
        for raw_k, val in raw_preds.items():
            qid = normalize_qid(raw_k)
            if isinstance(val, dict):
                items = val.get("retrieved_items")
                if not isinstance(items, list):
                    raise ValueError(f"Query '{raw_k}' thiếu trường 'retrieved_items' dạng danh sách (list).")
                sigs = [str(s) for s in items[:50]]
                raw_scores = val.get("scores")
                if isinstance(raw_scores, list) and len(raw_scores) >= len(sigs):
                    scores = [float(x) for x in raw_scores[: len(sigs)]]
                else:
                    scores = []
            elif isinstance(val, list):
                # Also gracefully accept {"00001": ["sig1", "sig2", ...]}
                sigs = [str(s) for s in val[:50]]
                scores = []
            else:
                raise ValueError(f"Định dạng giá trị tại query '{raw_k}' không hợp lệ.")
            norm_preds[qid] = (sigs, scores)

        matched_count = sum(1 for g in self.gt_meta_list if g["query_id"] in norm_preds)
        if matched_count == 0:
            raise ValueError("Không có query_id nào khớp với bộ PinPoint (00001..07635). Hãy kiểm tra lại khóa query_id.")

        per_query_rows: list[dict[str, Any]] = []
        for g in self.gt_meta_list:
            qid = g["query_id"]
            ret_sigs, ret_scores = norm_preds.get(qid, ([], []))
            pos = g["positives"]
            neg = g["negatives"]
            pos_set = set(pos)
            neg_set = set(neg)
            ret_no_neg = [s for s in ret_sigs if s not in neg_set]

            pq: dict[str, Any] = {
                "query_id": qid,
                "query_image_signature": g["query_image_signature"],
                "query_image_signature2": g["query_image_signature2"],
                "instruction": g["instruction"],
                "is_single": g["is_single"],
                "query_category": g["query_category"],
                "query_type": g["query_type"],
                "num_positives": g["num_positives"],
                "num_negatives": g["num_negatives"],
                "retrieved_items": ret_sigs,
                "retrieved_scores": ret_scores,
            }
            for k in EVAL_KS:
                p, r, ap = calc_metrics_at_k(ret_sigs, pos_set, len(pos), k)
                _, _, ap_noneg = calc_metrics_at_k(ret_no_neg, pos_set, len(pos), k)
                nr = calc_neg_recall_at_k(ret_sigs, neg_set, g["negative_label_count"], k)
                pq[f"precision@{k}"] = p
                pq[f"recall@{k}"] = r
                pq[f"ap@{k}"] = ap
                pq[f"ap@{k}_noNeg"] = ap_noneg
                pq[f"neg_recall@{k}"] = nr
            per_query_rows.append(pq)

        pq_df = pd.DataFrame(per_query_rows)
        summary_rows = [
            aggregate_split(pq_df, "ALL"),
            aggregate_split(pq_df[pq_df["is_single"]], "SINGLE"),
            aggregate_split(pq_df[~pq_df["is_single"]], "MULTI"),
        ]
        category_rows = [
            aggregate_split(grp, str(cat))
            for cat, grp in pq_df.groupby("query_category")
        ]
        category_rows.sort(key=lambda x: x["total_queries"], reverse=True)

        summary_payload = {
            "model_id": display_name,
            "slug": model_id,
            "matched_queries": matched_count,
            "total_queries": int(len(pq_df)),
            "eval_ks": list(EVAL_KS),
            "splits": summary_rows,
            "by_category": category_rows,
        }

        target_dir.mkdir(parents=True, exist_ok=True)
        pq_df.to_parquet(target_dir / "per_query_eval.parquet", index=False)
        (target_dir / "metrics_summary.json").write_text(
            json.dumps(summary_payload, indent=2), encoding="utf-8"
        )
        (target_dir / "model_meta.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "display_name": display_name,
                    "matched_queries": matched_count,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return self._load_model_from_cache_dir(model_id, display_name, builtin=False, folder=target_dir)

    def reload_all_models(self) -> list[dict[str, Any]]:
        """Load the built-in Stage 1 model plus any cached or dropped JSON models in data/models/."""
        loaded: dict[str, ModelRunData] = {}

        # Load Stage 2 built-in results first if present so Fusion is default active
        for s2_id, s2_name, s2_dir in discover_builtin_stage2_dirs():
            loaded[s2_id] = self._load_model_from_cache_dir(
                model_id=s2_id,
                display_name=s2_name,
                builtin=True,
                folder=s2_dir,
            )

        if self.builtin_eval_dir is not None:
            loaded[BUILTIN_MODEL_ID] = self._load_model_from_cache_dir(
                model_id=BUILTIN_MODEL_ID,
                display_name="MMRet-Large Stage 1 (0.43B, Ours)",
                builtin=True,
                folder=self.builtin_eval_dir,
            )

        # Scan standalone .json files dropped directly into data/models/
        for json_file in sorted(self.models_dir.glob("*.json")):
            slug = slugify_model_id(json_file.stem)
            target_dir = self.models_dir / slug
            if not (target_dir / "per_query_eval.parquet").exists():
                try:
                    raw_preds = json.loads(json_file.read_text(encoding="utf-8"))
                    self._evaluate_predictions_dict(
                        raw_preds=raw_preds,
                        model_id=slug,
                        display_name=json_file.stem,
                        target_dir=target_dir,
                    )
                except Exception as exc:
                    print(f"Skipping invalid model JSON {json_file.name}: {exc}")

        # Load all evaluated model subdirectories in data/models/
        for subdir in sorted(self.models_dir.iterdir()):
            if not subdir.is_dir():
                continue
            if (subdir / "per_query_eval.parquet").exists() and (subdir / "metrics_summary.json").exists():
                meta_file = subdir / "model_meta.json"
                if meta_file.exists():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    m_id = str(meta.get("model_id") or subdir.name)
                    d_name = str(meta.get("display_name") or subdir.name)
                else:
                    m_id = subdir.name
                    d_name = subdir.name
                loaded[m_id] = self._load_model_from_cache_dir(
                    model_id=m_id,
                    display_name=d_name,
                    builtin=False,
                    folder=subdir,
                )

        self.models = loaded
        print(f"PinPointStore loaded {len(self.models)} model(s): {list(self.models.keys())}")
        return self.list_models()

    def add_uploaded_model(self, raw_bytes: bytes, filename: str, display_name: str = "") -> dict[str, Any]:
        try:
            raw_preds = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Không thể đọc định dạng UTF-8 JSON: {exc}") from exc

        clean_name = display_name.strip() or Path(filename).stem or "Custom Model"
        base_slug = slugify_model_id(clean_name)
        if base_slug == BUILTIN_MODEL_ID:
            base_slug = f"{base_slug}_custom"

        slug = base_slug
        counter = 2
        while slug in self.models and self.models[slug].builtin:
            slug = f"{base_slug}_{counter}"
            counter += 1

        target_dir = self.models_dir / slug
        run_data = self._evaluate_predictions_dict(
            raw_preds=raw_preds,
            model_id=slug,
            display_name=clean_name,
            target_dir=target_dir,
        )
        self.models[slug] = run_data
        return self._format_model_info(run_data)

    def delete_model(self, model_id: str) -> None:
        if model_id not in self.models:
            raise KeyError(f"Model '{model_id}' không tồn tại.")
        if self.models[model_id].builtin:
            raise ValueError("Không thể xóa mô hình mặc định của hệ thống.")
        folder = self.models[model_id].source_dir
        if folder.exists() and folder.parent == self.models_dir:
            shutil.rmtree(folder, ignore_errors=True)
        raw_json = self.models_dir / f"{model_id}.json"
        if raw_json.exists():
            raw_json.unlink(missing_ok=True)
        del self.models[model_id]

    def _resolve_model(self, model_id: str | None) -> ModelRunData:
        if model_id and model_id in self.models:
            return self.models[model_id]
        if BUILTIN_STAGE2_FUSED_ID in self.models:
            return self.models[BUILTIN_STAGE2_FUSED_ID]
        if BUILTIN_STAGE2_PURE_ID in self.models:
            return self.models[BUILTIN_STAGE2_PURE_ID]
        if BUILTIN_MODEL_ID in self.models:
            return self.models[BUILTIN_MODEL_ID]
        if self.models:
            return next(iter(self.models.values()))
        raise RuntimeError("Chưa có mô hình nào được nạp trong hệ thống.")

    def _format_model_info(self, m: ModelRunData) -> dict[str, Any]:
        all_split = next((s for s in m.summary.get("splits", []) if s["split"] == "ALL"), {})
        diag = m.summary.get("diagnostics", {})
        param_audit = diag.get("param_audit", {}) if isinstance(diag, dict) else {}
        return {
            "model_id": m.model_id,
            "display_name": m.display_name,
            "builtin": m.builtin,
            "total_queries": m.summary.get("total_queries", 7635),
            "matched_queries": m.summary.get("matched_queries", m.summary.get("total_queries", 7635)),
            "mAP@1": all_split.get("mAP@1", 0.0),
            "mAP@5": all_split.get("mAP@5", 0.0),
            "mAP@10": all_split.get("mAP@10", 0.0),
            "mAP@50": all_split.get("mAP@50", 0.0),
            "Recall@10": all_split.get("Recall@10", 0.0),
            "Recall@50": all_split.get("Recall@50", 0.0),
            "NegRecall@10": all_split.get("NegRecall@10", 0.0),
            "delta_mAP@10_noNeg": all_split.get("delta_mAP@10_noNeg", 0.0),
            "ling_sens_range": all_split.get("ling_sens_range", 0.0),
            "params_billions": param_audit.get("combined_billions", 0.43 if m.model_id == BUILTIN_MODEL_ID else None),
            "splits": m.summary.get("splits", []),
        }

    def list_models(self) -> list[dict[str, Any]]:
        return [self._format_model_info(m) for m in self.models.values()]

    def get_sample_template(self) -> dict[str, Any]:
        sample: dict[str, Any] = {}
        for g in self.gt_meta_list[:3]:
            qid = g["query_id"]
            cands = (g["positives"][:2] + g["negatives"][:3])[:5]
            sample[qid] = {
                "retrieved_items": cands,
                "scores": [round(0.85 - 0.04 * idx, 4) for idx in range(len(cands))],
            }
        return sample

    def _compute_subgroups(self, model: ModelRunData) -> dict[str, list[dict[str, Any]]]:
        """Compute subgroup mAP@10 / Recall@10 / NegRecall@10 across PinPoint metadata fields."""
        buckets: dict[str, dict[str, list[tuple[float, float, float]]]] = {
            "domain": {},
            "speech": {},
            "length": {},
            "skin_tone": {},
        }
        for g in self.gt_meta_list:
            m = model.by_qid.get(g["query_id"])
            if m is None:
                continue
            vals = (m["ap@10"], m["recall@10"], m["neg_recall@10"])
            buckets["domain"].setdefault(g["l1_interest"], []).append(vals)
            speech_lbl = "Câu hỏi (Question)" if g["is_question"] else "Câu mệnh lệnh (Imperative)"
            buckets["speech"].setdefault(speech_lbl, []).append(vals)
            buckets["length"].setdefault(g["length_category"], []).append(vals)
            st = g["skin_tone_bucket"]
            if st and st not in ("None", "nan", "N/A"):
                buckets["skin_tone"].setdefault(st, []).append(vals)

        out: dict[str, list[dict[str, Any]]] = {}
        for key, grp_map in buckets.items():
            rows = []
            for name, vlist in grp_map.items():
                arr = np.asarray(vlist, dtype=np.float64)
                rows.append(
                    {
                        "name": name,
                        "count": int(len(vlist)),
                        "mAP@10": float(arr[:, 0].mean()),
                        "Recall@10": float(arr[:, 1].mean()),
                        "NegRecall@10": float(arr[:, 2].mean()),
                    }
                )
            rows.sort(key=lambda r: r["count"], reverse=True)
            out[key] = rows
        return out

    def get_overview(self, model_id: str | None = None, compare_id: str | None = None) -> dict[str, Any]:
        primary = self._resolve_model(model_id)
        if compare_id is None and primary.model_id != BUILTIN_MODEL_ID and BUILTIN_MODEL_ID in self.models:
            compare = self.models[BUILTIN_MODEL_ID]
        else:
            compare = self.models.get(compare_id) if compare_id and compare_id != primary.model_id else None

        enriched_gh = []
        for row in self.gh_baselines:
            meta = GITHUB_MODEL_META.get(row["model"], {"label": row["model"], "params": "—", "tier": "unknown"})
            enriched_gh.append({**row, "display_label": meta["label"], "params_label": meta["params"], "budget_tier": meta["tier"]})

        return {
            "active_model": self._format_model_info(primary),
            "summary": primary.summary,
            "compare_model": self._format_model_info(compare) if compare else None,
            "compare_summary": compare.summary if compare else None,
            "models": self.list_models(),
            "categories": self.categories,
            "github_baselines": enriched_gh,
            "subgroups": self._compute_subgroups(primary),
            "compare_subgroups": self._compute_subgroups(compare) if compare else None,
        }

    def list_queries(
        self,
        model_id: str | None = None,
        compare_id: str | None = None,
        split: str = "all",
        category: str = "",
        preset: str = "all",
        search: str = "",
        sort_by: str = "query_id",
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        primary = self._resolve_model(model_id)
        compare = self.models.get(compare_id) if compare_id and compare_id != primary.model_id else None

        rows: list[dict[str, Any]] = []
        for g in self.gt_meta_list:
            qid = g["query_id"]
            m = primary.by_qid.get(qid)
            if m is None:
                continue
            if split == "single" and not g["is_single"]:
                continue
            if split == "multi" and g["is_single"]:
                continue
            if category and g["query_category"] != category:
                continue

            c_m = compare.by_qid.get(qid) if compare else None
            delta_ap10 = (m["ap@10"] - c_m["ap@10"]) if c_m is not None else None

            if preset == "missed_10" and m["recall@10"] > 0.0:
                continue
            elif preset == "missed_50" and m["recall@50"] > 0.0:
                continue
            elif preset == "stage2_rescue" and not (m["recall@10"] == 0.0 and m["recall@50"] > 0.0):
                continue
            elif preset == "hard_neg_traps" and m["neg_recall@10"] == 0.0:
                continue
            elif preset == "best_map10" and m["ap@10"] < 0.4:
                continue
            elif preset == "improved" and (delta_ap10 is None or delta_ap10 <= 0.01):
                continue
            elif preset == "regressed" and (delta_ap10 is None or delta_ap10 >= -0.01):
                continue

            if search.strip():
                q = search.strip().lower()
                if q not in g["instruction"].lower() and q not in qid.lower():
                    continue

            hits_top10 = int(round(m["precision@10"] * 10))
            hits_top50 = int(round(m["recall@50"] * g["num_positives"]))
            rows.append(
                {
                    "query_id": qid,
                    "thumb_url": signature_to_url(g["query_image_signature"]),
                    "thumb2_url": signature_to_url(g["query_image_signature2"]) if g["query_image_signature2"] else "",
                    "instruction": g["instruction"],
                    "is_single": g["is_single"],
                    "query_category": g["query_category"],
                    "query_type": g["query_type"],
                    "num_positives": g["num_positives"],
                    "hits_top10": hits_top10,
                    "hits_top50": hits_top50,
                    "ap@10": m["ap@10"],
                    "recall@10": m["recall@10"],
                    "recall@50": m["recall@50"],
                    "neg_recall@10": m["neg_recall@10"],
                    "delta_ap10": delta_ap10,
                }
            )

        if sort_by == "ap@10_asc":
            rows.sort(key=lambda r: (r["ap@10"], r["recall@50"]))
        elif sort_by == "ap@10_desc":
            rows.sort(key=lambda r: r["ap@10"], reverse=True)
        elif sort_by == "neg_recall@10_desc":
            rows.sort(key=lambda r: (r["neg_recall@10"], -r["ap@10"]), reverse=True)
        elif sort_by == "recall@50_desc":
            rows.sort(key=lambda r: (r["recall@50"], -r["recall@10"]), reverse=True)
        elif sort_by == "delta_desc":
            rows.sort(key=lambda r: (r["delta_ap10"] if r["delta_ap10"] is not None else -999.0), reverse=True)
        elif sort_by == "delta_asc":
            rows.sort(key=lambda r: (r["delta_ap10"] if r["delta_ap10"] is not None else 999.0))
        else:
            rows.sort(key=lambda r: r["query_id"])

        total = len(rows)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "items": rows[start:end],
        }

    def _build_retrieved_list(
        self,
        m_q: dict[str, Any],
        pos_set: set[str],
        neg_set: set[str],
        other_rank_map: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        out = []
        ret_items = m_q["retrieved_items"]
        ret_scores = m_q["retrieved_scores"]
        s1_scores = m_q.get("stage1_scores", [])
        s2_probs = m_q.get("stage2_probs", [])
        for idx, sig in enumerate(ret_items):
            rank = idx + 1
            score = ret_scores[idx] if idx < len(ret_scores) else None
            s1_sc = s1_scores[idx] if idx < len(s1_scores) else None
            s2_pr = s2_probs[idx] if idx < len(s2_probs) else None
            label = "positive" if sig in pos_set else ("negative" if sig in neg_set else "unjudged")
            prev_rank = other_rank_map.get(sig) if other_rank_map is not None else None
            rank_delta = (prev_rank - rank) if prev_rank is not None else None
            out.append(
                {
                    "rank": rank,
                    "signature": sig,
                    "url": signature_to_url(sig),
                    "score": score,
                    "stage1_score": s1_sc,
                    "stage2_prob": s2_pr,
                    "label": label,
                    "other_rank": prev_rank,
                    "rank_delta": rank_delta,
                }
            )
        return out

    def get_query_detail(
        self,
        query_id: str,
        model_id: str | None = None,
        compare_id: str | None = None,
    ) -> dict[str, Any] | None:
        qid = normalize_qid(query_id)
        g = self.gt_by_qid.get(qid)
        if g is None:
            return None

        primary = self._resolve_model(model_id)
        m = primary.by_qid.get(qid)
        if m is None:
            return None

        compare = self.models.get(compare_id) if compare_id and compare_id != primary.model_id else None
        c_m = compare.by_qid.get(qid) if compare else None

        pos_set = set(g["positives"])
        neg_set = set(g["negatives"])
        primary_rank_map = {sig: idx + 1 for idx, sig in enumerate(m["retrieved_items"])}
        compare_rank_map = {sig: idx + 1 for idx, sig in enumerate(c_m["retrieved_items"])} if c_m else None

        query_images = [
            {"signature": g["query_image_signature"], "url": signature_to_url(g["query_image_signature"])}
        ]
        if g["query_image_signature2"]:
            query_images.append(
                {"signature": g["query_image_signature2"], "url": signature_to_url(g["query_image_signature2"])}
            )

        retrieved = self._build_retrieved_list(m, pos_set, neg_set, compare_rank_map)
        compare_retrieved = (
            self._build_retrieved_list(c_m, pos_set, neg_set, primary_rank_map) if c_m is not None else None
        )

        positives = [
            {
                "signature": sig,
                "url": signature_to_url(sig),
                "found_rank": primary_rank_map.get(sig),
                "compare_rank": compare_rank_map.get(sig) if compare_rank_map else None,
            }
            for sig in g["positives"]
        ]
        positives.sort(key=lambda x: (x["found_rank"] is None, x["found_rank"] or 999))

        negatives = [
            {
                "signature": sig,
                "url": signature_to_url(sig),
                "trapped_rank": primary_rank_map.get(sig),
                "compare_rank": compare_rank_map.get(sig) if compare_rank_map else None,
            }
            for sig in g["negatives"]
        ]
        negatives.sort(key=lambda x: (x["trapped_rank"] is None, x["trapped_rank"] or 999))

        group_key = (g["query_image_signature"], g["query_image_signature2"])
        sibling_qids = self.paraphrase_groups.get(group_key, [qid])
        paraphrases = [
            {
                "query_id": sqid,
                "instruction": self.gt_by_qid[sqid]["instruction"],
                "ap@10": primary.by_qid[sqid]["ap@10"],
                "recall@10": primary.by_qid[sqid]["recall@10"],
                "is_current": sqid == qid,
            }
            for sqid in sibling_qids
            if sqid in primary.by_qid
        ]

        def _pack_metrics(md: dict[str, Any]) -> dict[str, float]:
            return {
                "mAP@1": md["ap@1"],
                "mAP@5": md["ap@5"],
                "mAP@10": md["ap@10"],
                "mAP@25": md["ap@25"],
                "mAP@50": md["ap@50"],
                "Recall@1": md["recall@1"],
                "Recall@5": md["recall@5"],
                "Recall@10": md["recall@10"],
                "Recall@25": md["recall@25"],
                "Recall@50": md["recall@50"],
                "Precision@10": md["precision@10"],
                "NegRecall@10": md["neg_recall@10"],
                "mAP@10_noNeg": md["ap@10_noNeg"],
            }

        return {
            "query_id": qid,
            "instruction": g["instruction"],
            "is_single": g["is_single"],
            "query_category": g["query_category"],
            "query_type": g["query_type"],
            "query_images": query_images,
            "model": {"model_id": primary.model_id, "display_name": primary.display_name},
            "metrics": _pack_metrics(m),
            "retrieved": retrieved,
            "compare": (
                {
                    "model_id": compare.model_id,
                    "display_name": compare.display_name,
                    "metrics": _pack_metrics(c_m),
                    "retrieved": compare_retrieved,
                }
                if (compare and c_m)
                else None
            ),
            "positives": positives,
            "negatives": negatives,
            "paraphrases": paraphrases,
        }
