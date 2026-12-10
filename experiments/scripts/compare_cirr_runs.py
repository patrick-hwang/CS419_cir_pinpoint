"""Summarize PinPoint evaluation metrics for runs selected on CIRR Val."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

RUNS = {
    "h4_cirr": "exp_h4_cirr_tuned",
    "h3_cirr": "exp_h3_cirr_tuned",
    "h3_rrf_qwen_cirr": "exp_h3_rrf_qwen_cirr",
    "h3h4_cirr_blend": "exp_h3h4_cirr_blend",
}
def _row(name: str, summary: dict) -> dict:
    splits = {s["split"]: s for s in summary["splits"]}
    all_s = splits["ALL"]
    return {
        "run": name,
        "model_id": summary.get("model_id"),
        "display_name": summary.get("display_name"),
        "mAP@1": all_s.get("mAP@1"),
        "mAP@10": all_s.get("mAP@10"),
        "mAP@50": all_s.get("mAP@50"),
        "R@50": all_s.get("Recall@50"),
        "SINGLE_mAP@10": splits.get("SINGLE", {}).get("mAP@10"),
        "SINGLE_R@50": splits.get("SINGLE", {}).get("Recall@50"),
        "MULTI_mAP@10": splits.get("MULTI", {}).get("mAP@10"),
        "MULTI_R@50": splits.get("MULTI", {}).get("Recall@50"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "experiments/_cirr_ckpt/cirr_comparison.json")
    args = ap.parse_args()

    rows = []
    for key, run_id in RUNS.items():
        p = REPO / "experiments" / run_id / "metrics_summary.json"
        if not p.exists():
            print(f"MISSING {p}")
            continue
        rows.append(_row(key, json.loads(p.read_text(encoding="utf-8"))))

    print(f"{'run':22} {'mAP@1':>7} {'mAP@10':>7} {'mAP@50':>7} {'R@50':>7} {'S_mAP10':>8} {'M_mAP10':>8}")
    for r in rows:
        print(
            f"{r['run']:22} {r['mAP@1']:7.4f} {r['mAP@10']:7.4f} {r['mAP@50']:7.4f} "
            f"{r['R@50']:7.4f} {r['SINGLE_mAP@10']:8.4f} {r['MULTI_mAP@10']:8.4f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
