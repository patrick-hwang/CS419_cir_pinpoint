"""Evaluate all 10 Stage-1 methods reranked by exact L4 Qwen3-VL-2B-Instruct scores."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'web-ui'))
from data_loader import PinPointStore  # noqa: E402


def resolve_stage1_parquet(name: str) -> Path:
    if name == 'mmret_original':
        return ROOT / 'stage-1-MMRet-large/eval_results/eval_stage1/per_query_eval.parquet'
    if name == 'openembed_original':
        return ROOT / 'web-ui/data/models/openembed-0_8b_stage_1_1024-d/per_query_eval.parquet'
    return ROOT / f'web-ui/data/models/{name}/per_query_eval.parquet'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--scores',
        type=Path,
        default=ROOT / 'experiments/cache/instruct10_full/l4/full_scores.parquet',
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=ROOT / 'experiments/cache/instruct10_full/eval',
    )
    args = parser.parse_args()

    scores_df = pd.read_parquet(args.scores)
    assert len(scores_df) == 1248740, f'Expected 1248740 rows, got {len(scores_df)}'
    score_map = dict(zip(zip(scores_df['qid'].astype(str), scores_df['candidate'].astype(str)), scores_df['score'].astype(float)))
    assert len(score_map) == 1248740

    audit = json.loads((ROOT / 'experiments/cache/instruct10_audit/audit.json').read_text())
    store = PinPointStore()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for record in audit['models']:
        name = record['model']
        pq = pd.read_parquet(resolve_stage1_parquet(name), columns=['query_id', 'retrieved_items'])
        predictions = {}
        for _, row in pq.iterrows():
            qid = str(row['query_id'])
            cands = [str(c) for c in row['retrieved_items']]
            assert len(cands) == len(set(cands)) == 50
            scored = []
            for rank_idx, cid in enumerate(cands):
                key = (qid, cid)
                assert key in score_map, f'Missing exact score for {name} {key}'
                scored.append((score_map[key], -rank_idx, cid))
            scored.sort(reverse=True)
            predictions[qid] = {
                'retrieved_items': [x[2] for x in scored],
                'scores': [x[0] for x in scored],
            }

        slug = f'{name}_qwen3vl2b_instruct_exact'
        display = f'{name} + Qwen3-VL-2B-Instruct (exact L4)'
        target = args.out_dir / slug
        store._evaluate_predictions_dict(predictions, slug, display, target)
        metrics = json.loads((target / 'metrics_summary.json').read_text())
        overall = next(s for s in metrics.get('splits', []) if s.get('split') in ('ALL', 'overall'))
        rows.append({'model': name, **overall})
        print(f"{name}: mAP@10={overall.get('mAP@10'):.5f}, Recall@10={overall.get('Recall@10'):.5f}", flush=True)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(args.out_dir / 'summary.csv', index=False)
    (args.out_dir / 'summary.json').write_text(json.dumps(rows, indent=2))
    print(f'Saved summary to {args.out_dir / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
