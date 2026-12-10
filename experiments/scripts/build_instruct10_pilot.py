"""Freeze a label-free pilot and full deduplicated manifest for ten retrievers."""
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/cache/instruct10_pilot'
REVISION = '89644892e4d85e24eaac8bacfd4f463576704203'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT / 'experiments/cache/instruct10_audit/audit.json').read_text())
    paths = {}
    for record in audit['models']:
        name = record['model']
        folder = ('stage-1-MMRet-large/eval_results/eval_stage1' if name == 'mmret_original'
                  else 'web-ui/data/models/openembed-0_8b_stage_1_1024-d' if name == 'openembed_original'
                  else f'web-ui/data/models/{name}')
        paths[name] = ROOT / folder / 'per_query_eval.parquet'
    columns = ['query_id', 'query_image_signature', 'query_image_signature2', 'instruction', 'retrieved_items']
    tables = {name: pd.read_parquet(path, columns=columns).set_index('query_id')
              for name, path in paths.items()}
    base = tables['mmret_original']
    assert len(base) == 7635 and base.index.is_unique
    for table in tables.values():
        assert set(table.index) == set(base.index)
    # Stratify only by input properties, never labels or retrieval metrics.
    groups = {}
    for qid, row in base.iterrows():
        multi = bool(str(row.query_image_signature2 or '').strip())
        length = min(len(str(row.instruction)) // 100, 2)
        groups.setdefault((multi, length), []).append(str(qid))
    rng = random.Random(4192026)
    selected = []
    remainder = []
    for key, ids in sorted(groups.items()):
        rng.shuffle(ids)
        n = round(100 * len(ids) / len(base))
        selected.extend(ids[:n])
        remainder.extend(ids[n:])
    rng.shuffle(remainder)
    selected = sorted((selected + remainder[:max(0, 100-len(selected))])[:100])
    assert len(selected) == len(set(selected)) == 100
    full = []
    pair_slots = 0
    for qid in sorted(base.index):
        row = base.loc[qid]
        refs = [str(row.query_image_signature)]
        if str(row.query_image_signature2 or '').strip():
            refs.append(str(row.query_image_signature2))
        candidates = set()
        for table in tables.values():
            other = table.loc[qid]
            assert str(other.instruction).strip() == str(row.instruction).strip()
            assert str(other.query_image_signature) == str(row.query_image_signature)
            assert str(other.query_image_signature2 or '') == str(row.query_image_signature2 or '')
            values = list(other.retrieved_items)
            assert len(values) == len(set(values)) == 50
            candidates.update(map(str, values))
            pair_slots += len(values)
        full.append(dict(qid=str(qid), references=refs, instruction=str(row.instruction).strip(),
                         candidates=sorted(candidates)))
    total = sum(len(q['candidates']) for q in full)
    assert total == 1248740 and pair_slots == 3817500
    common = dict(model='Qwen/Qwen3-VL-2B-Instruct', revision=REVISION,
                  scoring='first-answer-position logit(yes) - logit(no); fixed token IDs',
                  reuse_legacy_scores=False, seed=4192026, full_unique_pairs=total,
                  models=list(paths), min_pixels=3136, max_pixels=112896, max_model_len=4096)
    pilot = dict(common, queries=[q for q in full if q['qid'] in selected])
    pilot['pairs'] = sum(len(q['candidates']) for q in pilot['queries'])
    for name, value in [('full_manifest.json', dict(common, queries=full)), ('pilot_manifest.json', pilot)]:
        raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
        (OUT / name).write_bytes(raw)
        (OUT / (name + '.sha256')).write_text(hashlib.sha256(raw).hexdigest())
    summary = dict(queries=100, pairs=pilot['pairs'], full_pairs=total,
                   two_reference_queries=sum(len(q['references']) == 2 for q in pilot['queries']),
                   unique_images=len({s for q in pilot['queries'] for s in q['references']+q['candidates']}),
                   legacy_reuse=False, manifest_sha256=hashlib.sha256((OUT/'pilot_manifest.json').read_bytes()).hexdigest())
    (OUT/'selection_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
