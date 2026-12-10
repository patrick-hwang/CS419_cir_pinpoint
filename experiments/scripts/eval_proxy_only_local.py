"""Evaluate completed proxy-only retrieval and expose it to the local web UI."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore
s=PinPointStore()
for kind,label in [('mmret','MMRet-Large'),('openembed','OpenEmbed-0.8B')]:
    cache=ROOT/'experiments/cache/proxy_only_local'/kind
    pred=cache/'top50_7635.json'
    if not pred.exists():continue
    slug=kind+'_proxy_only_no_rrf_no_rerank'
    target=ROOT/'web-ui/data/models'/slug
    if target.exists():
        print("Already evaluated:",slug);continue
    predictions=json.loads(pred.read_text());assert len(predictions)==7635
    assert all(len(v['retrieved_items'])==50 for v in predictions.values())
    display=label+' Proxy-only (no RRF, no rerank)'
    s._evaluate_predictions_dict(predictions,slug,display,target)
    summary=json.loads((target/'metrics_summary.json').read_text())
    summary['proxy_only_run']=json.loads((cache/'report_7635.json').read_text())
    summary['protocol']='Existing Qwen Instruct proxies; text-only encoder query; full gallery Top-50; no RRF or reranker; PinPoint labels only for evaluation'
    (target/'metrics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'model':kind,'splits':summary['splits'],'run':summary['proxy_only_run']},ensure_ascii=False))
