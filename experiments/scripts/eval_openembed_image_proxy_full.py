"""Evaluate the fixed OpenEmbed image+proxy full retrieval and register web UI cache."""
import json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore
cache=ROOT/'experiments/cache/openembed_image_proxy_full'
pred=json.loads((cache/'top50.json').read_text());assert len(pred)==7635
assert all(len(v['retrieved_items'])==len(set(v['retrieved_items']))==50 for v in pred.values())
slug='openembed_image_proxy_no_rrf_no_rerank';display='OpenEmbed-0.8B Image + Proxy (no RRF, no rerank)'
target=ROOT/'web-ui/data/models'/slug;exp=ROOT/'experiments'/slug
assert not target.exists() and not exp.exists()
s=PinPointStore();s._evaluate_predictions_dict(pred,slug,display,target)
summary=json.loads((target/'metrics_summary.json').read_text());summary.update(image_proxy_run=json.loads((cache/'report.json').read_text()),protocol='Frozen existing target proxies; reference images + proxy caption; no original instruction, RRF or reranker; PinPoint labels used only for final evaluation')
(target/'metrics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
exp.mkdir();shutil.copy2(cache/'top50.json',exp/'top50.json');shutil.copy2(target/'metrics_summary.json',exp/'metrics_summary.json')
print('FULL_EVAL_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)
