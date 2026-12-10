"""Register cached MMRet image+proxy direct search; no RRF or reranker scores."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore
ckpt=ROOT/'experiments/_h3_ckpt'
qids=json.loads((ckpt/'proxy_qids.json').read_text());vectors=np.load(ckpt/'proxy_fused_vecs.npy')
ranks=json.loads((ckpt/'proxy_search_top50.json').read_text())
assert len(qids)==len(set(qids))==7635 and set(qids)==set(ranks)
assert vectors.shape==(7635,768) and np.isfinite(vectors).all()
assert np.max(np.abs(np.linalg.norm(vectors,axis=1)-1))<1e-4
base=ROOT/'stage-1-MMRet-large/cache';meta=json.loads((base/'gallery_meta.json').read_text());n,d=meta['num_images'],meta['dimension']
p=base/'gallery.faiss';assert p.stat().st_size==45+n*d*4
v=np.memmap(p,mode='r',dtype='<f4',offset=45,shape=(n,d));idx={Path(p).stem:i for i,p in enumerate(meta['relative_paths'])}
pred={}
for q,qv in zip(qids,vectors):
 ids=ranks[q];assert len(ids)==len(set(ids))==50 and all(s in idx for s in ids)
 scores=v[[idx[s] for s in ids]]@qv
 assert np.max(np.diff(scores))<1e-5
 pred[q]={'retrieved_items':ids,'scores':scores.tolist()}
slug='mmret_image_proxy_no_rrf_no_rerank';target=ROOT/'web-ui/data/models'/slug;exp=ROOT/'experiments'/slug
assert not target.exists() and not exp.exists()
s=PinPointStore();s._evaluate_predictions_dict(pred,slug,'MMRet-Large Image + Proxy (no RRF, no rerank)',target)
summary=json.loads((target/'metrics_summary.json').read_text())
summary.update(image_proxy_run={'source':'experiments/_h3_ckpt/proxy_search_top50.json','vectors':'experiments/_h3_ckpt/proxy_fused_vecs.npy','proxy_sha256':hashlib.sha256((ckpt/'target_proxies.json').read_bytes()).hexdigest(),'composition':'normalize(mean(raw MMRet image features) + raw MMRet proxy text features)','scoring':'cosine to normalized gallery; cached original search ranking preserved','gallery_size':n,'encoder_params':427616513,'proxy_generator':'Qwen/Qwen3-VL-2B-Instruct','rrf':False,'reranker':False},protocol='Frozen cached image+proxy direct search, no N/injection selection. No task-specific weight training is performed by this export. Earlier H3 sweeps are separate exploratory results; this does not establish absence of all prior PinPoint-driven design choices.',execution={'export_device':'CPU','additional_colab_cu':0})
for p in [target/'metrics_summary.json']:
 p.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
exp.mkdir();(exp/'top50.json').write_text(json.dumps(pred));(exp/'metrics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary['splits'],ensure_ascii=False),flush=True)
