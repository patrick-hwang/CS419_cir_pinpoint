"""Fixed beta=.25 vector mixture, whole-gallery exact search, CPU; no RRF/reranker."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,faiss
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore
BETA=.25

def load(p):
 with np.load(p,allow_pickle=False) as z:
  ids=z['ids'].tolist();v=z['vectors'].copy()
 assert len(ids)==len(set(ids))==7635 and np.isfinite(v).all()
 assert np.max(np.abs(np.linalg.norm(v,axis=1)-1))<1e-5
 return dict(zip(ids,v))
def main(kind):
 tic=time.perf_counter()
 original_path=ROOT/('experiments/cache/mmret_original_local/queries.npz' if kind=='mmret' else 'experiments/cache/openembed_full/queries.npz')
 original=load(original_path);proxy=load(ROOT/'experiments/cache/proxy_only_local'/kind/'queries_7635.npz')
 assert original.keys()==proxy.keys()
 qids=sorted(original);a=np.stack([original[q] for q in qids]);b=np.stack([proxy[q] for q in qids])
 mix=(1-BETA)*a+BETA*b;mix/=np.linalg.norm(mix,axis=1,keepdims=True)
 if kind=='mmret':
  indexroot=ROOT/'stage-1-MMRet-large/cache';meta=json.loads((indexroot/'gallery_meta.json').read_text());gallery=[Path(p).stem for p in meta['relative_paths']];label='MMRet-Large'
 else:
  indexroot=ROOT/'experiments/cache/openembed_full';gallery=json.loads((indexroot/'gallery_ids.json').read_text());label='OpenEmbed-0.8B'
 faiss.omp_set_num_threads(4);index=faiss.read_index(str(indexroot/'gallery.faiss'));assert index.ntotal==len(gallery) and index.d==a.shape[1]
 def search(v):
  scores,idx=index.search(np.ascontiguousarray(v,dtype='float32'),50);assert (idx>=0).all()
  return {q:{'retrieved_items':[gallery[i] for i in row],'scores':list(map(float,sc))} for q,row,sc in zip(qids,idx,scores)}
 cache=ROOT/'experiments/cache/vector_mix_local'/kind;cache.mkdir(parents=True,exist_ok=True)
 np.savez(cache/'queries_beta0_25.npz',ids=np.array(qids),vectors=mix)
 predictions=search(mix)
 slug=kind+'_original_proxy_vector_beta0_25';exp=ROOT/'experiments'/slug;target=ROOT/'web-ui/data/models'/slug
 assert not exp.exists() and not target.exists()
 exp.mkdir();(exp/'top50.json').write_text(json.dumps(predictions))
 store=PinPointStore()
 control=None
 if kind=='mmret':
  control_preds=search(a);control_dir=cache/'original_control';store._evaluate_predictions_dict(control_preds,'mmret_original_control','MMRet original reconstruction control',control_dir)
  control=json.loads((control_dir/'metrics_summary.json').read_text())['splits'][0]
  base=pd.read_parquet(ROOT/'stage-1-MMRet-large/eval_results/eval_stage1/per_query_eval.parquet').set_index('query_id')
  matches=sum(control_preds[q]['retrieved_items']==list(base.loc[q,'retrieved_items']) for q in qids)
  control={'metrics':control,'exact_top50_query_matches':matches,'source_report':json.loads((ROOT/'experiments/cache/mmret_original_local/report.json').read_text())}
 display=label+' Original + Proxy vector mix (beta=0.25; no rerank)'
 store._evaluate_predictions_dict(predictions,slug,display,target)
 s=json.loads((target/'metrics_summary.json').read_text());s.update(vector_mix={'beta':BETA,'formula':'normalize(0.75 * normalized original query + 0.25 * normalized proxy-only query)','original_vectors':str(original_path.relative_to(ROOT)),'gallery_size':index.ntotal,'search':'CPU exact IndexFlatIP Top-50'},parameter_selection_protocol='beta=.25 fixed before evaluation; no PinPoint parameter search',execution={'mix_search_evaluate_device':'CPU','additional_colab_cu':0,'original_encoding':'local GPU' if kind=='mmret' else 'reused checkpoint'},original_reconstruction_control=control)
 for p in [target/'metrics_summary.json',exp/'metrics_summary.json']:p.write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'model':kind,'ALL':s['splits'][0],'control':control,'wall_sec':time.perf_counter()-tic}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['mmret','openembed']);args=p.parse_args();main(args.kind)
