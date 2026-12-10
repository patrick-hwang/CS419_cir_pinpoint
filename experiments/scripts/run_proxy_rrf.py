"""Fixed weighted RRF of original and proxy-only Top-50, no VLM reranker."""
import json,sys,argparse
parser=argparse.ArgumentParser()
parser.add_argument("--original-weight",type=float,default=1.)
parser.add_argument("--proxy-weight",type=float,default=1.)
args=parser.parse_args()
assert args.original_weight>0 and args.proxy_weight>0
ratio=f"{args.original_weight:g}:{args.proxy_weight:g}"
suffix="equal" if ratio=="1:1" else "w"+ratio.replace(":","_").replace(".","p")
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore
K=60
store=PinPointStore()
for kind,label,original in [('mmret','MMRet-Large',ROOT/'stage-1-MMRet-large/eval_results/eval_stage1'),('openembed','OpenEmbed-0.8B',ROOT/'web-ui/data/models/openembed-0_8b_stage_1_1024-d')]:
    base=pd.read_parquet(original/'per_query_eval.parquet')
    proxy=pd.read_parquet(ROOT/'web-ui/data/models'/ (kind+'_proxy_only_no_rrf_no_rerank')/'per_query_eval.parquet').set_index('query_id')
    assert len(base)==len(proxy)==7635 and set(base.query_id)==set(proxy.index)
    slug=kind+'_original_proxy_rrf_k60_'+suffix
    target=ROOT/'web-ui/data/models'/slug
    exp=ROOT/'experiments'/slug
    assert not target.exists() and not exp.exists()
    predictions={};novel=0;changed=0;overlap=0
    for row in base.to_dict('records'):
        qid=row['query_id'];a=list(row['retrieved_items']);b=list(proxy.loc[qid,'retrieved_items'])
        assert len(a)==len(set(a))==len(b)==len(set(b))==50
        ar={s:i+1 for i,s in enumerate(a)};br={s:i+1 for i,s in enumerate(b)}
        pool=set(a)|set(b)
        scores={s:(args.original_weight/(K+ar[s]) if s in ar else 0)+(args.proxy_weight/(K+br[s]) if s in br else 0) for s in pool}
        # Deterministic ties: original rank, proxy rank, signature.
        ids=sorted(pool,key=lambda s:(-scores[s],ar.get(s,10**9),br.get(s,10**9),s))[:50]
        predictions[qid]={'retrieved_items':ids,'scores':[scores[s] for s in ids]}
        novel+=len(set(ids)-set(a));changed+=int(ids!=a);overlap+=len(set(a)&set(b))
    exp.mkdir(parents=True)
    (exp/'top50.json').write_text(json.dumps(predictions),encoding='utf-8')
    display=label+f' Original + Proxy-only RRF (k=60, weights={ratio}; no rerank)'
    store._evaluate_predictions_dict(predictions,slug,display,target)
    summary=json.loads((target/'metrics_summary.json').read_text())
    summary.update(rrf={'k':K,'weights':[args.original_weight,args.proxy_weight],'input_depths':[50,50],'output_depth':50,'rank_base':1,'tie_break':'original rank, proxy rank, signature'},parameter_selection_protocol='Weights fixed by user before this run; part of an exploratory PinPoint comparison series; no weight training',execution={'device':'CPU','additional_gpu_cu':0},impact={'queries_reordered':changed,'new_candidate_slots':novel,'mean_new_candidates':novel/7635,'mean_input_overlap':overlap/7635})
    for p in [exp/'metrics_summary.json',target/'metrics_summary.json']:p.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'model':kind,'ALL':summary['splits'][0],'impact':summary['impact']},ensure_ascii=False),flush=True)
