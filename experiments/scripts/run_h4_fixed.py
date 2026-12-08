"""H4 with user-fixed, uncalibrated parameters. No parameter search on PinPoint."""
import json,sys,zipfile,argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'web-ui'))
from data_loader import PinPointStore

def main(kind, sims_path=None):
    store=PinPointStore()
    if kind=='mmret':
        raw=pd.read_parquet(ROOT/'stage-2-reranker/eval_results/raw_stage2_top50.parquet').set_index('query_id')
        meta=json.loads((ROOT/'stage-1-MMRet-large/cache/gallery_meta.json').read_text())
        n,d=meta['num_images'],meta['dimension']
        path=ROOT/'stage-1-MMRet-large/cache/gallery.faiss'
        vecs=np.memmap(path,dtype='float32',mode='r',offset=path.stat().st_size-n*d*4,shape=(n,d))
        idx={Path(p).stem:i for i,p in enumerate(meta['relative_paths'])}
        name='MMRet-Large'; base=store.models['stage2_calibrated_fusion']
    else:
        raw=pd.read_parquet(ROOT/'web-ui/data/models/openembed-0_8b_stage_1_1024-d/per_query_eval.parquet').set_index('query_id')
        with zipfile.ZipFile(ROOT/'experiments/cache/openembed_full/openembed_web_inputs.zip') as z:
            pure=json.loads(z.read('openembed_qwen_pure_top50.json'))
        sims=json.loads(Path(sims_path).read_text())
        name='OpenEmbed-0.8B';base=store.models['openembed-0_8b_qwen3-vl_fusion_a0_50']
    slug=kind+'_qwen_h4_fixed_a0_50_tau0_90_lam1_00'
    target=ROOT/'web-ui/data/models'/slug
    assert not target.exists(),target
    preds={};extras={};affected=0;changed=0;refmissing=0;above=0
    for g in store.gt_meta_list:
        qid=g['query_id']; row=raw.loc[qid]; ids=list(row['retrieved_items'])
        if kind=='mmret':
            s1=np.array(row['stage1_scores'],float);s2=np.array(row['stage2_logits'],float);probs=np.array(row['stage2_probs'],float)
            refs=[idx[s] for s in [g['query_image_signature'],g['query_image_signature2']] if s in idx]
            if not refs: refmissing+=1;raise RuntimeError('Missing reference '+qid)
            expected=[s for s in [g['query_image_signature'],g['query_image_signature2']] if s]
            assert len(refs)==len(expected),(qid,expected)
            q=np.mean(vecs[refs],axis=0);q/=np.linalg.norm(q)
            assert all(s in idx for s in ids)
            r=np.clip(vecs[[idx[s] for s in ids]]@q,-1,1)
        else:
            s1=np.array(row['retrieved_scores'],float)
            p=pure[qid]; lm=dict(zip(p['retrieved_items'],p['scores']))
            s2=np.array([lm[s] for s in ids]);probs=1/(1+np.exp(-np.clip(s2,-80,80)))
            r=np.array([sims[qid][s] for s in ids])
        z=lambda x:(x-x.mean())/x.std() if x.std()>=1e-8 else np.zeros_like(x)
        fused=.5*z(s1)+.5*z(s2)
        # Validate the unpenalized ranking against the already-published fusion.
        order0=np.argsort(-fused,kind='stable');assert [ids[i] for i in order0]==base.by_qid[qid]['retrieved_items'],qid
        penalty=np.maximum(0,r-.90)
        score=fused-penalty;order=np.argsort(-score,kind='stable')
        affected+=int(np.any(penalty>0));above+=int(np.sum(penalty>0));changed+=int(not np.array_equal(order,order0))
        preds[qid]={'retrieved_items':[ids[i] for i in order],'scores':score[order].tolist()}
        extras[qid]={'stage1_scores':s1[order].tolist(),'stage2_probs':probs[order].tolist(),'ref_cosines':r[order].tolist(),'ref_penalties':penalty[order].tolist()}
    display=name+' + Qwen3-VL-Reranker-2B H4 (a=0.50, tau=0.90, lambda=1.00; fixed)'
    store._evaluate_predictions_dict(preds,slug,display,target)
    pq=pd.read_parquet(target/'per_query_eval.parquet')
    for k in ['stage1_scores','stage2_probs','ref_cosines','ref_penalties']:pq[k]=[extras[q][k] for q in pq.query_id]
    pq.to_parquet(target/'per_query_eval.parquet',index=False)
    summary=json.loads((target/'metrics_summary.json').read_text())
    summary.update(h4_execution={'device':'local CPU','additional_gpu_cu':0,'upstream_diagnostics_note':'diagnostics describes cached retrieval/reranking'},fusion_alpha=.5,ref_copy_tau=.90,ref_copy_lambda=1.0,parameter_selection_protocol='User-fixed before evaluation; uncalibrated; no PinPoint parameter search',reference_aggregation='L2-normalized mean of image-only reference embeddings',diagnostics=base.summary.get('diagnostics',{}),h4_impact={'queries_penalized':affected,'candidates_penalized':above,'queries_reordered':changed,'missing_reference_queries':refmissing})
    (target/'metrics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    exp=ROOT/'experiments'/slug;exp.mkdir()
    (exp/'top50.json').write_text(json.dumps(preds),encoding='utf-8')
    (exp/'metrics_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'kind':kind,'splits':summary['splits'],'impact':summary['h4_impact']},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['mmret','openembed']);p.add_argument('--sims');a=p.parse_args();main(a.kind,a.sims)
