"""Proxy-only retrieval, no reference image input, RRF or reranker; checkpointed local GPU encoding."""
import argparse,gc,json,os,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME',str(ROOT/'experiments/cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np
import torch
from transformers import AutoModel,AutoProcessor,CLIPModel,CLIPProcessor
from huggingface_hub import model_info
import faiss

def main(kind,limit):
    cache=ROOT/'experiments/cache/proxy_only_local'/kind;cache.mkdir(parents=True,exist_ok=True)
    proxies=json.loads((ROOT/'experiments/_h3_ckpt/target_proxies.json').read_text())
    qids=sorted(proxies)
    if limit:qids=qids[:limit]
    texts=[proxies[q] for q in qids]
    assert len(set(qids))==len(qids) and all(isinstance(t,str) and t.strip() for t in texts)
    assert torch.cuda.is_available()
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_id='JUNJIE99/MMRet-large' if kind=='mmret' else 'UCSC-VLAA/OpenEmbed-0.8B'
    revision=model_info(model_id).sha if kind=='mmret' else '703b111c5b523adf9f43e55ec7581cd0640619be'
    cfg={'model':model_id,'revision':revision,'dtype':str(dtype),'proxy_sha256':hashlib.sha256((ROOT/'experiments/_h3_ckpt/target_proxies.json').read_bytes()).hexdigest(),'mode':'proxy_only','prompt':'raw proxy' if kind=='mmret' else 'Find me an everyday image that matches the given caption: <proxy>','gpu':torch.cuda.get_device_name(),'torch':torch.__version__}
    config_path=cache/'config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==cfg
    else:config_path.write_text(json.dumps(cfg,indent=2))
    started=time.perf_counter()
    if kind=='mmret':
        proc=CLIPProcessor.from_pretrained(model_id,revision=revision)
        model=CLIPModel.from_pretrained(model_id,revision=revision,dtype=dtype).eval().cuda()
        for name in ['vision_model','text_model']:
            emb=getattr(model,name).embeddings
            if hasattr(emb,'position_ids'):emb.position_ids.copy_(torch.arange(emb.position_ids.shape[-1],device='cuda').expand_as(emb.position_ids))
        batch_size=32
    else:
        proc=AutoProcessor.from_pretrained(model_id,revision=revision,use_fast=False)
        model=AutoModel.from_pretrained(model_id,revision=revision,dtype=dtype,attn_implementation='sdpa').eval().cuda()
        batch_size=4
    print('MODEL_READY',kind,'load_sec',round(time.perf_counter()-started,2),'dtype',dtype,flush=True)
    torch.cuda.reset_peak_memory_stats();encoded=0;tic=time.perf_counter();chunks=[];truncated=0
    for start in range(0,len(qids),batch_size):
        ids=qids[start:start+batch_size];part=texts[start:start+batch_size]
        path=cache/(str(start).zfill(5)+'.npz')
        if path.exists():
            with np.load(path) as z:
                assert z['ids'].tolist()==ids;chunks.append(z['vectors']);continue
        if kind=='mmret':
            truncated+=sum(len(proc.tokenizer(t,add_special_tokens=True)['input_ids'])>model.config.text_config.max_position_embeddings for t in part)
            inp=proc(text=part,padding=True,truncation=True,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                out=model.get_text_features(**inp)
                if not isinstance(out,torch.Tensor):out=out.pooler_output
                emb=torch.nn.functional.normalize(out.float(),dim=-1)
        else:
            rendered=[proc.apply_chat_template([{'role':'user','content':[{'type':'text','text':'Find me an everyday image that matches the given caption: '+t}]}],tokenize=False) for t in part]
            inp=proc(text=rendered,images=None,padding=True,return_tensors='pt').to('cuda')
            last=inp['attention_mask'].sum(1)-1;rows=torch.arange(len(part),device='cuda')
            assert torch.all(inp['input_ids'][rows,last]==proc.tokenizer.convert_tokens_to_ids('<embedding>'))
            model.rope_deltas=None
            with torch.inference_mode():
                out=model(**inp).last_hidden_state
                emb=torch.nn.functional.normalize(out[rows,last].float(),dim=-1)
        v=emb.cpu().numpy();assert np.isfinite(v).all()
        np.savez(path,ids=np.array(ids),vectors=v);chunks.append(v);encoded+=len(ids)
        del inp,out,emb
        if start==0 or (start+batch_size)%256==0 or start+batch_size>=len(qids):
            torch.cuda.synchronize();print('ENCODE',kind,min(start+batch_size,len(qids)),len(qids),'sec',round(time.perf_counter()-tic,1),'peak_MB',round(torch.cuda.max_memory_allocated()/1024**2),flush=True)
    torch.cuda.synchronize()
    report={**cfg,'queries':len(qids),'batch_size':batch_size,'encode_seconds':time.perf_counter()-tic,'load_and_encode_seconds':time.perf_counter()-started,'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mb':torch.cuda.max_memory_reserved()/1024**2,'truncated_new_queries':truncated,'additional_colab_cu':0}
    del model;gc.collect();torch.cuda.empty_cache()
    vectors=np.concatenate(chunks);np.savez(cache/('queries_'+str(len(qids))+'.npz'),ids=np.array(qids),vectors=vectors)
    if kind=='mmret':
        base=ROOT/'stage-1-MMRet-large/cache';meta=json.loads((base/'gallery_meta.json').read_text());gallery=[Path(x).stem for x in meta['relative_paths']]
    else:
        base=ROOT/'experiments/cache/openembed_full';gallery=json.loads((base/'gallery_ids.json').read_text())
    faiss.omp_set_num_threads(4);index=faiss.read_index(str(base/'gallery.faiss'))
    assert index.d==vectors.shape[1] and index.ntotal==len(gallery)
    scores,inds=index.search(vectors,50)
    assert (inds>=0).all()
    predictions={q:{'retrieved_items':[gallery[i] for i in row],'scores':list(map(float,sc))} for q,row,sc in zip(qids,inds,scores)}
    (cache/('top50_'+str(len(qids))+'.json')).write_text(json.dumps(predictions))
    (cache/('report_'+str(len(qids))+'.json')).write_text(json.dumps(report,indent=2))
    print('COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['mmret','openembed']);p.add_argument('--limit',type=int,default=0);a=p.parse_args();main(a.kind,a.limit)
