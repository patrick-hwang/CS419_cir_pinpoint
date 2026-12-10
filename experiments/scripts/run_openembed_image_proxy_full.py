"""Full OpenEmbed reference-image + target-proxy retrieval. Batch 8, no RRF/reranker."""
import os,json,time,hashlib,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME',str(ROOT/'experiments/cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np,pandas as pd
from PIL import Image
cache=ROOT/'experiments/cache/openembed_image_proxy_full';cache.mkdir(parents=True,exist_ok=True)
images=cache/'references_336';images.mkdir(exist_ok=True)
shards=cache/'shards';shards.mkdir(exist_ok=True)
proxy_path=ROOT/'experiments/_h3_ckpt/target_proxies.json';proxies=json.loads(proxy_path.read_text())
valid=lambda x:x is not None and str(x).lower() not in ('','none','nan')
rows=[]
for r in pd.read_parquet(ROOT/'web-ui/data/pinpoint_licensed.parquet').to_dict('records'):
 qid=str(r['query_id']).removeprefix('query_').zfill(5)
 refs=[str(r[k]) for k in ['query_image_signature','query_image_signature2'] if valid(r[k])]
 assert len(refs) in (1,2) and proxies[qid].strip()
 rows.append({'qid':qid,'refs':refs,'proxy':proxies[qid]})
rows.sort(key=lambda r:(len(r['refs']),r['qid']))
assert len(rows)==len({r['qid'] for r in rows})==7635
# Complete image preprocessing on CPU before loading CUDA.
for sig in sorted({s for r in rows for s in r['refs']}):
 p=images/(sig+'.jpg')
 if not p.exists():
  with Image.open(ROOT/'experiments/cache/mmret_original_local/references'/(sig+'.jpg')) as im:
   im=im.convert('RGB');im.thumbnail((336,336),Image.Resampling.BICUBIC);im.save(p,quality=85)
print('CPU_PREPARED_ALL_REFERENCES',flush=True)
rev='703b111c5b523adf9f43e55ec7581cd0640619be'
config={'revision':rev,'batch':8,'dtype':'bfloat16','image_preprocessing':'336 thumbnail BICUBIC JPEG85 on CPU','prompt':'Find me an everyday image that matches the given caption: <proxy>','mode':'reference images + proxy; no original instruction, no RRF, no reranker','proxy_sha256':hashlib.sha256(proxy_path.read_bytes()).hexdigest(),'row_order_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
cp=cache/'config.json'
if cp.exists():assert json.loads(cp.read_text())==config
else:cp.write_text(json.dumps(config,indent=2))
import torch
from transformers import AutoProcessor,AutoModel
proc=AutoProcessor.from_pretrained('UCSC-VLAA/OpenEmbed-0.8B',revision=rev,use_fast=False,local_files_only=True)
model=AutoModel.from_pretrained('UCSC-VLAA/OpenEmbed-0.8B',revision=rev,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().cuda()
print('GPU_MODEL_READY',torch.cuda.get_device_name(),flush=True)
torch.cuda.reset_peak_memory_stats();started=time.perf_counter();vectors=[];seconds_total=0.;new_queries=0
for start in range(0,len(rows),8):
 part=rows[start:start+8];qids=[r['qid'] for r in part];path=shards/(str(start).zfill(5)+'.npz')
 if path.exists():
  with np.load(path) as z:
   assert z['ids'].tolist()==qids
   v=z['vectors'].copy();seconds_total+=float(z['seconds'])
  assert v.shape==(len(part),1024) and np.isfinite(v).all();vectors.append(v);continue
 tic=time.perf_counter();texts=[];pils=[]
 for r in part:
  content=[{'type':'image'} for _ in r['refs']]+[{'type':'text','text':'Find me an everyday image that matches the given caption: '+r['proxy']}]
  texts.append(proc.apply_chat_template([{'role':'user','content':content}],tokenize=False))
  for sig in r['refs']:
   with Image.open(images/(sig+'.jpg')) as im:pils.append(im.convert('RGB'))
 batch=proc(text=texts,images=pils,padding=True,return_tensors='pt').to('cuda')
 assert batch['image_grid_thw'].shape[0]==len(pils)
 last=batch['attention_mask'].sum(1)-1;idx=torch.arange(len(part),device='cuda')
 assert torch.all(batch['input_ids'][idx,last]==proc.tokenizer.convert_tokens_to_ids('<embedding>'))
 model.rope_deltas=None
 with torch.inference_mode():
  hidden=model(**batch).last_hidden_state
  emb=torch.nn.functional.normalize(hidden[idx,last].float(),dim=-1)
 v=emb.cpu().numpy();torch.cuda.synchronize();sec=time.perf_counter()-tic
 assert v.shape==(len(part),1024) and np.isfinite(v).all()
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,ids=np.array(qids),vectors=v,seconds=np.array(sec))
 tmp.replace(path);vectors.append(v);seconds_total+=sec;new_queries+=len(part)
 del batch,hidden,emb
 if start%128==0 or start+8>=len(rows):
  elapsed=time.perf_counter()-started;done=min(start+8,len(rows))
  status={'done':done,'total':len(rows),'wall_sec':elapsed,'encoded_new':new_queries,'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,'eta_sec':elapsed/max(new_queries,1)*(len(rows)-done)}
  (cache/'progress.json').write_text(json.dumps(status));print('PROGRESS',json.dumps(status),flush=True)
report={**config,'gpu':torch.cuda.get_device_name(),'queries':len(rows),'counts_by_actual_reference_count':{'one_image':sum(len(r['refs'])==1 for r in rows),'two_images':sum(len(r['refs'])==2 for r in rows)},'encode_seconds_total':seconds_total,'session_encode_wall_sec':time.perf_counter()-started,'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mb':torch.cuda.max_memory_reserved()/1024**2,'additional_colab_cu':0}
del model;gc.collect();torch.cuda.empty_cache()
v=np.concatenate(vectors);assert np.max(np.abs(np.linalg.norm(v,axis=1)-1))<1e-5
np.savez(cache/'queries.npz',ids=np.array([r['qid'] for r in rows]),vectors=v)
import faiss
faiss.omp_set_num_threads(4);base=ROOT/'experiments/cache/openembed_full'
ids=json.loads((base/'gallery_ids.json').read_text());index=faiss.read_index(str(base/'gallery.faiss'));assert index.d==1024 and index.ntotal==len(ids)
tic=time.perf_counter();scores,idx=index.search(v,50);assert (idx>=0).all()
preds={r['qid']:{'retrieved_items':[ids[i] for i in ii],'scores':list(map(float,ss))} for r,ii,ss in zip(rows,idx,scores)}
(cache/'top50.json').write_text(json.dumps(preds));report['search_seconds']=time.perf_counter()-tic;report['gallery_size']=index.ntotal
(cache/'report.json').write_text(json.dumps(report,indent=2));print('FULL_RETRIEVAL_COMPLETE',json.dumps(report),flush=True)
