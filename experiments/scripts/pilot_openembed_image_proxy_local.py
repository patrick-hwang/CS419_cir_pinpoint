"""Local OpenEmbed image+proxy pilot. CPU image preparation precedes CUDA model load."""
import os,json,time,random,gc,argparse
args_parser=argparse.ArgumentParser()
args_parser.add_argument("--batches",type=int,nargs="+",default=[1,2])
args_parser.add_argument("--repeats",type=int,default=1)
args_parser.add_argument("--report",default="report.json")
args=args_parser.parse_args()
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME',str(ROOT/'experiments/cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np,pandas as pd
from PIL import Image
cache=ROOT/'experiments/cache/openembed_image_proxy_pilot';cache.mkdir(parents=True,exist_ok=True)
image_dir=cache/'references_336';image_dir.mkdir(exist_ok=True)
proxy=json.loads((ROOT/'experiments/_h3_ckpt/target_proxies.json').read_text())
groups={'one_image':[],'two_images':[]}
valid=lambda x:x is not None and str(x).lower() not in ('','none','nan')
for r in pd.read_parquet(ROOT/'web-ui/data/pinpoint_licensed.parquet').to_dict('records'):
 qid=str(r['query_id']).removeprefix('query_').zfill(5)
 refs=[str(r[k]) for k in ['query_image_signature','query_image_signature2'] if valid(r[k])]
 groups['one_image' if len(refs)==1 else 'two_images'].append({'qid':qid,'refs':refs,'proxy':proxy[qid]})
counts={k:len(v) for k,v in groups.items()};rng=random.Random(419)
samples={}
for k,rows in groups.items():
 longest=sorted(rows,key=lambda r:len(r['proxy']),reverse=True)[:4]
 rest=[r for r in rows if r not in longest]
 samples[k]=rng.sample(rest,12)+longest
for sig in {s for rows in samples.values() for r in rows for s in r['refs']}:
 with Image.open(ROOT/'experiments/cache/mmret_original_local/references'/(sig+'.jpg')) as im:
  im=im.convert('RGB');im.thumbnail((336,336),Image.Resampling.BICUBIC);im.save(image_dir/(sig+'.jpg'),quality=85)
print('CPU_PREPARED',counts,'samples', {k:len(v) for k,v in samples.items()},flush=True)
import faulthandler
faulthandler.dump_traceback_later(45, repeat=True)
print("IMPORT_TORCH",flush=True)
import torch
print("IMPORT_TRANSFORMERS",flush=True)
from transformers import AutoProcessor,AutoModel
rev='703b111c5b523adf9f43e55ec7581cd0640619be';modelid='UCSC-VLAA/OpenEmbed-0.8B'
print("LOAD_PROCESSOR",flush=True)
proc=AutoProcessor.from_pretrained(modelid,revision=rev,use_fast=False,local_files_only=True)
print("LOAD_MODEL",flush=True)
model=AutoModel.from_pretrained(modelid,revision=rev,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().cuda()
faulthandler.cancel_dump_traceback_later()
print('MODEL_READY',torch.cuda.get_device_name(),flush=True)
def run(rows):
 texts=[];images=[]
 for r in rows:
  content=[{'type':'image'} for _ in r['refs']]+[{'type':'text','text':'Find me an everyday image that matches the given caption: '+r['proxy']}]
  texts.append(proc.apply_chat_template([{'role':'user','content':content}],tokenize=False))
  for sig in r['refs']:
   with Image.open(image_dir/(sig+'.jpg')) as im:images.append(im.convert('RGB'))
 batch=proc(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
 assert batch['image_grid_thw'].shape[0]==len(images)
 last=batch['attention_mask'].sum(1)-1;idx=torch.arange(len(rows),device='cuda')
 assert torch.all(batch['input_ids'][idx,last]==proc.tokenizer.convert_tokens_to_ids('<embedding>'))
 model.rope_deltas=None
 with torch.inference_mode():
  hidden=model(**batch).last_hidden_state
  emb=torch.nn.functional.normalize(hidden[idx,last].float(),dim=-1).cpu().numpy()
 assert emb.shape==(len(rows),1024) and np.isfinite(emb).all()
 return emb,int(batch['input_ids'].shape[1])
results=[]
for bs in args.batches:
 for group,sample_rows in samples.items():
  rows=sample_rows*args.repeats
  try:
   run(rows[:bs]);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tic=time.perf_counter();vectors=[];lengths=[]
   for start in range(0,len(rows),bs):
    v,l=run(rows[start:start+bs]);vectors.append(v);lengths.append(l)
   torch.cuda.synchronize();seconds=time.perf_counter()-tic
   report={'batch':bs,'group':group,'queries':len(rows),'seconds':seconds,'sec_per_query':seconds/len(rows),'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mb':torch.cuda.max_memory_reserved()/1024**2,'max_padded_tokens':max(lengths),'status':'ok'}
   np.savez(cache/(group+'_batch'+str(bs)+'_repeats'+str(args.repeats)+'.npz'),ids=np.array([r['qid'] for r in rows]),vectors=np.concatenate(vectors))
  except torch.OutOfMemoryError:
   report={'batch':bs,'group':group,'status':'oom'}
  results.append(report);print('PILOT',json.dumps(report),flush=True);gc.collect();torch.cuda.empty_cache()
summary={'gpu':torch.cuda.get_device_name(),'dtype':'bfloat16','revision':rev,'image_preprocessing':'thumbnail336 BICUBIC JPEG85 on CPU; matches full OpenEmbed staging','prompt':'same caption-to-image instruction as proxy-only, with reference images prepended','counts_by_actual_reference_count':counts,'sampling':'seed419 random12 + longest-proxy4 per group; warmup excluded','repeats':args.repeats,'results':results}
for bs in args.batches:
 entries={r['group']:r for r in results if r['batch']==bs and r['status']=='ok'}
 if len(entries)==2:summary['estimated_full_encode_seconds_batch'+str(bs)]=sum(counts[k]*entries[k]['sec_per_query'] for k in counts)
(cache/args.report).write_text(json.dumps(summary,indent=2),encoding='utf-8');print('COMPLETE',json.dumps(summary),flush=True)
