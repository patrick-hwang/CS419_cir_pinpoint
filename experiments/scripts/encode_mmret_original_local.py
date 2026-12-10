"""Rebuild original MMRet queries with original 736px references, GPU FP16, raw-feature sum."""
import os,json,time,urllib.request,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME',str(ROOT/'experiments/cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING','1')
import numpy as np,pandas as pd
from PIL import Image
cache=ROOT/'experiments/cache/mmret_original_local';cache.mkdir(parents=True,exist_ok=True)
images=cache/'references';images.mkdir(exist_ok=True)
gt=pd.read_parquet(ROOT/'web-ui/data/pinpoint_licensed.parquet')
valid=lambda x:x is not None and str(x).lower() not in ('','none','nan')
sigs=sorted({str(x) for col in ['query_image_signature','query_image_signature2'] for x in gt[col] if valid(x)})
def fetch(s):
 p=images/(s+'.jpg')
 if p.exists():return
 for attempt in range(3):
  try:
   url=f'https://i.pinimg.com/736x/{s[:2]}/{s[2:4]}/{s[4:6]}/{s}.jpg'
   with urllib.request.urlopen(url,timeout=45) as response:data=response.read()
   p.write_bytes(data)
   with Image.open(p) as im:im.verify()
   return
  except Exception:
   if p.exists():p.unlink()
   if attempt==2:raise
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
 for i,_ in enumerate(pool.map(fetch,sigs),1):
  if i%200==0 or i==len(sigs):print('CPU_REFERENCE_DOWNLOAD',i,len(sigs),flush=True)
import torch
from transformers import CLIPModel,CLIPProcessor
rev=json.loads((ROOT/'experiments/cache/proxy_only_local/mmret/config.json').read_text())['revision']
proc=CLIPProcessor.from_pretrained('JUNJIE99/MMRet-large',revision=rev,local_files_only=True)
model=CLIPModel.from_pretrained('JUNJIE99/MMRet-large',revision=rev,dtype=torch.float16,local_files_only=True).eval().cuda()
for name in ['vision_model','text_model']:
 e=getattr(model,name).embeddings
 if hasattr(e,'position_ids'):e.position_ids.copy_(torch.arange(e.position_ids.shape[-1],device='cuda').expand_as(e.position_ids))
feat=lambda out:out if isinstance(out,torch.Tensor) else out.pooler_output
torch.cuda.reset_peak_memory_stats();tic=time.perf_counter();raw={}
with torch.inference_mode():
 for start in range(0,len(sigs),8):
  keys=sigs[start:start+8];pils=[]
  for s in keys:
   with Image.open(images/(s+'.jpg')) as im:pils.append(im.convert('RGB'))
  inp=proc(images=pils,return_tensors='pt')['pixel_values'].to(device='cuda',dtype=torch.float16)
  v=feat(model.get_image_features(pixel_values=inp)).float().cpu().numpy()
  raw.update(dict(zip(keys,v)))
  if start%200==0:print('GPU_REFERENCE_ENCODE',start,len(sigs),flush=True)
 texts=[]
 for start in range(0,len(gt),32):
  inp=proc(text=gt.instruction.iloc[start:start+32].tolist(),padding=True,truncation=True,return_tensors='pt').to('cuda')
  texts.append(feat(model.get_text_features(**inp)).float().cpu().numpy())
 text=np.concatenate(texts)
qids=[];vectors=[]
for i,row in enumerate(gt.to_dict('records')):
 refs=[raw[str(row[k])] for k in ['query_image_signature','query_image_signature2'] if valid(row[k])]
 v=np.mean(refs,axis=0)+text[i];v/=np.linalg.norm(v);vectors.append(v);qids.append(str(row['query_id']).removeprefix('query_').zfill(5))
np.savez(cache/'queries.npz',ids=np.array(qids),vectors=np.array(vectors))
report={'queries':len(qids),'reference_images':len(sigs),'revision':rev,'dtype':'float16','encode_seconds':time.perf_counter()-tic,'peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2,'reference_source':'Original Pinterest 736x bytes; CPU download before GPU model load','composition':'normalize(mean(raw image features)+raw text features)','additional_colab_cu':0}
(cache/'report.json').write_text(json.dumps(report,indent=2));print('COMPLETE',json.dumps(report),flush=True)
