"""Compute H4 cosine inputs on CPU from a validated FAISS IndexFlatIP file."""
import json,struct
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
cache=ROOT/'experiments/cache/openembed_full'
ids=json.loads((cache/'gallery_ids.json').read_text())
p=cache/'gallery.faiss'
with p.open('rb') as f:header=f.read(45)
assert header[:4]==b'IxFI'
d=struct.unpack_from('<i',header,4)[0];n=struct.unpack_from('<q',header,8)[0]
assert d==1024 and n==len(ids)==len(set(ids)) and p.stat().st_size==45+n*d*4
v=np.memmap(p,mode='r',dtype='<f4',offset=45,shape=(n,d))
norm=np.linalg.norm(v,axis=1)
assert np.isfinite(v).all() and np.max(np.abs(norm-1))<1e-4
idx={s:i for i,s in enumerate(ids)}
raw=pd.read_parquet(ROOT/'web-ui/data/models/openembed-0_8b_stage_1_1024-d/per_query_eval.parquet')
out={}
for row in raw.to_dict('records'):
    refs=[str(row[k]) for k in ['query_image_signature','query_image_signature2'] if row[k] is not None and str(row[k]) not in ('','None','nan')]
    assert refs and all(s in idx for s in refs)
    q=v[[idx[s] for s in refs]].mean(axis=0);q/=np.linalg.norm(q)
    sigs=list(row['retrieved_items']);assert len(sigs)==50 and all(s in idx for s in sigs)
    cos=np.clip(v[[idx[s] for s in sigs]]@q,-1,1)
    out[str(row['query_id'])]=dict(zip(sigs,map(float,cos)))
assert len(out)==7635
(cache/'openembed_ref_cosines.json').write_text(json.dumps(out,separators=(',',':')))
print('Validated index and computed 7635 x 50 cosines; all reference and candidate vectors present')
