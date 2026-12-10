"""Short status poll: CLI can run repeatedly without a long-lived monitor."""
import json
from pathlib import Path
import subprocess
import re

root = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
offset_path = Path('/content/instruct10_monitor_offsets.json')
offsets = json.loads(offset_path.read_text()) if offset_path.exists() else {}
try:
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    active = 't4' if 'T4' in gpu else 'l4' if 'L4' in gpu else 'a100' if 'A100' in gpu else None
except (OSError,subprocess.CalledProcessError):
    active = None
for tag in ['l4','t4','a100']:
    if active and tag != active:
        continue
    directory = root/tag
    if not directory.exists():
        continue
    print(tag, flush=True)
    for name in ['worker_status.json','progress.json']:
        path = directory/name
        if path.exists():
            print(name+': '+path.read_text(),flush=True)
    for dtype in ['bfloat16','float16']:
        path = directory/f'vllm_{dtype}_control.json'
        if path.exists():
            r = json.loads(path.read_text())
            print(dtype+' control: '+json.dumps({k:v for k,v in r['control'].items() if k != 'scores'}),flush=True)
            if 'raw_logit_extraction_check' in r:
                print('raw_logit_extraction_check: '+json.dumps(r['raw_logit_extraction_check']),flush=True)
    path = directory/'hf_bench_float16_control.json'
    if path.exists():
        r=json.loads(path.read_text())
        print('HF batch control: '+json.dumps({k:v for k,v in r['control'].items() if k!='scores'}),flush=True)
    path = directory/'worker.log'
    if path.exists():
        size = path.stat().st_size
        previous = offsets.get(tag, max(0,size-3000))
        with path.open('rb') as f:
            f.seek(max(previous if previous <= size else 0,size-4000))
            new=f.read().decode(errors='replace')
            lines=[line for line in new.splitlines() if re.search(r'batch trial|Batch trial|COMPLETE|NUMERICAL_GATE|Traceback|Error:|ERROR|warmup|compil',line,re.I)]
            for line in lines[-8:]:
                print(line[:800],flush=True)
        offsets[tag] = size
offset_path.write_text(json.dumps(offsets))
