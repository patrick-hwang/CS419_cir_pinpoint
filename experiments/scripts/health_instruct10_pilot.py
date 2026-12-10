"""Inspect active pilot child processes without printing environment or credentials."""
import json
from pathlib import Path
import shutil
import subprocess
import time

work = Path('/content/instruct10_pilot')
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],text=True),flush=True)
print('disk',shutil.disk_usage('/content'),flush=True)
for name in ['/sys/fs/cgroup/memory.events','/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.peak']:
    p = Path(name)
    if p.exists():
        print(name,p.read_text(),flush=True)
print('host_memory', '\n'.join(Path('/proc/meminfo').read_text().splitlines()[:3]),flush=True)
if (work/'model').exists():
    print('staged_model_files',[(p.name,p.stat().st_size) for p in (work/'model').glob('*') if p.is_file()],flush=True)
print(subprocess.check_output(['ps','-eo','pid,ppid,etimes,comm'],text=True)[-5000:],flush=True)
for tag in ['l4','t4','a100']:
    p = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')/tag/'worker_status.json'
    if p.exists():
        print(tag, 'status_age_seconds',time.time()-p.stat().st_mtime,p.read_text(),flush=True)
