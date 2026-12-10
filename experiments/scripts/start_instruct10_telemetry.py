"""Monitor resumed worker GPU memory independently until terminal status."""
from pathlib import Path
import subprocess
import sys

p = Path('/content/instruct10_pilot/telemetry.py')
p.write_text('''
import json, pathlib, subprocess, time
root=pathlib.Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot/l4')
rows=[]
started=time.perf_counter()
while True:
    value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
    rows.append(dict(seconds=time.perf_counter()-started,reading=value))
    if len(rows)%10==0:
        (root/'gpu_telemetry_resumed.json').write_text(json.dumps(rows))
    try:
        status=json.loads((root/'worker_status.json').read_text())['status']
    except (ValueError,FileNotFoundError):
        status='RUNNING'
    if status in ['COMPLETE','FAILED']:
        break
    time.sleep(2)
(root/'gpu_telemetry_resumed.json').write_text(json.dumps(rows))
''')
proc = subprocess.Popen([sys.executable,str(p)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
print('TELEMETRY_STARTED',proc.pid,flush=True)
