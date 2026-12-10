"""Resume only scoring after a diagnosed configuration failure; keep failed evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
work = Path('/content/instruct10_pilot')
gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
assert 'L4' in gpu
dest = root/'l4'
failed = dest/'failed_missing_processor_limits'
failed.mkdir(exist_ok=True)
for name in ['worker_status.json','worker.log','vllm_bfloat16_control.json','gpu_telemetry.json']:
    p = dest/name
    if p.exists() and not (failed/name).exists():
        shutil.copyfile(p,failed/name)
shutil.copyfile('/content/run_instruct10_exact_pilot.py',work/'run_instruct10_exact_pilot.py')
shutil.copyfile('/content/run_instruct10_exact_pilot.py',root/'run_instruct10_exact_pilot.py')
provenance = json.loads((root/'code_model_sha256.json').read_text())
provenance['run_instruct10_exact_pilot.py'] = hashlib.sha256((work/'run_instruct10_exact_pilot.py').read_bytes()).hexdigest()
(root/'code_model_sha256.json').write_text(json.dumps(provenance,indent=2))
resume = work/'resume_worker.py'
resume.write_text('''
import json, pathlib, subprocess, sys, time, traceback
root = pathlib.Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot/l4')
work = pathlib.Path('/content/instruct10_pilot')
t0 = time.perf_counter()
try:
    for backend, dtype in [('vllm','float16')]:
        (root/'worker_status.json').write_text(json.dumps(dict(status='RUNNING',backend=backend,dtype=dtype,resumed=True,setup_seconds=229.004924031)))
        subprocess.run([sys.executable,'-u',str(work/'run_instruct10_exact_pilot.py'),'--backend',backend,'--dtype',dtype],check=True,timeout=1200,cwd=work)
    (root/'worker_status.json').write_text(json.dumps(dict(status='COMPLETE',setup_seconds=229.004924031,resume_seconds=time.perf_counter()-t0)))
    print('PILOT_WORKER_COMPLETE',flush=True)
except BaseException as exc:
    (root/'worker_status.json').write_text(json.dumps(dict(status='FAILED',error=repr(exc),resume_seconds=time.perf_counter()-t0)))
    traceback.print_exc()
    raise
''')
with (dest/'worker.log').open('a') as stream:
    p = subprocess.Popen([sys.executable,'-u',str(resume)],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print('RESUMED',p.pid,flush=True)
