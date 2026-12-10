"""Stage prepared CPU assets and launch bounded, Drive-checkpointed pilot worker."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
WORK = Path('/content/instruct10_pilot')
assert os.path.ismount('/content/drive')
assert (ROOT/'cpu_preparation.json').is_file(), 'CPU prep not complete'
provenance = json.loads((ROOT/'code_model_sha256.json').read_text())
for name in ['run_instruct10_exact_pilot.py','prompt_builder.py']:
    provenance[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
(ROOT/'code_model_sha256.json').write_text(json.dumps(provenance,indent=2))
gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
tag = 't4' if 'T4' in gpu else 'l4' if 'L4' in gpu else 'a100' if 'A100' in gpu else None
assert tag is not None, gpu
destination = ROOT/tag
destination.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
for name in ['run_instruct10_exact_pilot.py','prompt_builder.py','pilot_manifest.json']:
    shutil.copyfile(ROOT/name, WORK/name)
worker = WORK/'worker.py'
worker.write_text('''
import json, os, pathlib, shutil, subprocess, sys, tarfile, time, traceback, threading
root = pathlib.Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
work = pathlib.Path('/content/instruct10_pilot')
gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
tag = 't4' if 'T4' in gpu else 'l4' if 'L4' in gpu else 'a100'
dest = root/tag
t0 = time.perf_counter()
telemetry = []
done = threading.Event()
def sample_gpu():
    while not done.is_set():
        try:
            value = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
            telemetry.append(dict(seconds=time.perf_counter()-t0, reading=value))
        except Exception:
            pass
        done.wait(2)
threading.Thread(target=sample_gpu,daemon=True).start()
def status(value):
    p = dest/'worker_status.json'
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps(value))
    tmp.replace(p)
try:
    status(dict(status='SETUP', gpu=gpu))
    subprocess.run([sys.executable,'-m','pip','install','-q','vllm==0.34.0','transformers==5.22.2'],check=True,timeout=900)
    shutil.copytree(root/'model',work/'model',dirs_exist_ok=True,ignore=shutil.ignore_patterns('.cache'))
    shutil.copyfile(root/'pilot_images.tar',work/'pilot_images.tar')
    (work/'images').mkdir(exist_ok=True)
    with tarfile.open(work/'pilot_images.tar') as archive:
        archive.extractall(work/'images',filter='data')
    setup = time.perf_counter()-t0
    dtype = 'float16'
    commands = [('hf',dtype),('vllm',dtype)]
    for backend, dt in commands:
        status(dict(status='RUNNING',backend=backend,dtype=dt,setup_seconds=setup))
        subprocess.run([sys.executable,'-u',str(work/'run_instruct10_exact_pilot.py'),'--backend',backend,'--dtype',dt],check=True,timeout=1200,cwd=work)
    diagnostic_exit = None
    if tag != 't4':
        status(dict(status='RUNNING',backend='bf16_diagnostic',dtype='bfloat16',setup_seconds=setup))
        subprocess.run([sys.executable,'-u',str(work/'run_instruct10_exact_pilot.py'),'--backend','hf','--dtype','bfloat16'],check=True,timeout=1200,cwd=work)
        diagnostic_exit = subprocess.run([sys.executable,'-u',str(work/'run_instruct10_exact_pilot.py'),'--backend','vllm','--dtype','bfloat16','--control-only'],check=False,timeout=1200,cwd=work).returncode
    status(dict(status='COMPLETE',gpu=gpu,benchmark_dtype=dtype,bf16_diagnostic_exitcode=diagnostic_exit,setup_seconds=setup,total_seconds=time.perf_counter()-t0))
    print('PILOT_WORKER_COMPLETE',flush=True)
except BaseException as exc:
    status(dict(status='FAILED',error=repr(exc),total_seconds=time.perf_counter()-t0))
    traceback.print_exc()
    raise
finally:
    done.set()
    (dest/'gpu_telemetry.json').write_text(json.dumps(telemetry))
''')
with (destination/'worker.log').open('a') as log:
    proc = subprocess.Popen([sys.executable,'-u',str(worker)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(WORK/'worker.pid').write_text(str(proc.pid))
print(json.dumps(dict(status='PILOT_STARTED',gpu=gpu,pid=proc.pid,log=str(destination/'worker.log'))),flush=True)
