"""Stage full CPU assets on L4 Colab and launch resumable full-rerank worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full')
WORK = Path('/content/instruct10_full')

assert os.path.ismount('/content/drive'), 'Google Drive must be mounted'
assert (ROOT / 'cpu_preparation.json').is_file(), 'Run prepare_instruct10_full_cpu.py on CPU first'
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
assert 'L4' in gpu, f'Expected L4 GPU, got {gpu}'

dest = ROOT / 'l4'
dest.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

for name in ['run_instruct10_exact_full.py', 'prompt_builder.py', 'full_manifest.json']:
    shutil.copyfile(ROOT / name, WORK / name)

worker = WORK / 'worker.py'
worker.write_text('''
import json, pathlib, shutil, subprocess, sys, tarfile, time, traceback, threading

root = pathlib.Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full')
work = pathlib.Path('/content/instruct10_full')
dest = root / 'l4'
t0 = time.perf_counter()
telemetry = []
done = threading.Event()

def sample_gpu():
    while not done.is_set():
        try:
            value = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,power.draw', '--format=csv,noheader,nounits'],
                text=True,
            ).strip()
            telemetry.append({'seconds': time.perf_counter() - t0, 'reading': value})
        except Exception:
            pass
        done.wait(5)

threading.Thread(target=sample_gpu, daemon=True).start()

def status(value):
    p = dest / 'worker_status.json'
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps(value))
    tmp.replace(p)

try:
    status({'status': 'SETUP'})
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'vllm==0.34.0', 'transformers==5.22.2'], check=True, timeout=900)
    if not (work / 'model' / 'config.json').is_file():
        shutil.copytree(root / 'model', work / 'model', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.cache'))
    if not (work / 'images').is_dir() or len(list((work / 'images').glob('*.jpg'))) < 83671:
        shutil.copyfile(root / 'full_images.tar', work / 'full_images.tar')
        (work / 'images').mkdir(exist_ok=True)
        with tarfile.open(work / 'full_images.tar') as archive:
            archive.extractall(work / 'images', filter='data')
    setup_seconds = time.perf_counter() - t0
    status({'status': 'RUNNING', 'setup_seconds': setup_seconds})
    subprocess.run([sys.executable, '-u', str(work / 'run_instruct10_exact_full.py')], check=True, cwd=work)
    status({'status': 'COMPLETE', 'setup_seconds': setup_seconds, 'total_seconds': time.perf_counter() - t0})
    print('FULL_WORKER_COMPLETE', flush=True)
except BaseException as exc:
    status({'status': 'FAILED', 'error': repr(exc), 'total_seconds': time.perf_counter() - t0})
    traceback.print_exc()
    raise
finally:
    done.set()
    (dest / f'gpu_telemetry_{int(time.time())}.json').write_text(json.dumps(telemetry))
''')

with (dest / 'worker.log').open('a') as log:
    proc = subprocess.Popen([sys.executable, '-u', str(worker)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(WORK / 'worker.pid').write_text(str(proc.pid))
print(json.dumps({'status': 'FULL_STARTED', 'gpu': gpu, 'pid': proc.pid, 'log': str(dest / 'worker.log')}), flush=True)
