"""Retry T4 with bounded memory and eager execution, keeping first failure logs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root=Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
dest=root/'t4'
work=Path('/content/instruct10_pilot')
assert 'T4' in subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
backup=dest/'failed_default_initialization'
backup.mkdir(exist_ok=True)
for name in ['worker.log','worker_status.json','gpu_telemetry.json']:
    if (dest/name).exists() and not (backup/name).exists():
        shutil.copyfile(dest/name,backup/name)
shutil.copyfile('/content/run_instruct10_exact_pilot.py',work/'run_instruct10_exact_pilot.py')
shutil.copyfile('/content/run_instruct10_exact_pilot.py',root/'run_instruct10_exact_pilot.py')
meta=json.loads((root/'code_model_sha256.json').read_text())
meta['run_instruct10_exact_pilot.py']=hashlib.sha256((work/'run_instruct10_exact_pilot.py').read_bytes()).hexdigest()
(root/'code_model_sha256.json').write_text(json.dumps(meta,indent=2))
script=work/'t4_safe_worker.py'
script.write_text('''
import json,pathlib,subprocess,sys,time,traceback,threading
root=pathlib.Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot/t4')
work=pathlib.Path('/content/instruct10_pilot')
start=time.perf_counter()
samples=[]
done=threading.Event()
def sample():
    while not done.is_set():
        try:
            value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
            samples.append(dict(seconds=time.perf_counter()-start,reading=value))
        except Exception:
            pass
        done.wait(2)
threading.Thread(target=sample,daemon=True).start()
try:
    (root/'worker_status.json').write_text(json.dumps(dict(status='RUNNING',backend='hf_bench',dtype='float16',retry='t4_transformers',setup_seconds=276.347336774)))
    subprocess.run([sys.executable,'-u',str(work/'run_instruct10_exact_pilot.py'),'--backend','hf_bench','--dtype','float16'],check=True,timeout=1800,cwd=work)
    (root/'worker_status.json').write_text(json.dumps(dict(status='COMPLETE',backend='hf_bench',benchmark_dtype='float16',retry='t4_transformers',setup_seconds=276.347336774,resume_seconds=time.perf_counter()-start)))
except BaseException as exc:
    (root/'worker_status.json').write_text(json.dumps(dict(status='FAILED',error=repr(exc),resume_seconds=time.perf_counter()-start)))
    traceback.print_exc()
    raise
finally:
    done.set()
    (root/'gpu_telemetry_resumed.json').write_text(json.dumps(samples))
''')
with (dest/'worker.log').open('a') as stream:
    p=subprocess.Popen([sys.executable,'-u',str(script)],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print('T4_SAFE_RETRY_STARTED',p.pid,flush=True)
