"""End an unqualified, noncompetitive T4 diagnostic after >=3 timed minutes."""
import json
import os
from pathlib import Path
import re
import signal
import time

import psutil

root=Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot/t4')
progress=json.loads((root/'progress.json').read_text())
assert progress['backend']=='hf_bench' and progress['seconds']>=180, progress
report=json.loads((root/'hf_bench_float16_control.json').read_text())
assert report['numerical_gate_passed'] is False
trials=[json.loads(s) for s in re.findall(r'HF batch trial (\{[^\n]+\})',(root/'worker.log').read_text())]
assert len(trials)>=6
best=max(trials[-6:],key=lambda r:r['pairs_per_second'])['batch']
count=progress['pairs']
rows=[]
for path in sorted(root.glob('scores_hf_*.json')):
    window=int(path.stem.rsplit('_',1)[1])
    if window*best<=count:
        rows.extend(json.loads(path.read_text()))
assert len(rows)==count, (len(rows),count)
report.update(status='PILOT_COMPLETE_EARLY',early_stop=True,
    early_stop_reason='At least 3 minutes measured; numerical gate failed and throughput far below L4 CU break-even. No full-run recommendation for this configuration.',
    pairs_scored=count,distinct_pairs_scored=len({(r['qid'],r['candidate']) for r in rows}),
    timed_seconds=progress['seconds'],pairs_per_second=count/progress['seconds'],
    selected_batch=best,batch_trials=trials[-6:],scores=rows,repeated_passes=1,
    selected_batch_control_available=False,runtime_config={'attention':'sdpa','prefix_caching':False,'quantization':None})
target=root/'hf_bench_float16.json'
tmp=target.with_suffix('.partial')
tmp.write_text(json.dumps(report,allow_nan=False))
tmp.replace(target)
parents=[]
for proc in psutil.process_iter(['pid','ppid','cmdline']):
    args=proc.info['cmdline'] or []
    if any(a.endswith('/run_instruct10_exact_pilot.py') for a in args) and 'hf_bench' in args:
        parents.append(psutil.Process(proc.info['ppid']))
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except psutil.TimeoutExpired:
            proc.terminate()
for proc in parents:
    try:
        proc.wait(timeout=15)
    except (psutil.NoSuchProcess,psutil.TimeoutExpired):
        pass
state=dict(status='COMPLETE_EARLY',backend='hf_bench',eligible_for_full_run=False,
    pairs=count,timed_seconds=progress['seconds'],reason=report['early_stop_reason'])
(root/'worker_status.json').write_text(json.dumps(state))
(root/'progress.json').write_text(json.dumps(state))
print(json.dumps({**state,'pairs_per_second':report['pairs_per_second']}),flush=True)
