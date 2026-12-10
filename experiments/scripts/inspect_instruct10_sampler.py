"""Read installed sampler warmup implementation to diagnose T4 startup exits."""
from pathlib import Path
import importlib.metadata

base=Path(importlib.metadata.distribution('vllm').locate_file('vllm'))
for path in [base/'v1/worker/gpu/model_runner.py',base/'v1/worker/gpu_worker.py']:
    text=path.read_text().splitlines()
    for i,line in enumerate(text):
        if ('dummy_sampler' in line or ('max_logprobs' in line and 'self.' in line)):
            print(str(path),i+1,flush=True)
            print('\n'.join(text[max(0,i-5):i+22]),flush=True)
