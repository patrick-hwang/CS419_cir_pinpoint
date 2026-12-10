"""Monitor full L4 rerank progress from Drive."""
import json
from pathlib import Path

dest = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full/l4')
for name in ['worker_status.json', 'progress.json']:
    p = dest / name
    print(f'=== {name} ===')
    print(p.read_text() if p.is_file() else 'MISSING')
chunks = sorted((dest / 'chunks').glob('chunk_*.jsonl.gz')) if (dest / 'chunks').is_dir() else []
print(f'chunks: {len(chunks)}')
log = dest / 'worker.log'
if log.is_file():
    lines = log.read_text().splitlines()[-15:]
    print('=== worker.log (tail) ===')
    print('\n'.join(lines))
