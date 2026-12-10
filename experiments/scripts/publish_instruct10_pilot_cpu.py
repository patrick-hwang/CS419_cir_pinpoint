"""Publish runner provenance after CPU preparation, before any GPU allocation."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
assert (root/'cpu_preparation.json').exists()
provenance = {}
for name in ['run_instruct10_exact_pilot.py','prompt_builder.py']:
    source = Path('/content')/name
    shutil.copyfile(source, root/name)
    provenance[name] = hashlib.sha256(source.read_bytes()).hexdigest()
for path in sorted((root/'model').glob('*')):
    if path.is_file():
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                digest.update(block)
        provenance['model/'+path.name] = digest.hexdigest()
(root/'code_model_sha256.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps({'status':'PILOT_ASSETS_READY','files':len(provenance),
                  'cpu_report':json.loads((root/'cpu_preparation.json').read_text())}),flush=True)
