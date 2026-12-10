"""Run on mounted CPU Colab: freeze pilot images and model, no image network fetch."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
ASSETS = Path('/content/drive/MyDrive/cir_pinpoint/openembed_qwen_full_top50/assets')
WORK = Path('/content/instruct10_cpu')


def main():
    assert not Path('/dev/nvidia0').exists(), 'CPU runtime required'
    assert os.path.ismount('/content/drive')
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True)
    manifest = json.loads(Path('/content/pilot_manifest.json').read_text())
    shutil.copyfile('/content/pilot_manifest.json', ROOT/'pilot_manifest.json')
    needed = {s for q in manifest['queries'] for s in q['references'] + q['candidates']}
    source = json.loads((ASSETS/'manifest.json').read_text())
    found = set()
    image_index = {}
    started = time.perf_counter()
    target = WORK/'pilot_images.tar'
    with tarfile.open(target, 'w') as out:
        for pack in source['packs']:
            wanted = needed.intersection(pack['available']) - found
            if not wanted:
                continue
            with tarfile.open(ASSETS/pack['archive']) as archive:
                for member in archive:
                    sig = Path(member.name).stem
                    if sig not in wanted:
                        continue
                    assert member.isfile() and member.name == f'{sig}.jpg'
                    stream = archive.extractfile(member)
                    raw = stream.read()
                    import io
                    out.addfile(member, io.BytesIO(raw))
                    found.add(sig)
                    image_index[sig] = hashlib.sha256(raw).hexdigest()
            print(f"Packed {len(found)}/{len(needed)} images ({pack['archive']})", flush=True)
    assert found == needed, sorted(needed-found)
    shutil.copyfile(target, ROOT/target.name)
    (ROOT/'image_sha256.json').write_text(json.dumps(image_index, sort_keys=True))
    print('Images ready; caching pinned model snapshot on CPU', flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)
    from huggingface_hub import snapshot_download
    snapshot_download(manifest['model'], revision=manifest['revision'], local_dir=str(ROOT/'model'),
                      ignore_patterns=['*.md', '*.png', '*.jpg', '*.gguf', '*.bin'])
    report = dict(status='CPU_PREP_COMPLETE', images=len(found),
                  image_tar_bytes=target.stat().st_size, seconds=time.perf_counter()-started,
                  revision=manifest['revision'], manifest_sha256=hashlib.sha256((ROOT/'pilot_manifest.json').read_bytes()).hexdigest())
    (ROOT/'cpu_preparation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
