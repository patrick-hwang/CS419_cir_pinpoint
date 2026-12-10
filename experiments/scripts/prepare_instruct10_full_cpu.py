"""Run on mounted CPU Colab: freeze all 83,671 full-run images into Drive, no network image fetch."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full')
PILOT_MODEL = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot/model')
ASSETS = Path('/content/drive/MyDrive/cir_pinpoint/openembed_qwen_full_top50/assets')
WORK = Path('/content/instruct10_full_cpu')


def main():
    assert not Path('/dev/nvidia0').exists(), 'CPU runtime required'
    assert os.path.ismount('/content/drive'), 'Google Drive must be mounted'
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    manifest_src = Path('/content/full_manifest.json')
    assert manifest_src.is_file(), 'Upload experiments/cache/instruct10_pilot/full_manifest.json to /content/full_manifest.json'
    manifest_raw = manifest_src.read_bytes()
    manifest = json.loads(manifest_raw)
    shutil.copyfile(manifest_src, ROOT / 'full_manifest.json')

    needed = {s for q in manifest['queries'] for s in q['references'] + q['candidates']}
    assert len(needed) == 83671, f'Expected 83671 unique images, got {len(needed)}'

    target_drive = ROOT / 'full_images.tar'
    if target_drive.is_file() and (ROOT / 'cpu_preparation.json').is_file():
        print('full_images.tar and cpu_preparation.json already exist; verifying...', flush=True)
        existing = json.loads((ROOT / 'cpu_preparation.json').read_text())
        if existing.get('images') == len(needed) and existing.get('manifest_sha256') == hashlib.sha256(manifest_raw).hexdigest():
            print(json.dumps(existing), flush=True)
            return

    source = json.loads((ASSETS / 'manifest.json').read_text())
    found = set()
    image_index = {}
    started = time.perf_counter()
    target = WORK / 'full_images.tar'
    with tarfile.open(target, 'w') as out:
        for pack in source['packs']:
            wanted = needed.intersection(pack['available']) - found
            if not wanted:
                continue
            with tarfile.open(ASSETS / pack['archive']) as archive:
                for member in archive:
                    sig = Path(member.name).stem
                    if sig not in wanted:
                        continue
                    assert member.isfile() and member.name == f'{sig}.jpg'
                    raw = archive.extractfile(member).read()
                    out.addfile(member, io.BytesIO(raw))
                    found.add(sig)
                    image_index[sig] = hashlib.sha256(raw).hexdigest()
            print(f"Packed {len(found)}/{len(needed)} images ({pack['archive']})", flush=True)

    assert found == needed, f'Missing {len(needed - found)} images'
    tmp_drive = target_drive.with_suffix('.partial')
    shutil.copyfile(target, tmp_drive)
    tmp_drive.replace(target_drive)
    (ROOT / 'image_sha256.json').write_text(json.dumps(image_index, sort_keys=True))

    # Reuse pinned model snapshot from pilot if already on Drive; otherwise download.
    model_dir = ROOT / 'model'
    if (PILOT_MODEL / 'config.json').is_file() and not (model_dir / 'config.json').is_file():
        print(f'Copying pinned model snapshot from {PILOT_MODEL}...', flush=True)
        shutil.copytree(PILOT_MODEL, model_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.cache'))
    elif not (model_dir / 'config.json').is_file():
        print('Downloading pinned model snapshot on CPU...', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)
        from huggingface_hub import snapshot_download
        snapshot_download(
            manifest['model'],
            revision=manifest['revision'],
            local_dir=str(model_dir),
            ignore_patterns=['*.md', '*.png', '*.jpg', '*.gguf', '*.bin'],
        )

    report = {
        'status': 'CPU_PREP_COMPLETE',
        'images': len(found),
        'image_tar_bytes': target_drive.stat().st_size,
        'seconds': time.perf_counter() - started,
        'revision': manifest['revision'],
        'manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
    }
    (ROOT / 'cpu_preparation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
