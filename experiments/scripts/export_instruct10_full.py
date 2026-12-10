"""Merge completed L4 chunks into full_scores.parquet and bundle reports for download."""
import gzip
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

ROOT = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full')
DEST = ROOT / 'l4'
CHUNKS_DIR = DEST / 'chunks'


def main():
    chunks = sorted(CHUNKS_DIR.glob('chunk_*.jsonl.gz'))
    assert chunks, 'No chunks found'
    rows = []
    for path in chunks:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for line in f:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    assert len(df) == 1248740, f'Expected 1248740 rows, got {len(df)}'
    assert df[['qid', 'candidate']].drop_duplicates().shape[0] == 1248740, 'Duplicate (qid, candidate) found'
    assert df[['yes_logit', 'no_logit', 'score']].notna().all().all(), 'NaN scores found'

    parquet_path = DEST / 'full_scores.parquet'
    tmp = parquet_path.with_suffix('.partial')
    df.to_parquet(tmp, index=False)
    tmp.replace(parquet_path)
    print(f'Saved {parquet_path} ({parquet_path.stat().st_size} bytes)', flush=True)

    archive = Path('/content/instruct10_full_reports.zip')
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        for name in ['cpu_preparation.json', 'full_manifest.json']:
            p = ROOT / name
            if p.is_file():
                z.write(p, name)
        for p in DEST.glob('*.json'):
            z.write(p, f'l4/{p.name}')
        for p in DEST.glob('*.log'):
            z.write(p, f'l4/{p.name}')
        z.write(parquet_path, f'l4/{parquet_path.name}')
    print(f'EXPORT_READY {archive} {archive.stat().st_size}', flush=True)


if __name__ == '__main__':
    main()
