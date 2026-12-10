"""Export measured reports from Drive; no labels or image data."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')
rows = []
for tag in ['l4','t4','a100']:
    folder = root/tag
    if not folder.exists():
        continue
    row = {'gpu':tag}
    status = folder/'worker_status.json'
    if status.exists():
        row['worker'] = json.loads(status.read_text())
    dtype = 'float16'
    report = folder/f'vllm_{dtype}.json'
    if tag=='t4' and (folder/f'hf_bench_{dtype}.json').exists():
        report=folder/f'hf_bench_{dtype}.json'
    if report.exists():
        value = json.loads(report.read_text())
        for key in ['backend','runtime_config','eligible_for_full_run','numerical_gate_passed','pairs_per_second','pairs_scored','distinct_pairs_scored','timed_seconds',
                    'selected_batch','repeated_passes','load_seconds','total_process_seconds','revision',
                    'manifest_sha256','packages','token_ids','batch_trials']:
            if key in value:
                row[key] = value[key]
        row['control'] = {k:v for k,v in value.get('control',{}).items() if k != 'scores'}
        if 'selected_batch_control' in value:
            row['selected_batch_control']={k:v for k,v in value['selected_batch_control'].items() if k!='scores'}
        row['raw_logit_extraction_check'] = value.get('raw_logit_extraction_check')
        row['original_strict_hf_gate_passed'] = value.get('original_strict_hf_gate_passed')
        row['numerical_gate'] = value.get('numerical_gate')
        row['full_inference_hours'] = 1248740/value['pairs_per_second']/3600
    telemetry = folder/('gpu_telemetry_resumed.json' if (folder/'gpu_telemetry_resumed.json').exists() else 'gpu_telemetry.json')
    if telemetry.exists():
        samples = json.loads(telemetry.read_text())
        memory = [float(s['reading'].split(',')[0]) for s in samples]
        row['max_gpu_memory_mib'] = max(memory,default=0)
    rows.append(row)
summary = root/'benchmark_summary.json'
summary.write_text(json.dumps(rows,indent=2))
archive = Path('/content/instruct10_pilot_reports.zip')
with ZipFile(archive,'w',ZIP_DEFLATED) as z:
    for name in ['benchmark_summary.json','cpu_preparation.json','code_model_sha256.json','pilot_manifest.json','protocol_decisions.json']:
        if (root/name).exists():
            z.write(root/name,name)
    for tag in ['l4','t4','a100']:
        folder = root/tag
        if folder.exists():
            for p in folder.rglob('*'):
                if p.is_file() and (p.suffix in ['.json','.log']) and not p.name.startswith('scores_'):
                    z.write(p,f'{tag}/{p.relative_to(folder).as_posix()}')
print(json.dumps(rows),flush=True)
print(f'EXPORT_READY {archive} {archive.stat().st_size}',flush=True)
