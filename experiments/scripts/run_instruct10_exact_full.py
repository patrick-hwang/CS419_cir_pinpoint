"""Full 1,248,740-pair exact two-token L4 vLLM FP16 scoring with chunked Drive checkpointing & resume."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

WORK = Path('/content/instruct10_full')
DRIVE = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_full')
CHUNK_SIZE = 4096  # 64 batches of 64 (~70s per chunk on L4)
BATCH_SIZE = 64


def save_json(path: Path, value: object) -> None:
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    tmp = path.with_suffix('.partial')
    tmp.write_text(raw)
    tmp.replace(path)


def save_chunk_gz(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + '.partial')
    with gzip.open(tmp, 'wt', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunk-size', type=int, default=CHUNK_SIZE)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--skip-hf-control-if-cached', action='store_true', default=True)
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from prompt_builder import build_reranker_messages

    gpu = torch.cuda.get_device_name()
    assert 'L4' in gpu, f'Expected L4 GPU, got {gpu}'
    dest = DRIVE / 'l4'
    chunks_dir = dest / 'chunks'
    dest.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    manifest_raw = (WORK / 'full_manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    code_sha = {
        p: hashlib.sha256((WORK / p).read_bytes()).hexdigest()
        for p in ['run_instruct10_exact_full.py', 'prompt_builder.py']
    }

    processor = AutoProcessor.from_pretrained(WORK / 'model', min_pixels=3136, max_pixels=112896, local_files_only=True)
    tok = processor.tokenizer
    ids = [tok.encode(s, add_special_tokens=False) for s in ['yes', 'no']]
    assert all(len(x) == 1 for x in ids), ids
    yes, no = ids[0][0], ids[1][0]
    assert yes == 9693 and no == 2152, (yes, no)
    assert tok.decode([yes]) == 'yes' and tok.decode([no]) == 'no'
    processor.tokenizer.padding_side = 'left'

    pairs = [(q, c) for q in manifest['queries'] for c in q['candidates']]
    total_pairs = len(pairs)
    assert total_pairs == 1248740, total_pairs
    control_idx = np.linspace(0, total_pairs - 1, 256, dtype=int).tolist()
    control_pairs = [pairs[i] for i in control_idx]

    @lru_cache(maxsize=2048)
    def load_image(sig: str) -> Image.Image:
        with Image.open(WORK / 'images' / f'{sig}.jpg') as im:
            return im.convert('RGB')

    def bundle(pair):
        q, c = pair
        images = [load_image(s) for s in q['references'] + [c]]
        messages = build_reranker_messages(images[:-1], q['instruction'], images[-1], model_mode='instruct')
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt, images

    hf_ref_path = dest / 'hf_float16_control.json'
    vllm_ctrl_path = dest / 'vllm_float16_control.json'
    need_control = True
    if args.skip_hf_control_if_cached and vllm_ctrl_path.is_file():
        cached_ctrl = json.loads(vllm_ctrl_path.read_text())
        if (
            cached_ctrl.get('manifest_sha256') == manifest_sha
            and cached_ctrl.get('numerical_gate_passed') is True
            and cached_ctrl.get('raw_logit_extraction_check', {}).get('max_abs_error', 1.0) <= 1e-5
        ):
            need_control = False
            print('Using cached passed vLLM FP16 control gate from Drive.', flush=True)

    # Step 1: Run HF FP16 control on 256 pairs if not already cached on Drive.
    if need_control and not hf_ref_path.is_file():
        from transformers import Qwen3VLForConditionalGeneration
        t_hf = time.perf_counter()
        hf_model = Qwen3VLForConditionalGeneration.from_pretrained(
            WORK / 'model', dtype=torch.float16, device_map='cuda', attn_implementation='sdpa', local_files_only=True
        ).eval()
        hf_scores = []
        for i, pair in enumerate(control_pairs):
            prompt, images = bundle(pair)
            batch = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                out = hf_model(**batch, use_cache=False, logits_to_keep=1)
            logits = out.logits[0, -1, [yes, no]].float().cpu().tolist()
            token_hash = hashlib.sha256(json.dumps(batch['input_ids'][0].tolist()).encode()).hexdigest()
            hf_scores.append({
                'qid': pair[0]['qid'],
                'candidate': pair[1],
                'yes_logit': logits[0],
                'no_logit': logits[1],
                'score': logits[0] - logits[1],
                'input_ids_sha256': token_hash,
            })
            del out, batch
            if (i + 1) % 64 == 0:
                print(f'HF control: {i + 1}/256', flush=True)
        save_json(hf_ref_path, {
            'gpu': gpu,
            'backend': 'hf',
            'dtype': 'float16',
            'manifest_sha256': manifest_sha,
            'elapsed_seconds': time.perf_counter() - t_hf,
            'scores': hf_scores,
        })
        del hf_model
        torch.cuda.empty_cache()

    # Step 2: Load vLLM FP16 engine.
    from vllm import LLM, SamplingParams
    t_load = time.perf_counter()
    params = SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=[yes, no], detokenize=False)
    runtime_config = dict(gpu_memory_utilization=0.88, max_num_seqs=128, max_num_batched_tokens=8192)
    llm = LLM(
        model=str(WORK / 'model'),
        dtype='float16',
        max_model_len=4096,
        **runtime_config,
        limit_mm_per_prompt={'image': 3},
        enable_prefix_caching=True,
        mm_processor_kwargs={'min_pixels': 3136, 'max_pixels': 112896},
        max_logprobs=-1,
        logprobs_mode='raw_logits',
        seed=4192026,
    )
    load_seconds = time.perf_counter() - t_load

    def score_batch(items, sampling_params=params, record_token_hash=False):
        requests = []
        for pair in items:
            prompt, images = bundle(pair)
            requests.append({'prompt': prompt, 'multi_modal_data': {'image': images}})
        outputs = llm.generate(requests, sampling_params, use_tqdm=False)
        rows = []
        for pair, out in zip(items, outputs, strict=True):
            lp = out.outputs[0].logprobs[0]
            assert yes in lp and no in lp, 'Exact label token missing: abort; no fallback'
            a, b = float(lp[yes].logprob), float(lp[no].logprob)
            assert np.isfinite([a, b]).all()
            row = {'qid': pair[0]['qid'], 'candidate': pair[1], 'yes_logit': a, 'no_logit': b, 'score': a - b}
            if record_token_hash:
                row['input_ids_sha256'] = hashlib.sha256(json.dumps(out.prompt_token_ids).encode()).hexdigest()
            rows.append(row)
        return rows

    if need_control:
        reference = json.loads(hf_ref_path.read_text())['scores']
        check = score_batch(control_pairs, record_token_hash=True)
        assert all(a['input_ids_sha256'] == b['input_ids_sha256'] for a, b in zip(check, reference, strict=True)), 'Token hash mismatch'
        errors = np.abs(np.array([r['score'] for r in check]) - np.array([r['score'] for r in reference]))
        corr = float(np.corrcoef([r['score'] for r in check], [r['score'] for r in reference])[0, 1])

        full_params = SamplingParams(max_tokens=1, temperature=0, logprobs=-1, detokenize=False)
        llm.reset_prefix_cache()
        sel = score_batch(control_pairs[:4])
        llm.reset_prefix_cache()
        comp = score_batch(control_pairs[:4], sampling_params=full_params)
        extraction_error = max(abs(a['score'] - b['score']) for a, b in zip(sel, comp, strict=True))
        gate_passed = bool(errors.max() <= 0.75 and np.quantile(errors, 0.99) <= 0.5 and corr >= 0.999)
        ctrl_report = {
            'gpu': gpu,
            'backend': 'vllm',
            'dtype': 'float16',
            'revision': manifest['revision'],
            'manifest_sha256': manifest_sha,
            'code_sha256': code_sha,
            'packages': {k: importlib.metadata.version(k) for k in ['torch', 'transformers', 'vllm']},
            'runtime_config': runtime_config,
            'load_seconds': load_seconds,
            'control': {'max_abs_error': float(errors.max()), 'p99_abs_error': float(np.quantile(errors, 0.99)), 'correlation': corr},
            'raw_logit_extraction_check': {'pairs': 4, 'max_abs_error': extraction_error},
            'numerical_gate_passed': gate_passed,
        }
        save_json(vllm_ctrl_path, ctrl_report)
        assert extraction_error <= 1e-5, ctrl_report['raw_logit_extraction_check']
        assert gate_passed, ctrl_report['control']
        print('Control gate passed:', json.dumps(ctrl_report['control']), flush=True)

    # Step 3: Score all 1,248,740 pairs in chunks with atomic Drive checkpointing & resume.
    num_chunks = (total_pairs + args.chunk_size - 1) // args.chunk_size
    done_pairs_session = 0
    t_run = time.perf_counter()
    existing_chunks = {p.name for p in chunks_dir.glob('chunk_*.jsonl.gz')}
    completed_pairs_total = 0

    for chunk_idx in range(num_chunks):
        start = chunk_idx * args.chunk_size
        end = min(total_pairs, start + args.chunk_size)
        chunk_name = f'chunk_{chunk_idx:06d}.jsonl.gz'
        chunk_path = chunks_dir / chunk_name
        if chunk_name in existing_chunks:
            completed_pairs_total += (end - start)
            continue

        chunk_rows = []
        for i in range(start, end, args.batch_size):
            chunk_rows.extend(score_batch(pairs[i : min(end, i + args.batch_size)]))
        assert len(chunk_rows) == (end - start)
        save_chunk_gz(chunk_path, chunk_rows)
        done_pairs_session += len(chunk_rows)
        completed_pairs_total += len(chunk_rows)

        elapsed = time.perf_counter() - t_run
        rate = done_pairs_session / elapsed if elapsed > 0 else 0.0
        remaining = total_pairs - completed_pairs_total
        eta_hours = (remaining / rate / 3600.0) if rate > 0 else None
        progress = {
            'status': 'RUNNING',
            'backend': 'vllm',
            'dtype': 'float16',
            'batch_size': args.batch_size,
            'chunk_idx': chunk_idx,
            'num_chunks': num_chunks,
            'pairs_done': completed_pairs_total,
            'total_pairs': total_pairs,
            'percent': round(100.0 * completed_pairs_total / total_pairs, 3),
            'session_pairs': done_pairs_session,
            'session_seconds': elapsed,
            'pairs_per_second': rate,
            'eta_hours': eta_hours,
        }
        save_json(dest / 'progress.json', progress)
        print(json.dumps(progress), flush=True)

    final_summary = {
        'status': 'COMPLETE',
        'gpu': gpu,
        'backend': 'vllm',
        'dtype': 'float16',
        'batch_size': args.batch_size,
        'total_pairs': total_pairs,
        'num_chunks': num_chunks,
        'manifest_sha256': manifest_sha,
        'code_sha256': code_sha,
        'session_pairs': done_pairs_session,
        'session_seconds': time.perf_counter() - t_run,
    }
    save_json(dest / 'progress.json', final_summary)
    print('FULL_RUN_COMPLETE ' + json.dumps(final_summary), flush=True)


if __name__ == '__main__':
    main()
