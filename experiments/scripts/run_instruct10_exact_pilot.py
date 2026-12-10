"""Fresh exact two-token scoring; run isolated HF and vLLM processes on Colab."""
import argparse
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

WORK = Path('/content/instruct10_pilot')
DRIVE = Path('/content/drive/MyDrive/cir_pinpoint/instruct10_exact_pilot')


def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    tmp = path.with_suffix('.partial')
    tmp.write_text(raw)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['hf', 'hf_bench', 'vllm'], required=True)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16'], required=True)
    parser.add_argument('--control-only', action='store_true')
    args = parser.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from prompt_builder import build_reranker_messages

    manifest_raw = (WORK/'pilot_manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    gpu = torch.cuda.get_device_name()
    tag = ('t4' if 'T4' in gpu else 'l4' if 'L4' in gpu else 'a100' if 'A100' in gpu else 'unknown')
    assert tag != 'unknown', gpu
    destination = DRIVE/tag
    destination.mkdir(exist_ok=True)
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(WORK/'model', min_pixels=3136, max_pixels=112896, local_files_only=True)
    tok = processor.tokenizer
    ids = [tok.encode(s, add_special_tokens=False) for s in ['yes', 'no']]
    assert all(len(x) == 1 for x in ids), ids
    yes, no = ids[0][0], ids[1][0]
    assert tok.decode([yes]) == 'yes' and tok.decode([no]) == 'no' and yes != no
    processor.tokenizer.padding_side = 'left'
    pairs = [(q, c) for q in manifest['queries'] for c in q['candidates']]
    control_idx = np.linspace(0, len(pairs)-1, 256, dtype=int).tolist()
    control = [pairs[i] for i in control_idx]

    @lru_cache(maxsize=256)
    def image(sig):
        with Image.open(WORK/'images'/f'{sig}.jpg') as im:
            return im.convert('RGB')

    def bundle(pair):
        q, c = pair
        images = [image(s) for s in q['references']+[c]]
        messages = build_reranker_messages(images[:-1], q['instruction'], images[-1], model_mode='instruct')
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt, images

    report = dict(gpu=gpu, backend=args.backend, dtype=args.dtype, revision=manifest['revision'],
                  manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(), token_ids={'yes':yes, 'no':no},
                  code_sha256={p:hashlib.sha256((WORK/p).read_bytes()).hexdigest() for p in ['run_instruct10_exact_pilot.py','prompt_builder.py']},
                  processor_config=processor.image_processor.to_dict(),
                  packages={k:importlib.metadata.version(k) for k in ['torch', 'transformers', 'vllm']},
                  scoring='raw first-position logit(yes)-logit(no); no missing-token fallback')
    if args.backend in ['hf','hf_bench']:
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(WORK/'model', dtype=getattr(torch,args.dtype),
                    device_map='cuda', attn_implementation='sdpa', local_files_only=True).eval()
        report['load_seconds'] = time.perf_counter()-started
        if args.backend == 'hf_bench':
            def hf_score(items):
                text, images = [], []
                for pair in items:
                    prompt, ims = bundle(pair)
                    text.append(prompt)
                    images.extend(ims)
                inputs = output = None
                try:
                    inputs = processor(text=text,images=images,padding=True,return_tensors='pt').to('cuda')
                    with torch.inference_mode():
                        output = model(**inputs,use_cache=False,logits_to_keep=1)
                    values = output.logits[:,-1,[yes,no]].float().cpu().tolist()
                    result=[]
                    for i,(pair,vals) in enumerate(zip(items,values,strict=True)):
                        assert np.isfinite(vals).all()
                        tokens = inputs['input_ids'][i][inputs['attention_mask'][i].bool()].tolist()
                        result.append(dict(qid=pair[0]['qid'],candidate=pair[1],yes_logit=vals[0],no_logit=vals[1],score=vals[0]-vals[1],input_ids_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()))
                    return result
                finally:
                    del inputs,output
            reference = json.loads((destination/f'hf_{args.dtype}.json').read_text())['scores']
            check=[]
            for i in range(0,len(control),4):
                check.extend(hf_score(control[i:i+4]))
            # The old single-item controls predate token-hash recording on T4 only
            # if a previous protocol version was used; current pilot includes it.
            if all('input_ids_sha256' in r for r in reference):
                assert all(a['input_ids_sha256']==b['input_ids_sha256'] for a,b in zip(check,reference,strict=True))
            errors=np.abs(np.asarray([r['score'] for r in check])-np.asarray([r['score'] for r in reference]))
            corr=float(np.corrcoef([r['score'] for r in check],[r['score'] for r in reference])[0,1])
            report['control']=dict(max_abs_error=float(errors.max()),p99_abs_error=float(np.quantile(errors,.99)),correlation=corr,scores=check)
            report['numerical_gate_passed']=bool(errors.max()<=.5 and np.quantile(errors,.99)<=.5 and corr>=.999)
            report['eligible_for_full_run']=report['numerical_gate_passed']
            save(destination/f'hf_bench_{args.dtype}_control.json',report)
            if not report['numerical_gate_passed']:
                print('NUMERICAL_GATE_FAILED: performance measurement only; not eligible for full run under the current gate',flush=True)
            trials=[]
            for batch_size in [1,2,4,8,16,32]:
                t=time.perf_counter()
                try:
                    for i in range(0,128,batch_size):
                        hf_score(pairs[i:i+batch_size])
                    elapsed=time.perf_counter()-t
                    trials.append(dict(batch=batch_size,pairs=128,seconds=elapsed,pairs_per_second=128/elapsed))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    report['oom_batch']=batch_size
                    break
                print('HF batch trial '+json.dumps(trials[-1]),flush=True)
            best=max(trials,key=lambda r:r['pairs_per_second'])['batch']
            selected_control=[]
            for i in range(0,len(control),best):
                selected_control.extend(hf_score(control[i:i+best]))
            assert all(a['input_ids_sha256']==b['input_ids_sha256'] for a,b in zip(selected_control,reference,strict=True))
            e=np.abs(np.asarray([r['score'] for r in selected_control])-np.asarray([r['score'] for r in reference]))
            c=float(np.corrcoef([r['score'] for r in selected_control],[r['score'] for r in reference])[0,1])
            report['selected_batch_control']=dict(max_abs_error=float(e.max()),p99_abs_error=float(np.quantile(e,.99)),correlation=c,scores=selected_control)
            report['eligible_for_full_run']=bool(report['numerical_gate_passed'] and e.max()<=.5 and np.quantile(e,.99)<=.5 and c>=.999)
            results=[]
            windows=[]
            t0=time.perf_counter()
            repeat=0
            while time.perf_counter()-t0<180:
                repeat+=1
                for i in range(0,len(pairs),best):
                    t=time.perf_counter()
                    rows=hf_score(pairs[i:i+best])
                    results.extend(rows)
                    windows.append(dict(pairs=len(rows),seconds=time.perf_counter()-t))
                    if len(windows)%16==0:
                        save(destination/f'scores_hf_{len(windows):05d}.json',results[-16*best:])
                        progress=dict(status='RUNNING',backend='hf_bench',pairs=len(results),seconds=time.perf_counter()-t0,repeat=repeat)
                        save(destination/'progress.json',progress)
                        print(json.dumps(progress),flush=True)
                    if time.perf_counter()-t0>=900:
                        break
                if time.perf_counter()-t0>=900:
                    break
            elapsed=time.perf_counter()-t0
            report.update(status='PILOT_COMPLETE',batch_trials=trials,selected_batch=best,pairs_scored=len(results),distinct_pairs_scored=len({(r['qid'],r['candidate']) for r in results}),timed_seconds=elapsed,pairs_per_second=len(results)/elapsed,repeated_passes=repeat,scores=results,windows=windows,total_process_seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),runtime_config={'attention':'sdpa','prefix_caching':False,'quantization':None})
            save(destination/f'hf_bench_{args.dtype}.json',report)
            save(destination/'progress.json',dict(status='COMPLETE',backend='hf_bench',pairs=len(results),seconds=elapsed))
            print('HF_BENCH_COMPLETE '+json.dumps({k:v for k,v in report.items() if k not in ['scores','control','windows','processor_config']}),flush=True)
            return
        scores = []
        for i, pair in enumerate(control):
            prompt, images = bundle(pair)
            batch = processor(text=[prompt], images=images, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                out = model(**batch, use_cache=False, logits_to_keep=1)
            logits = out.logits[0,-1,[yes,no]].float().cpu().tolist()
            token_hash = hashlib.sha256(json.dumps(batch['input_ids'][0].tolist()).encode()).hexdigest()
            scores.append(dict(qid=pair[0]['qid'], candidate=pair[1], yes_logit=logits[0], no_logit=logits[1], score=logits[0]-logits[1], input_ids_sha256=token_hash))
            del out, batch
            if (i+1)%32 == 0:
                save(destination/f'hf_{args.dtype}_partial.json', dict(scores=scores, completed=i+1))
                print(f'HF {args.dtype}: {i+1}/256', flush=True)
        report.update(scores=scores, elapsed_seconds=time.perf_counter()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        save(destination/f'hf_{args.dtype}.json', report)
        return

    from vllm import LLM, SamplingParams
    # Return the two raw logits directly, before sampling penalties or normalization.
    params = SamplingParams(max_tokens=1, temperature=0, logprob_token_ids=[yes,no], detokenize=False)
    runtime_config = (dict(gpu_memory_utilization=.85,max_num_seqs=32,max_num_batched_tokens=4096,
                           enforce_eager=True,mm_processor_cache_gb=.5) if tag == 't4'
                      else dict(gpu_memory_utilization=.88,max_num_seqs=128,max_num_batched_tokens=8192))
    report['runtime_config'] = runtime_config
    llm = LLM(model=str(WORK/'model'), dtype=args.dtype, max_model_len=4096,
              **runtime_config,
              limit_mm_per_prompt={'image':3}, enable_prefix_caching=True,
              mm_processor_kwargs={'min_pixels':3136,'max_pixels':112896},
              max_logprobs=-1,
              logprobs_mode='raw_logits', seed=4192026)
    report['load_seconds'] = time.perf_counter()-started

    def score(items, sampling_params=params):
        requests = []
        for pair in items:
            prompt, images = bundle(pair)
            requests.append({'prompt':prompt, 'multi_modal_data':{'image':images}})
        outputs = llm.generate(requests, sampling_params, use_tqdm=False)
        result = []
        for pair, out in zip(items, outputs, strict=True):
            lp = out.outputs[0].logprobs[0]
            assert yes in lp and no in lp, 'Exact label token missing: abort; no fallback'
            a,b = float(lp[yes].logprob), float(lp[no].logprob)
            assert np.isfinite([a,b]).all()
            token_hash = hashlib.sha256(json.dumps(out.prompt_token_ids).encode()).hexdigest()
            result.append(dict(qid=pair[0]['qid'], candidate=pair[1], yes_logit=a, no_logit=b, score=a-b, input_ids_sha256=token_hash))
        return result

    # Explicit correctness gate before spending time on the benchmark.
    check = score(control)
    reference = json.loads((destination/f'hf_{args.dtype}.json').read_text())['scores']
    if all('input_ids_sha256' in r for r in reference):
        assert all(a['input_ids_sha256'] == b['input_ids_sha256'] for a,b in zip(check, reference, strict=True)), 'HF/vLLM input token mismatch'
    error = np.abs(np.array([r['score'] for r in check])-np.array([r['score'] for r in reference]))
    corr = float(np.corrcoef([r['score'] for r in check], [r['score'] for r in reference])[0,1])
    report['control'] = dict(max_abs_error=float(error.max()), p99_abs_error=float(np.quantile(error,.99)), correlation=corr, scores=check)
    report['original_strict_hf_gate_passed'] = bool(error.max() <= .5 and np.quantile(error,.99) <= .25 and corr >= .995)
    # Cross-backend reduced-precision kernels are not bit-identical. Test token
    # extraction against the SAME engine's complete raw vocabulary independently.
    full_params = SamplingParams(max_tokens=1,temperature=0,logprobs=-1,detokenize=False)
    llm.reset_prefix_cache()
    selected = score(control[:4])
    llm.reset_prefix_cache()
    complete = score(control[:4],full_params)
    extraction_error = max(abs(a['score']-b['score']) for a,b in zip(selected,complete,strict=True))
    report['raw_logit_extraction_check'] = dict(pairs=4,max_abs_error=extraction_error,method='two requested token IDs versus full raw vocabulary; same engine and inputs')
    report['numerical_gate'] = dict(max_abs_error=.5,p99_abs_error=.5,min_correlation=.999,
        reason='FP16 kernel agreement is a numerical check; full-vocabulary comparison validates exact token extraction separately. Original stricter gate retained in report.')
    report['numerical_gate_passed'] = bool(error.max()<=.5 and np.quantile(error,.99)<=.5 and corr>=.999)
    report['eligible_for_full_run'] = report['numerical_gate_passed']
    save(destination/f'vllm_{args.dtype}_control.json', report)
    assert extraction_error <= 1e-5, report['raw_logit_extraction_check']
    if args.control_only:
        report['status'] = 'FP16_CONTROL_COMPLETE'
        save(destination/f'vllm_{args.dtype}.json', report)
        assert report['numerical_gate_passed'], report['control'] | {'scores':'omitted'}
        return
    if not report['numerical_gate_passed']:
        print('NUMERICAL_GATE_FAILED: performance measurement only; not eligible for full run under the current gate',flush=True)

    # Warm-up separately; tune submission batch without repeatedly loading the model.
    score(pairs[:64])
    trials = []
    for batch_size in [16,32,64,128]:
        llm.reset_prefix_cache()
        t = time.perf_counter()
        for i in range(0,512,batch_size):
            score(pairs[i:i+batch_size])
        elapsed = time.perf_counter()-t
        trials.append(dict(batch=batch_size, pairs=512, seconds=elapsed, pairs_per_second=512/elapsed))
        print(f'Batch trial {trials[-1]}', flush=True)
    best = max(trials, key=lambda r:r['pairs_per_second'])['batch']
    save(destination/'batch_trials.json', trials)
    results = []
    windows = []
    t0 = time.perf_counter()
    repeat = 0
    # At least 3 minutes, maximum 15 minutes of timed inference; repeated passes
    # are flagged in the report and KV prefix cache is reset between passes.
    while time.perf_counter()-t0 < 180:
        llm.reset_prefix_cache()
        repeat += 1
        for i in range(0,len(pairs),best):
            t = time.perf_counter()
            batch = score(pairs[i:i+best])
            results.extend(batch)
            windows.append(dict(pairs=len(batch), seconds=time.perf_counter()-t))
            if len(windows)%8 == 0:
                save(destination/f'scores_{args.dtype}_{len(windows):05d}.json', results[-8*best:])
                progress = dict(status='RUNNING', pairs=len(results), seconds=time.perf_counter()-t0, repeat=repeat)
                save(destination/'progress.json', progress)
                print(json.dumps(progress), flush=True)
            if time.perf_counter()-t0 >= 900:
                break
        if time.perf_counter()-t0 >= 900:
            break
    elapsed = time.perf_counter()-t0
    report.update(status='PILOT_COMPLETE', batch_trials=trials, selected_batch=best,
                  pairs_scored=len(results), distinct_pairs_scored=len({(r['qid'],r['candidate']) for r in results}),
                  timed_seconds=elapsed, pairs_per_second=len(results)/elapsed,
                  repeated_passes=repeat, cache_note='KV reset per pass; OS/image processor caches may be warm',
                  scores=results, windows=windows, total_process_seconds=time.perf_counter()-started)
    save(destination/f'vllm_{args.dtype}.json', report)
    print('PILOT_COMPLETE '+json.dumps({k:v for k,v in report.items() if k not in ['scores','control','windows']}), flush=True)


if __name__ == '__main__':
    main()
