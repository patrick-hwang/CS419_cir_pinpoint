"""Prepare images and benchmark InternVL on frozen WeMM Top-50 candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from threading import local
import time

import requests
from PIL import Image


MODEL = "OpenGVLab/InternVL3-1B"
MODEL_35 = "OpenGVLab/InternVL3_5-1B"
WEMM_PARAMETERS = 2_720_809_792
PROMPT = (
    "Judge whether the candidate image is a correct result for the requested change "
    "given the reference images. Follow the instruction, including any exclusions, "
    "and preserve the relevant unchanged details. Answer only Yes or No.\n"
)
HTTP = local()


def get_image(signature, cache, *, allow_download):
    path = cache / f"{signature}.jpg"
    if path.exists():
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except OSError:
            pass
    if not allow_download:
        raise ValueError(f"Missing or unreadable cached image {signature}")
    if not hasattr(HTTP, "session"):
        HTTP.session = requests.Session()
    last_error = None
    for size in ("736x", "originals", "474x", "236x"):
        url = f"https://i.pinimg.com/{size}/{signature[:2]}/{signature[2:4]}/{signature[4:6]}/{signature}.jpg"
        for attempt in range(3):
            try:
                with HTTP.session.get(url, timeout=(5, 10)) as response:
                    response.raise_for_status()
                    data = response.content
                with Image.open(BytesIO(data)) as image:
                    rgb = image.convert("RGB")
            except requests.RequestException as exc:
                last_error = exc
                if exc.response is not None and exc.response.status_code in (404, 410):
                    break
                time.sleep(0.35 * (attempt + 1))
            except OSError as exc:
                last_error = exc
                break
            else:
                write_atomic(path, data)
                return rgb
    raise ValueError(f"Cannot retrieve image {signature}") from last_error


def write_atomic(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    write_atomic(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


def prepare_images(rows, cache, workers):
    signatures = dict.fromkeys(
        signature for row in rows for signature in row["references"] + row["candidates"]
    )

    def fetch(signature):
        try:
            get_image(signature, cache, allow_download=True)
        except ValueError:
            return signature

    pending = []
    signature_list = list(signatures)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(signature_list), 512):
            block = signature_list[offset:offset + 512]
            pending.extend(failed for failed in pool.map(fetch, block) if failed is not None)
            print(f"Images checked: {offset + len(block)}/{len(signatures)} | missing: {len(pending)}", flush=True)
    report = {"queries": len(rows), "unique_images": len(signatures), "missing_signatures": pending}
    write_json(cache / "image_preparation.json", report)
    if pending:
        raise SystemExit(f"{len(pending)} images unavailable. See image_preparation.json.")


def load_rows(manifest, count):
    rows = json.loads(manifest)
    if not 0 < count <= len(rows):
        raise ValueError(f"Query count must be between 1 and {len(rows)}")
    random.Random(419).shuffle(rows)
    seen = set()
    for row in rows[:count]:
        qid = row["qid"]
        refs, candidates = row["references"], row["candidates"]
        if not re.fullmatch(r"\d+", qid) or qid in seen:
            raise ValueError(f"Invalid or duplicate query ID: {qid}")
        if len(refs) not in (1, 2) or len(candidates) != 50 or len(set(candidates)) != 50:
            raise ValueError(f"Unexpected image counts for query {qid}")
        if any(not re.fullmatch(r"[0-9a-f]{32}", signature) for signature in refs + candidates):
            raise ValueError(f"Invalid image signature for query {qid}")
        seen.add(qid)
    return rows[:count]


def remaining_rows(rows, checkpoint):
    for row in rows:
        path = checkpoint / f"{row['qid']}.json"
        if not path.exists():
            yield row
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        scores = result.get("scores", {})
        if (result.get("qid") != row["qid"] or set(scores) != set(row["candidates"])
                or any(not math.isfinite(score) for score in scores.values())):
            raise ValueError(f"Checkpoint has invalid scores: {path}")


def configure_checkpoint(args, manifest):
    config = {
        "model": args.model, "revision": args.revision, "single_tile_size": 448,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "scorer_version": 1, "precision": "bfloat16", "score": "logit(Yes)-logit(No)",
    }
    if args.sdpa or args.reuse_prefix:
        config.update(sdpa=args.sdpa, reuse_prefix=args.reuse_prefix, batch_size=args.batch_size)
    config_path = args.output / "config.json"
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        if old_config.pop("runner_sha256", None) == "23b8a27533616cf2f47b3cefcc1d18b17ca3a2d922a7f37f9f1096a1e30d5d9e":
            old_config["scorer_version"] = 1
        if old_config != config:
            raise ValueError("Checkpoint belongs to a different inference configuration")
    write_json(config_path, config)


def score_rows(args, rows, cache, checkpoint):
    import torch
    from torchvision import transforms
    from transformers import AutoModel, AutoTokenizer, DynamicCache

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The comparative benchmark requires a CUDA GPU with native BF16")

    # Image workers run concurrently, so avoid a nested pool for tensor transforms.
    torch.set_num_threads(1)
    transform = transforms.Compose([
        transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True, use_fast=False)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModel.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).eval().cuda()
    params = sum(parameter.numel() for parameter in model.parameters())
    if WEMM_PARAMETERS + params >= 4_000_000_000:
        raise ValueError("WeMM and the reranker must total fewer than 4B parameters")
    print(f"GPU={torch.cuda.get_device_name()} params={params}", flush=True)
    decoder = model.language_model.model
    if args.sdpa:
        decoder.config._attn_implementation = "sdpa"
    yes_no = [tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    if any(len(tokens) != 1 for tokens in yes_no):
        raise ValueError("Expected Yes and No to be single tokens")
    token_ids = [tokens[0] for tokens in yes_no]
    context_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    image_tokens = "<img>" + "<IMG_CONTEXT>" * model.num_image_token + "</img>"
    checked_ref_counts = set()

    def score_suffix(embeddings, prefix_cache=None):
        result = decoder(inputs_embeds=embeddings, past_key_values=prefix_cache, use_cache=prefix_cache is not None)
        logits = model.language_model.get_output_embeddings()(result.last_hidden_state[:, -1]).float()
        return logits[:, token_ids[0]] - logits[:, token_ids[1]]

    def score_query(row, pixels):
        refs = row["references"]
        question = PROMPT + "\n".join(
            f"Reference {index + 1}: {image_tokens}" for index in range(len(refs))
        ) + f"\nInstruction: {row['instruction']}\nCandidate: {image_tokens}"
        conversation = model.conv_template.copy()
        conversation.append_message(conversation.roles[0], question)
        conversation.append_message(conversation.roles[1], None)
        encoded = tokenizer(conversation.get_prompt(), return_tensors="pt").input_ids
        image_positions = torch.where(encoded[0] == context_id)[0]
        ref_token_count = len(refs) * model.num_image_token
        if len(image_positions) != ref_token_count + model.num_image_token:
            raise ValueError("Unexpected image token count")
        prefix_end = int(image_positions[ref_token_count])
        ref_positions = image_positions[:ref_token_count].cuda()
        candidate_positions = image_positions[ref_token_count:].cuda()
        embeddings = model.language_model.get_input_embeddings()(encoded.cuda())
        ref_features = model.extract_feature(torch.stack(pixels[:len(refs)]).to("cuda", torch.bfloat16))
        embeddings[:, ref_positions] = ref_features.flatten(0, 1)

        prefix = None
        if args.reuse_prefix:
            prefix = decoder(inputs_embeds=embeddings[:, :prefix_end], use_cache=True).past_key_values.to_legacy_cache()

        scores = []
        for offset in range(len(refs), len(pixels), args.batch_size):
            batch = torch.stack(pixels[offset:offset + args.batch_size]).to("cuda", torch.bfloat16)
            features = model.extract_feature(batch)
            size = len(batch)
            if prefix is None or len(refs) not in checked_ref_counts:
                full = embeddings.expand(size, -1, -1).clone()
                full[:, candidate_positions] = features
                ordinary_scores = score_suffix(full)
            if prefix is None:
                batch_scores = ordinary_scores
            else:
                suffix = embeddings[:, prefix_end:].expand(size, -1, -1).clone()
                suffix[:, candidate_positions - prefix_end] = features
                # The decoder appends to this cache. Its prefix tensors are read-only views.
                batch_cache = DynamicCache.from_legacy_cache(tuple(
                    (key.expand(size, -1, -1, -1), value.expand(size, -1, -1, -1))
                    for key, value in prefix
                ))
                batch_scores = score_suffix(suffix, batch_cache)
                if len(refs) not in checked_ref_counts:
                    torch.testing.assert_close(batch_scores, ordinary_scores, atol=0.0625, rtol=0.01)
                    max_diff = (batch_scores - ordinary_scores).abs().max().item()
                    print(f"Prefix parity: {len(refs)} reference(s), max score difference={max_diff:.5f}", flush=True)
                    checked_ref_counts.add(len(refs))
            scores.extend(batch_scores.tolist())
        if any(not math.isfinite(score) for score in scores):
            raise ValueError(f"Non-finite score for query {row['qid']}")
        return dict(zip(row["candidates"], scores, strict=True))

    def load_query(pool, row):
        return [
            pool.submit(load_pixels, signature)
            for signature in row["references"] + row["candidates"]
        ]

    def load_pixels(signature):
        return transform(get_image(signature, cache, allow_download=not args.cached_images_only))

    run_start = time.perf_counter()
    count = 0
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=args.image_workers) as pool:
        futures = load_query(pool, rows[0])
        for index, row in enumerate(rows, 1):
            start = time.perf_counter()
            try:
                pixels = [future.result() for future in futures]
            except ValueError as exc:
                raise RuntimeError(f"Could not prepare all 50 candidates for query {row['qid']}") from exc
            wait_seconds = time.perf_counter() - start
            if index < len(rows):
                futures = load_query(pool, rows[index])
            result = {
                "qid": row["qid"], "references": len(row["references"]),
                "scores": score_query(row, pixels),
                "image_seconds": wait_seconds, "total_seconds": time.perf_counter() - start,
            }
            write_json(checkpoint / f"{row['qid']}.json", result)
            count += 1
            print(f"{index}/{len(rows)} {row['qid']} {result['total_seconds']:.2f}s", flush=True)
    elapsed = time.perf_counter() - run_start
    print(f"Run complete | scored_pairs={count * 50} pairs_per_second={count * 50 / elapsed:.2f} "
          f"peak_vram_mib={torch.cuda.max_memory_allocated() / 1024**2:.0f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=MODEL, choices=(MODEL, MODEL_35))
    parser.add_argument("--revision")
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-cache", type=Path)
    parser.add_argument("--image-workers", type=int, default=16)
    parser.add_argument("--prepare-images", action="store_true", help="Populate the cache with CPU only")
    parser.add_argument("--cached-images-only", action="store_true", help="Fail if a required image is not in the cache")
    parser.add_argument("--sdpa", action="store_true", help="Use PyTorch SDPA in the language decoder")
    parser.add_argument("--reuse-prefix", action="store_true", help="Reuse decoder KV for reference image(s) and instruction")
    args = parser.parse_args()
    if args.batch_size < 1 or args.image_workers < 1:
        parser.error("Batch size and image workers must be positive")
    if not args.prepare_images and not args.revision:
        parser.error("--revision is required for inference")
    if args.reuse_prefix and args.model != MODEL_35:
        parser.error("--reuse-prefix currently supports InternVL3.5-1B")
    manifest = args.manifest.read_bytes()
    rows = load_rows(manifest, args.queries)
    cache = args.image_cache or args.output / "images"
    cache.mkdir(parents=True, exist_ok=True)
    if args.prepare_images:
        prepare_images(rows, cache, args.image_workers)
        return
    checkpoint = args.output / "scores"
    checkpoint.mkdir(parents=True, exist_ok=True)
    configure_checkpoint(args, manifest)
    pending = list(remaining_rows(rows, checkpoint))
    if pending:
        score_rows(args, pending, cache, checkpoint)
    else:
        print("Run complete. All requested scores already exist.", flush=True)


if __name__ == "__main__":
    main()
