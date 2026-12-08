"""Candidate-free generation and offline scoring on the official CUB test set."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from .common import load_config, read_json, read_jsonl, resolve, write_json
from .data import load_assets
from .metrics import add_rss, score_output, summarize
from .core.identity import Resolver


def score_predictions(config, predictions, allow_partial=False, identity_equivalent=False,
                      rss_model=None, rss_device="cpu"):
    assets = load_assets(config)
    references = {int(r["image_id"]): r for r in assets["evaluation"]}
    rows = read_jsonl(predictions)
    ids = [int(r["image_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Predictions contain duplicate image IDs")
    if set(ids) - set(references):
        raise ValueError("Predictions contain images outside the official test manifest")
    if not allow_partial and set(ids) != set(references):
        raise ValueError("Expected all 5,794 test predictions; use --allow-partial for a labeled smoke/partial score")
    resolver = Resolver(assets["taxonomy"], assets["aliases"]) if identity_equivalent else None
    scores = []
    for row in rows:
        ref = references[int(row["image_id"])]
        if "class_id" in row and int(row["class_id"]) != ref["class_id"]:
            raise ValueError(f"Prediction class ID disagrees with image {row['image_id']}")
        if "partition" in row and row["partition"] != ref["partition"]:
            raise ValueError(f"Prediction partition disagrees with image {row['image_id']}")
        result = score_output(row["raw_output"], ref["class_id"], ref["partition"], assets["taxonomy"], resolver,
                              identity_equivalent=identity_equivalent, truncated=row.get("truncated", False))
        scores.append(dict(image_id=ref["image_id"], **result))
    if rss_model:
        add_rss(scores, assets["taxonomy"], resolve(config, rss_model), device=rss_device)
    return {
        "scoring_policy": "identity_equivalent_diagnostic" if identity_equivalent else "strict_scientific_name",
        "is_full_test": set(ids) == set(references),
        "predictions_sha256": hashlib.sha256(Path(predictions).read_bytes()).hexdigest(),
        "rss_policy": "scientific references / superclass bird / FP32 SigLIP / 64 tokens" if rss_model else None,
        "metrics": summarize(scores, {"all": 5794, "seen": 3483, "unseen": 2311}),
        "per_image": scores,
    }


def generate(config, limit=None, batch_size=None, adapter=None, base_model=False):
    import random
    import torch
    from PIL import Image, ImageOps
    from .model import load_model, load_processor, eos_token_ids

    assets = load_assets(config)
    rows = assets["evaluation"]
    settings = config.get("evaluation", {})
    maximum = int(settings.get("max_new_tokens", 4096))
    batch_size = int(batch_size or settings.get("batch_size", 4))
    if batch_size < 1 or maximum < 1 or (limit is not None and not 1 <= limit <= len(rows)):
        raise ValueError("Batch size/token limit must be positive and image limit within the official test set")
    selected = rows[:limit] if limit else rows
    seed = int(config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = resolve(config, config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = resolve(config, settings.get("predictions_file", str(output / "predictions.jsonl")))
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    chosen_adapter = None if base_model else (adapter or config.get("adapter_path"))
    identity = {"model_path": config["model_path"], "adapter_path": chosen_adapter,
                "seed": seed, "do_sample": False, "num_beams": 1, "max_new_tokens": maximum,
                "min_pixels": int(config.get("min_pixels", 50176)), "max_pixels": int(config.get("max_pixels", 262144)),
                "dtype": config.get("dtype", "bfloat16"), "attention": config.get("attention", "sdpa"),
                "prompt": assets["prompt"], "candidate_count": 0,
                "evaluation_ids": [r["image_id"] for r in rows]}
    # A changed adapter in the same directory is a different run even if its name stays fixed.
    if chosen_adapter:
        adapter_folder = resolve(config, chosen_adapter)
        identity["adapter_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in adapter_folder.iterdir() if p.suffix in (".json", ".safetensors", ".bin")}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    identity_path = output / "run_identity.json"
    if identity_path.exists() and read_json(identity_path).get("fingerprint") != fingerprint:
        raise ValueError("Evaluation directory belongs to a different model/protocol; choose a new output_dir")
    write_json(identity_path, dict(fingerprint=fingerprint, **identity))
    existing = read_jsonl(prediction_path) if prediction_path.exists() else []
    prefix_ids = [r["image_id"] for r in rows[:len(existing)]]
    if [r["image_id"] for r in existing] != prefix_ids or any(r.get("run_fingerprint") != fingerprint for r in existing):
        raise ValueError("Resume requires an ordered, nonduplicated prediction prefix from this exact run")
    if len(existing) > len(selected):
        raise ValueError("Existing run exceeds --limit; use a new output directory for a smaller smoke run")
    if len(existing) == len(selected):
        print(json.dumps({"state": "already_complete", "processed": len(existing), "requested": len(selected)}))
        return prediction_path
    model, processor = load_model(config, chosen_adapter, trainable=False), load_processor(config)
    model.eval()
    device = config.get("device", "cuda:0")
    eos = eos_token_ids(model, processor.tokenizer)
    generation = copy.deepcopy(model.generation_config)
    generation.do_sample, generation.num_beams, generation.use_cache = False, 1, True
    generation.temperature = generation.top_p = generation.top_k = None
    generation.max_new_tokens = maximum
    generation.pad_token_id = processor.tokenizer.pad_token_id or eos[0]
    for offset in range(len(existing), len(selected), batch_size):
        batch_rows = selected[offset:offset + batch_size]
        images = []
        try:
            for row in batch_rows:
                with Image.open(row["image_path"]) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB"))
            chats = [processor.apply_chat_template([
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": assets["prompt"]}]}
            ], tokenize=False, add_generation_prompt=True) for _ in batch_rows]
            inputs = processor(text=chats, images=images, padding=True, truncation=False, return_tensors="pt").to(device)
        finally:
            for image in images:
                image.close()
        width = inputs["input_ids"].shape[1]
        text_config = model.config.text_config
        if width + maximum > text_config.max_position_embeddings:
            raise ValueError("Image/prompt plus output exceeds context length; input truncation is disabled")
        started = time.monotonic()
        with torch.inference_mode():
            tokens = model.generate(**inputs, generation_config=generation)[:, width:].cpu().tolist()
        batch_records = []
        for row, tail in zip(batch_rows, tokens):
            end = next((i for i, token in enumerate(tail) if token in eos), None)
            ended = end is not None
            if ended:
                tail = tail[:end + 1]
            batch_records.append({"image_id": row["image_id"], "class_id": row["class_id"], "partition": row["partition"],
                                  "raw_output": processor.tokenizer.decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                                  "generated_token_ids": tail, "truncated": not ended and len(tail) >= maximum,
                                  "run_fingerprint": fingerprint})
        with prediction_path.open("a", encoding="utf-8") as stream:
            for record in batch_records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
        progress = {"state": "generating", "processed": offset + len(batch_records), "requested": len(selected),
                    "full_test_images": len(rows), "batch_seconds": round(time.monotonic() - started, 3)}
        write_json(output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
    write_json(output / "progress.json", {"state": "complete", "processed": len(selected), "full_test": len(selected) == len(rows)})
    return prediction_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Run the same candidate-free student prompt")
    gen.add_argument("--config", required=True)
    gen.add_argument("--limit", type=int, help="Optional test-image limit for an explicit smoke/partial run")
    gen.add_argument("--batch-size", type=int)
    gen.add_argument("--adapter", help="Override configured LoRA directory")
    gen.add_argument("--base-model", action="store_true", help="Evaluate the unadapted backbone without a LoRA")
    score = commands.add_parser("score", help="CPU-compatible offline scoring of saved final answers")
    score.add_argument("--config", required=True)
    score.add_argument("--predictions")
    score.add_argument("--output")
    score.add_argument("--allow-partial", action="store_true")
    score.add_argument("--identity-equivalent", action="store_true", help="Supplementary diagnostic; main metric is strict")
    score.add_argument("--rss-model", help="Optional local google/siglip-base-patch16-256 directory")
    score.add_argument("--rss-device", default="cpu")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "generate":
        print(generate(config, args.limit, args.batch_size, args.adapter, args.base_model))
    else:
        path = resolve(config, args.predictions or config.get("evaluation", {}).get("predictions_file", "outputs/evaluation/predictions.jsonl"))
        report = score_predictions(config, path, args.allow_partial, args.identity_equivalent, args.rss_model, args.rss_device)
        output = resolve(config, args.output) if args.output else path.with_name("metrics_identity.json" if args.identity_equivalent else "metrics.json")
        write_json(output, report)
        print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
