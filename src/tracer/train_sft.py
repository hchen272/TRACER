"""Structured teacher-trajectory SFT with assistant-only, reviewed span masks.

The published initialization uses 240 trajectories, 120 images, ten epochs,
and a mean of eight per-record token-mean cross-entropies per optimizer step.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

from .common import load_config, resolve, write_json


def canonical_spans(spans, length):
    """Merge reviewed half-open Unicode-character mask intervals."""
    if not isinstance(spans, list):
        raise ValueError("masked_char_spans must be an explicit list")
    normalized = []
    for span in spans:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or any(type(v) is not int for v in span)):
            raise ValueError("Mask endpoints must be two integers")
        start, end = span
        if not 0 <= start < end <= length:
            raise ValueError("Mask interval lies outside assistant target")
        normalized.append((start, end))
    merged = []
    for start, end in sorted(normalized):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def token_mask_from_offsets(offsets, spans, length):
    """Mask any token that overlaps a reviewed context-only character span."""
    intervals = canonical_spans(spans, length)
    masked = []
    for start, end in offsets:
        if not 0 <= start < end <= length:
            raise ValueError("Tokenizer returned invalid target character offsets")
        masked.append(any(start < b and end > a for a, b in intervals))
    return masked


def balanced_batches(rows, epoch, seed=42):
    """Exact original 30-batch schedule: repair in each, no repeated image."""
    modes = ("keep", "ancestor_repair", "species_repair")
    patterns = ((6, 1, 1), (6, 2, 0), (6, 2, 0), (7, 0, 1), (7, 1, 0)) * 6
    expected = Counter(dict(zip(modes, (192, 36, 12))))
    if Counter(r["revision_mode"] for r in rows) != expected:
        raise ValueError("SFT requires the reviewed 192/36/12 trajectory mixture")
    for attempt in range(500):
        rng = random.Random(seed + epoch * 100003 + attempt * 1009)
        pools = {m: [i for i, r in enumerate(rows) if r["revision_mode"] == m] for m in modes}
        for pool in pools.values():
            rng.shuffle(pool)
        result, failed = [], False
        for counts in patterns:
            used, batch = set(), []
            for mode, wanted in reversed(tuple(zip(modes, counts))):
                for _ in range(wanted):
                    j = next((j for j, i in enumerate(pools[mode]) if rows[i]["image_id"] not in used), None)
                    if j is None:
                        failed = True
                        break
                    i = pools[mode].pop(j)
                    batch.append(i)
                    used.add(rows[i]["image_id"])
                if failed:
                    break
            if failed:
                break
            rng.shuffle(batch)
            result.append(batch)
        if not failed and not any(pools.values()):
            return result
    raise ValueError("Could not create balanced, distinct-image SFT batches")


def per_record_masked_ce(logits, labels):
    """Next-token CE per record; prompt, image, padding and masked spans ignored."""
    import torch
    import torch.nn.functional as F

    result = []
    for i in range(len(labels)):
        target = labels[i, 1:]
        active = target != -100
        if not bool(active.any()):
            raise ValueError("No supervised next-token labels in a record")
        result.append(F.cross_entropy(logits[i, :-1][active].float(), target[active], reduction="mean"))
    return torch.stack(result)


class TeacherCollator:
    """Use native multimodal chat boundaries, then apply teacher character masks."""

    def __init__(self, processor, prompt, context_limit=4096):
        self.processor = processor
        self.prompt = prompt
        self.context_limit = int(context_limit)
        self.processor.tokenizer.padding_side = "right"
        self.end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.last_receipt = []

    def __call__(self, rows):
        import torch
        from PIL import Image, ImageOps

        images, prefixes, complete = [], [], []
        try:
            for row in rows:
                image_path = Path(row["image_path"])
                if row.get("image_sha256") and hashlib.sha256(image_path.read_bytes()).hexdigest() != row["image_sha256"]:
                    raise ValueError("Teacher image hash differs: " + str(row["image_id"]))
                with Image.open(image_path) as source:
                    images.append(ImageOps.exif_transpose(source).convert("RGB"))
                user = {"role": "user", "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": self.prompt},
                ]}
                assistant = {"role": "assistant", "content": row["assistant_target"]}
                prefix = self.processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
                full = self.processor.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
                if not full.startswith(prefix) or str(image_path) in prefix:
                    raise ValueError("Native assistant boundary or image path isolation failed")
                prefixes.append(prefix)
                complete.append(full)
            batch = self.processor(text=complete, images=images, padding=True, truncation=False, return_tensors="pt")
            prefix_batch = self.processor(text=prefixes, images=images, padding=True, truncation=False, return_tensors="pt")
        finally:
            for image in images:
                image.close()
        if not torch.equal(batch["image_grid_thw"], prefix_batch["image_grid_thw"]):
            raise ValueError("Visual grid changed across assistant boundary")
        labels = torch.full_like(batch["input_ids"], -100)
        self.last_receipt = []
        for i, row in enumerate(rows):
            start = int(prefix_batch["attention_mask"][i].sum())
            full_len = int(batch["attention_mask"][i].sum())
            if full_len > self.context_limit:
                raise ValueError("SFT example exceeds context budget; do not silently truncate teacher targets")
            if not torch.equal(batch["input_ids"][i, :start], prefix_batch["input_ids"][i, :start]):
                raise ValueError("Prefix token IDs changed at assistant boundary")
            target = row["assistant_target"]
            encoded = self.processor.tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            if batch["input_ids"][i, start:start + len(ids)].tolist() != ids:
                raise ValueError("Standalone target offsets do not match native assistant token IDs")
            eos_position = start + len(ids)
            if eos_position >= full_len or int(batch["input_ids"][i, eos_position]) != self.end_id:
                raise ValueError("Expected one assistant end token immediately after target")
            labels[i, start:eos_position + 1] = batch["input_ids"][i, start:eos_position + 1]
            masked = token_mask_from_offsets(encoded["offset_mapping"], row["masked_char_spans"], len(target))
            for j, bad in enumerate(masked):
                if bad:
                    labels[i, start + j] = -100
            self.last_receipt.append({"image_id": row["image_id"], "prompt_tokens": start,
                                      "supervised_tokens": len(ids) + 1 - sum(masked),
                                      "masked_assistant_tokens": sum(masked), "eos_supervised": True})
        if bool((labels[batch["attention_mask"] == 0] != -100).any()):
            raise ValueError("Padding must not receive SFT loss")
        batch["labels"] = labels
        return batch


def lr_at(step, total_steps, base, warmup_ratio=0.03):
    warmup = math.ceil(warmup_ratio * total_steps)
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))


def prepare(config):
    from .data import load_assets, validate

    validate(config)
    assets = load_assets(config)
    rows = assets["teacher"]
    cfg = config.get("sft", {})
    if int(cfg.get("batch_size", 8)) != 8:
        raise ValueError("The published balanced SFT batch size is 8")
    epochs = int(cfg.get("epochs", 10))
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    plans = [balanced_batches(rows, epoch, int(config.get("seed", 42))) for epoch in range(epochs)]
    for row in rows:
        canonical_spans(row["masked_char_spans"], len(row["assistant_target"]))
    return assets, plans


def run(config, prepare_only=False, max_updates=None, resume=False):
    assets, plans = prepare(config)
    cfg = config.get("sft", {})
    out = resolve(config, config.get("output_dir", "outputs/sft"))
    out.mkdir(parents=True, exist_ok=True)
    full_steps = sum(len(p) for p in plans)
    steps = min(full_steps, max_updates) if max_updates is not None else full_steps
    if steps <= 0:
        raise ValueError("max_updates must be positive")
    receipt = {"state": "prepared", "records": len(assets["teacher"]),
               "images": len({r["image_id"] for r in assets["teacher"]}),
               "planned_updates": full_steps, "requested_updates": steps,
               "effective_batch_size": 8, "smoke_run": steps < full_steps,
               "model_weights_loaded": False}
    write_json(out / "prepared.json", receipt)
    if prepare_only:
        return receipt

    import numpy as np
    import torch
    import transformers
    import peft
    from transformers import set_seed
    from .model import (load_processor, new_lora_model, parameter_digest,
                        require_cuda, trainable_parameters)

    require_cuda()
    set_seed(int(config.get("seed", 42)))
    processor = load_processor(config)
    collator = TeacherCollator(processor, assets["prompt"], int(cfg.get("context_limit", 4096)))
    model = new_lora_model(config)
    params = trainable_parameters(model)
    named = list(params) if isinstance(params[0], tuple) else [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt_params = [p for _, p in named]
    visual = [(n, p) for n, p in model.named_parameters() if "visual" in n]
    if not visual or any(p.requires_grad for _, p in visual):
        raise RuntimeError("SFT must freeze visual encoder and merger")
    visual_before = parameter_digest(visual)
    optimizer = torch.optim.AdamW(opt_params, lr=float(cfg.get("learning_rate", 1e-4)), weight_decay=0.0, foreach=False)
    # Path relocation must not change a recipe fingerprint; teacher text and
    # review masks, prompt, optimizer settings and batch plan must match.
    recipe = {"sft": cfg, "seed": int(config.get("seed", 42)), "prompt": assets["prompt"],
              "teacher": [{k: v for k, v in row.items() if k != "image_path"} for row in assets["teacher"]],
              "batch_plan": plans}
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    checkpoint = out / "checkpoint.pt"
    start = 0
    if checkpoint.exists():
        if not resume:
            raise ValueError("Output already has a checkpoint; use --resume or a new output directory")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (saved["parameter_names"] != [n for n, _ in named] or saved["planned_updates"] != full_steps
                or saved.get("recipe_sha256") != recipe_sha):
            raise ValueError("Checkpoint training recipe differs")
        with torch.no_grad():
            for n, p in named:
                p.copy_(saved["trainables"][n])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    write_json(out / "runtime.json", {"torch": torch.__version__, "transformers": transformers.__version__,
                                    "peft": peft.__version__, "trainable_parameters": sum(p.numel() for p in opt_params)})
    micro = int(cfg.get("microbatch_size", 2))
    if not 1 <= micro <= 8 or 8 % micro:
        raise ValueError("microbatch_size must divide 8")
    device = config.get("device", "cuda:0")
    flat_plan = [indices for epoch in plans for indices in epoch]
    every = int(cfg.get("checkpoint_every", 20))
    if every <= 0:
        raise ValueError("checkpoint_every must be positive")
    for step in range(start, steps):
        began = time.monotonic()
        model.train()
        for name, module in model.named_modules():
            if name.endswith("visual"):
                module.eval()
        optimizer.zero_grad(set_to_none=True)
        lr = lr_at(step, full_steps, float(cfg.get("learning_rate", 1e-4)), float(cfg.get("warmup_ratio", 0.03)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        record_losses = []
        indices = flat_plan[step]
        for offset in range(0, 8, micro):
            rows = [assets["teacher"][i] for i in indices[offset:offset + micro]]
            batch = collator(rows)
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            result = model(**inputs, use_cache=False)
            losses = per_record_masked_ce(result.logits, labels)
            loss = losses.sum() / 8
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite SFT loss")
            loss.backward()
            record_losses.extend(losses.detach().cpu().tolist())
            del result, losses, loss, inputs, labels, batch
        grads = [p.grad for p in opt_params if p.grad is not None]
        if (not grads or not all(bool(torch.isfinite(g).all()) for g in grads)
                or not any(bool((g != 0).any()) for g in grads)):
            raise RuntimeError("Missing or nonfinite SFT gradients")
        norm = float(torch.nn.utils.clip_grad_norm_(opt_params, float(cfg.get("max_grad_norm", 1.0)), foreach=False))
        if not math.isfinite(norm):
            raise RuntimeError("Nonfinite SFT gradient norm")
        optimizer.step()
        entry = {"step": step + 1, "train_loss": sum(record_losses) / 8,
                 "learning_rate": lr, "gradient_norm": norm, "seconds": time.monotonic() - began}
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)
        if (step + 1) % every == 0 or step + 1 == steps:
            payload = {"step": step + 1, "planned_updates": full_steps, "recipe_sha256": recipe_sha,
                       "parameter_names": [n for n, _ in named],
                       "trainables": {n: p.detach().cpu().clone() for n, p in named},
                       "optimizer": optimizer.state_dict(), "python_rng": random.getstate(),
                       "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                       "cuda_rng": torch.cuda.get_rng_state_all()}
            temporary = out / "checkpoint.pt.tmp"
            torch.save(payload, temporary)
            temporary.replace(checkpoint)
    if parameter_digest(visual) != visual_before:
        raise RuntimeError("Frozen visual parameters changed")
    adapter = out / ("final_adapter" if steps == full_steps else "smoke_adapter")
    model.save_pretrained(adapter)
    processor.save_pretrained(adapter)
    summary = {"state": "complete", "completed_updates": steps, "planned_updates": full_steps,
               "published_recipe_completed": steps == full_steps, "visual_parameters_unchanged": True,
               "adapter": adapter.relative_to(out).as_posix()}
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--prepare-only", action="store_true", help="Validate data and batching without loading a model")
    parser.add_argument("--max-updates", type=int, help="Cap updates for a GPU smoke test; exports smoke_adapter")
    parser.add_argument("--output-dir", help="Override output directory relative to repository root")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    print(json.dumps(run(config, args.prepare_only, args.max_updates, args.resume), indent=2))


if __name__ == "__main__":
    main()
