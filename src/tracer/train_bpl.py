"""Train contextual bidirectional BPL from a structured-CoT SFT adapter.

The default recipe retains the 240 materialized bags, own-image G4+G4 sampling,
fixed 8192 PG/KL denominator, differentiable contextual fork scores and name+LF
path supervision. Explicit CLI overrides are intended for smoke tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

from .common import load_config, resolve, write_json
from .data import load_assets, validate
from .model import (load_processor, load_model, require_cuda, trainable_parameters,
                    parameter_digest, image_inputs, logprobs, selected_logprobs,
                    eos_token_ids)
from .core.policy import policy_reference_terms, capture_gradients, fork_triplets
from .core.rewards import StaticBagScorer
from .core.reward_state import pair_loo
from .core.reward_guard import install_reward_schema_guard
from .core.auxiliary import auxiliary_gradients, geometry
from .core.sampling import pack_actor_inputs, split_actor_pair_generations


def prepare(config, max_updates=None, max_new_tokens=None):
    validate(config, check_images=True, verify_image_hashes=True)
    assets = load_assets(config)
    bags = assets["bags"]
    settings = {"learning_rate": 5e-6, "beta": 0.02, "lambda_fork": 0.1,
                "lambda_path": 0.1, "margin": 0.2, "max_updates": 240,
                "max_new_tokens": 4096, "checkpoint_interval": 1,
                "temperature": 0.8, "max_grad_norm": 1.0, "fixed_actor_normalizer": 8192}
    settings.update(config.get("bpl", {}))
    if (settings["temperature"], settings["max_grad_norm"], settings["fixed_actor_normalizer"]) != (0.8, 1.0, 8192):
        raise ValueError("This implementation fixes temperature=.8, global clip=1 and actor normalizer=8192")
    if settings["checkpoint_interval"] < 1:
        raise ValueError("checkpoint_interval must be positive")
    if max_updates is not None:
        settings["max_updates"] = max_updates
    if max_new_tokens is not None:
        settings["max_new_tokens"] = max_new_tokens
    if not 1 <= settings["max_updates"] <= len(bags):
        raise ValueError("max_updates must be between one and the number of frozen bags")
    if settings["max_new_tokens"] <= 0:
        raise ValueError("max_new_tokens must be positive")
    if settings["beta"] < 0 or settings["lambda_fork"] < 0 or settings["lambda_path"] < 0:
        raise ValueError("Loss coefficients must be nonnegative")
    parent = resolve(config, config["parent_adapter"])
    if not (parent / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing parent adapter: {parent}. Complete structured SFT first.")
    if not any(parent.glob("adapter_model*.safetensors")):
        raise FileNotFoundError(f"Missing parent adapter weights: {parent}")
    if not (resolve(config, config["model_path"]) / "config.json").is_file():
        raise FileNotFoundError("Download the official backbone before BPL training")
    install_reward_schema_guard()
    scorer = StaticBagScorer(assets["taxonomy"], assets["aliases"], assets["annotations"])
    for bag in bags:
        relations = fork_triplets(bag)
        if not relations or abs(sum(r["weight"] for r in relations) - 1) > 1e-8:
            raise ValueError("Each bag must have normalized distinct negative relations")
        for row in bag["rows"]:
            known = scorer.known_targets(row["class_id"], row["image_id"])
            if {r:v for r,v in row["known_targets"].items() if r in known and v is not None} != known:
                raise ValueError(f"Bag/scorer targets disagree: {row['image_id']}")
    return assets, scorer, settings


def _identity(config, assets, settings):
    # Relative source manifests are sufficient to bind the numerical recipe.
    payload = {"settings": settings, "seed": config.get("seed", 42),
               "model_path": config["model_path"], "parent_adapter": config["parent_adapter"],
               "prompt": assets["prompt"],
               "bags": [{"bag_index": bag["bag_index"],
                         "rows": [{k:v for k,v in row.items() if k != "image_path"}
                                  for row in bag["rows"]],
                         "negative_relations": bag["negative_relations"]}
                        for bag in assets["bags"]]}
    parent = resolve(config, config["parent_adapter"])
    payload["parent_files"] = {path.name:hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(parent.glob("adapter*")) if path.is_file()}
    folder = resolve(config, config.get("assets_dir", "assets"))
    payload["asset_checksums"] = json.loads((folder / "checksums.json").read_text())
    payload["fingerprint"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def run(config, max_updates=None, max_new_tokens=None, prepare_only=False, resume=False):
    assets, scorer, settings = prepare(config, max_updates, max_new_tokens)
    if prepare_only:
        return {"state": "prepared", "updates": settings["max_updates"],
                "rollouts": settings["max_updates"] * 8, "support_images": len(assets["support"]),
                "model_weights_loaded": False}
    import numpy as np
    import torch
    import transformers, peft
    from transformers import GenerationConfig, set_seed
    require_cuda()
    set_seed(config.get("seed", 42))
    torch.set_num_threads(4)
    out = resolve(config, config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    identity = _identity(config, assets, settings)
    identity_path = out / "run_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Output directory contains a different recipe; choose a new output_dir")
    if identity_path.exists() and not resume:
        raise ValueError("Existing run requires --resume or a new output_dir")
    if (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())
        if summary.get("state") == "complete":
            if resume:
                return summary
            raise ValueError("Training is already complete; choose a new output directory")
    write_json(identity_path, identity)
    processor = load_processor(config)
    tokenizer = processor.tokenizer
    policy = load_model(config, config["parent_adapter"], trainable=True)
    reference = load_model(config, config["parent_adapter"], trainable=False)
    # Both policies have zero dropout during BPL, including any base Dropout.
    for model in (policy, reference):
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    parameters = trainable_parameters(policy)
    if sum(p.numel() for _,p in parameters) != 7372800:
        raise RuntimeError("The published 3B/r16 recipe expects 7,372,800 language-LoRA parameters")
    optimizer = torch.optim.AdamW([p for _,p in parameters], lr=settings["learning_rate"], weight_decay=0.)
    eos = eos_token_ids(policy, tokenizer)
    generation = GenerationConfig(do_sample=True, temperature=0.8, top_p=1., top_k=0,
        repetition_penalty=1., num_beams=1, use_cache=True, eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id, bos_token_id=policy.generation_config.bos_token_id)
    checkpoint_root = out / "checkpoints"
    checkpoint_root.mkdir(exist_ok=True)
    checkpoint = checkpoint_root / "latest.pt"
    step = 0
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["fingerprint"] != identity["fingerprint"]:
            raise ValueError("Resume checkpoint recipe differs")
        if set(saved["parameters"]) != {n for n,_ in parameters}:
            raise ValueError("Resume adapter parameter names differ")
        with torch.no_grad():
            for name, value in parameters:
                value.copy_(saved["parameters"][name])
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"]); np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"]); torch.cuda.set_rng_state_all(saved["cuda_rng"])
        step = int(saved["step"])
    elif resume and (out / "training_history.jsonl").exists():
        raise RuntimeError("History exists without a resumable checkpoint; use a new output directory")
    write_json(out / "runtime.json", {"torch":torch.__version__, "transformers":transformers.__version__,
        "peft":peft.__version__, "gpu":torch.cuda.get_device_name(),
        "trainable_parameters":sum(p.numel() for _,p in parameters),
        "fixed_policy_normalizer":8192, "visual_frozen":True, "reference_frozen":True,
        "per_auxiliary_gradient_cap":False, "resume_step":step})
    device = config.get("device", "cuda:0")
    def inputs(row, text):
        return image_inputs(processor, row["image_path"], text, device)
    def save_checkpoint(done):
        state = {"step":done, "fingerprint":identity["fingerprint"],
            "parameters":{n:p.detach().cpu().clone() for n,p in parameters},
            "optimizer":optimizer.state_dict(), "python_rng":random.getstate(),
            "numpy_rng":np.random.get_state(), "torch_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all()}
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary); os.replace(temporary, checkpoint)
    start = time.monotonic()
    for index in range(step, settings["max_updates"]):
        began = time.monotonic()
        bag = assets["bags"][index]
        roles = {row["role"]:row for row in bag["rows"]}
        actors = [roles["anchor"], roles["T_pos"]]
        xs = {row["image_id"]:inputs(row, assets["prompt"]) for row in bag["rows"]}
        packed, _ = pack_actor_inputs([xs[row["image_id"]] for row in actors], tokenizer.pad_token_id)
        policy.eval()
        with torch.no_grad():
            generated = policy.generate(**packed, generation_config=generation,
                max_new_tokens=settings["max_new_tokens"], num_return_sequences=4)
        groups = split_actor_pair_generations(generated, packed, eos)
        records = []; cached = []
        for actor, tails in zip(actors, groups):
            for sample, tail in enumerate(tails):
                raw = tokenizer.decode(tail.tolist(), skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
                reward = scorer.score(raw, actor["class_id"], actor["image_id"])
                record = {"image_id":actor["image_id"], "class_id":actor["class_id"],
                    "role":actor["role"], "sample":sample, "generated_ids":tail.tolist(),
                    "raw_answer":raw, "reward":reward}
                with torch.no_grad():
                    old = logprobs(policy, xs[actor["image_id"]], tail).detach()
                    ref = logprobs(reference, xs[actor["image_id"]], tail).detach()
                record["old_logprobs"] = old.cpu().tolist()
                records.append(record)
                cached.append((xs[actor["image_id"]], tail, old, ref))
        rewards = [r["reward"]["total_reward"] for r in records]
        advantages = pair_loo(rewards)
        policy.train(); policy.zero_grad(set_to_none=True)
        pg_total = kl_total = max_delta = 0.
        for (x, tail, old, ref), advantage in zip(cached, advantages):
            new = logprobs(policy, x, tail)
            credit = torch.full_like(new, advantage)
            loss, pg, kl = policy_reference_terms(new, old, ref, credit, torch, beta=settings["beta"])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite policy loss")
            loss.backward(); pg_total += float(pg.detach()); kl_total += float(kl.detach())
            max_delta = max(max_delta, float((new.detach()-old).abs().max()))
        if max_delta > .02:
            raise RuntimeError("Old/current policy differs before its single bag update")
        main = capture_gradients(parameters, torch)
        policy.zero_grad(set_to_none=True)
        auxiliary = auxiliary_gradients(params=parameters, policy=policy, rows=bag["rows"],
            records=records, relations=fork_triplets(bag), scorer=scorer, tokenizer=tokenizer,
            xs=xs, inputs=inputs, selected_logprobs=selected_logprobs, torch=torch,
            coefficient=settings["lambda_fork"], path_coefficient=settings["lambda_path"],
            margin=settings["margin"])
        diagnostics = geometry(parameters, main, auxiliary["branch_a"], auxiliary["branch_n"],
                               auxiliary["path"], torch)
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for _,p in parameters):
            raise RuntimeError("Nonfinite combined gradient")
        norm = float(torch.nn.utils.clip_grad_norm_([p for _,p in parameters], 1.))
        optimizer.step()
        entry = {"step":index+1, "updates":settings["max_updates"], "rollouts_completed":8*(index+1),
            "mean_reward":sum(rewards)/8, "pg_loss":pg_total, "reference_kl":kl_total,
            "grad_norm_before_global_clip":norm, **auxiliary["metrics"], **diagnostics,
            "seconds":time.monotonic()-began}
        if (index+1) % settings["checkpoint_interval"] == 0 or index+1 == settings["max_updates"]:
            save_checkpoint(index+1)
        history = out / "training_history.jsonl"
        # A resumed optimizer snapshot is authoritative if a previous process died during logging.
        if index == step and resume and history.exists():
            lines = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
            history.write_text("".join(json.dumps(row)+"\n" for row in lines if row["step"] <= step))
        with history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry)+"\n")
        if settings.get("save_rollouts", True):
            write_json(out / "rollouts" / f"update_{index+1:04d}.json", {"records":records,
                        "advantages":advantages, "fork_receipt":auxiliary["receipt"]})
        print(json.dumps(entry), flush=True)
        del main, auxiliary, xs, cached, records, generated, packed, groups
    published_budget = settings["max_updates"] == 240 and settings["max_new_tokens"] == 4096
    adapter_name = "final_adapter" if published_budget else "smoke_adapter"
    final = out / adapter_name
    policy.save_pretrained(final); processor.save_pretrained(final)
    summary = {"state":"complete", "updates":settings["max_updates"], "adapter":adapter_name,
        "seconds":time.monotonic()-start, "published_budget":published_budget}
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/bpl.yaml")
    parser.add_argument("--max-updates", type=int, help="Override the frozen update budget for a smoke test")
    parser.add_argument("--max-new-tokens", type=int, help="Short smoke-test generation ceiling")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Restore local optimizer and RNG state")
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config), args.max_updates, args.max_new_tokens,
                         args.prepare_only, args.resume)), flush=True)


if __name__ == "__main__":
    main()
