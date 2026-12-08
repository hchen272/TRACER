"""Shared Qwen2.5-VL loading and causal teacher-forced scoring.

Model downloads are an explicit separate step; loading never contacts a server.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .common import resolve


def require_cuda():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a BF16-capable CUDA GPU. Run CPU validation with tracer.validate instead.")


def _device(config):
    return config.get("device", "cuda:0")


def load_processor(config):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        str(resolve(config, config["model_path"])), local_files_only=True,
        min_pixels=config.get("min_pixels", 50176),
        max_pixels=config.get("max_pixels", 262144),
    )
    processor.tokenizer.padding_side = "left"
    return processor


def enable_training(model, dropout=None):
    import torch
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    if dropout is not None:
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = float(dropout)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def load_model(config, adapter=None, trainable=False):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(config.get("dtype", "bfloat16"))
    if dtype is None:
        raise ValueError("Supported dtypes: bfloat16, float32")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(resolve(config, config["model_path"])), local_files_only=True,
        dtype=dtype, attn_implementation=config.get("attention", "sdpa"),
        device_map={"": _device(config)},
    )
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, str(resolve(config, adapter)), is_trainable=trainable, local_files_only=True,
            torch_device=_device(config), device_map={"": _device(config)},
        )
    elif trainable:
        raise ValueError("Trainable loading requires a parent adapter. For fresh SFT use new_lora_model.")
    if trainable:
        enable_training(model, dropout=0.0)
    else:
        model.requires_grad_(False)
    return model.eval()


def new_lora_model(config):
    from peft import LoraConfig, TaskType, get_peft_model
    model = load_model(config)
    # Explicit full module names avoid adapting the visual Transformer.
    targets = [name for name, _ in model.named_modules()
               if "language_model" in name and name.rsplit(".", 1)[-1]
               in {"q_proj", "k_proj", "v_proj", "o_proj"}]
    if not targets:
        raise RuntimeError("No language-attention projections found in the backbone")
    settings = config.get("sft", {})
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=int(settings.get("lora_rank", 16)),
        lora_alpha=int(settings.get("lora_alpha", 32)),
        lora_dropout=float(settings.get("lora_dropout", 0.05)),
        target_modules=targets, bias="none",
    ))
    enable_training(model)
    trainable_parameters(model)
    return model


def trainable_parameters(model):
    parameters = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not parameters or any(".lora_" not in name or "language_model" not in name or "visual" in name
                             for name, _ in parameters):
        raise RuntimeError("Only language-attention LoRA parameters may be trainable")
    return parameters


def parameter_digest(parameters):
    import torch
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def image_inputs(processor, path, prompt, device="cuda:0"):
    from PIL import Image, ImageOps
    chat = processor.apply_chat_template([
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    ], tokenize=False, add_generation_prompt=True)
    with Image.open(Path(path)) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        try:
            return processor(text=[chat], images=[image], padding=False, truncation=False,
                             return_tensors="pt").to(device)
        finally:
            image.close()


def joined_inputs(inputs, tail):
    import torch
    full = dict(inputs)
    full["input_ids"] = torch.cat([inputs["input_ids"], tail[None]], dim=1)
    full["attention_mask"] = torch.ones_like(full["input_ids"])
    return full


def logprobs(model, inputs, tail, temperature=0.8):
    """Log p of each original continuation token; its preceding position predicts it."""
    logits = model(**joined_inputs(inputs, tail), use_cache=False,
                   logits_to_keep=len(tail) + 1).logits[0, :-1, :].float() / temperature
    if len(logits) != len(tail):
        raise RuntimeError("Continuation log-probability boundary mismatch")
    return logits.log_softmax(-1).gather(1, tail[:, None]).squeeze(1)


def selected_logprobs(model, inputs, tail, indices, temperature=0.8):
    """Read selected causal positions, avoiding full-vocabulary logits for other tokens."""
    import torch
    positions = torch.tensor(indices, device=tail.device, dtype=torch.long)
    if not len(positions) or int(positions.min()) < 0 or int(positions.max()) >= len(tail):
        raise ValueError("Invalid label-token indices")
    absolute = inputs["input_ids"].shape[1] + positions - 1
    logits = model(**joined_inputs(inputs, tail), use_cache=False,
                   logits_to_keep=absolute).logits[0].float() / temperature
    if len(logits) != len(positions):
        raise RuntimeError("Selected causal-position boundary mismatch")
    return logits.log_softmax(-1).gather(1, tail[positions, None]).squeeze(1)


def eos_token_ids(model, tokenizer):
    values = model.generation_config.eos_token_id
    values = list(values) if isinstance(values, (tuple, list)) else [values]
    values.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    return sorted({value for value in values if isinstance(value, int) and value >= 0})
