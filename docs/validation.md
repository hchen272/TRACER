# Packaging validation

Validated on 2026-12-08. These are execution and parity checks for this portable repository, separate from the original full-scale training experiment.

## Data and scoring

- Packaged asset hashes, disjoint 120/80 class partition, 480 support images, 240 bags and 240 teacher trajectories passed validation.
- All 6,274 required local image paths (480 training + 5,794 test) were checked against the official CUB metadata. Available support-image SHA-256 values matched.
- All 240 teacher records were processed with the real Qwen tokenizer/image processor. Reviewed masks, native assistant boundaries and EOS supervision passed. The longest resulting input was 1,883 tokens, within the 4,096-token SFT budget.
- The portable scorer rescored all 5,794 saved final-BPL predictions. Leaf, HCA, HCA(L), eligible denominators and seven-rank counts matched the original summary exactly. Seen Leaf/HCA/HCA(L) were 58.65633075/46.91572546/80.43694141%; unseen values were 45.04543488/34.80929417/76.86350436%.

Saved historical predictions are used only for this parity check and are not bundled in the repository. The validation does not regenerate their model outputs.

## Tests

```bash
python -m pytest
python -m tracer.validate --config configs/bpl.yaml
python -m tracer.train_sft --config configs/sft.yaml --prepare-only
```

The tests cover exact balanced exposure, character-to-token masks, causal CE and optimizer updates, shared LOO credit, the fixed policy denominator, all four differentiable fork scores, live negative-image gradients, contextual prefix selection, joint gradient accumulation, terminal-answer parsing, metric populations, partial-test labeling and rejection of training images in test scoring.

Two small randomly initialized Qwen2.5-VL architectures exercise the actual Transformers/PEFT APIs without downloading weights. They verify language-only LoRA, selected causal log-probabilities, a real multimodal forward/backward update, frozen visual parameters, adapter save/reload, and greedy generation. These small-model checks establish code execution, not recognition accuracy.

The complete test suite passed: **22 tests**. A clean Python 3.10.19 environment installed every pinned dependency successfully, `pip check` found no broken requirements, and all tests passed with PyTorch 2.8.0+cpu, Transformers 4.57.6, PEFT 0.17.1 and Accelerate 1.10.1.

An additional local CUDA smoke check used a tiny random Qwen architecture with the real tokenizer, CUB images and teacher targets: one SFT optimizer update, adapter export, full BPL data/parent preparation, one-image greedy generation and offline scoring completed. This execution used PyTorch 2.9.1+cu128 in a separate environment; no public backbone or project-trained weights were used in that smoke check.

## Environment and scope

The original full experiment used Python 3.11.15, PyTorch 2.8.0+cu128, Transformers 4.57.6 and PEFT 0.17.1. `requirements.txt` pins the direct training/evaluation dependencies. CUDA training uses the wheel installation described in the README.

Full 3B SFT/BPL training was not rerun during packaging. The local 8 GB GPU cannot hold the final dual-model BPL setup; the recorded full run used a 48 GB GPU. No private weights were uploaded, no remote training was launched, and no GitHub push was performed.
