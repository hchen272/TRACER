# Running experiments

All paths in checked-in configs are relative to the repository root. Keep the checkout editable (`pip install -e .`). Use a separate output directory for each changed recipe or checkpoint; trainers save local adapters and optimizer/RNG checkpoints under the configured directory.

## Full pipeline

```bash
python -m tracer.download_models backbone
python -m tracer.validate --config configs/bpl.yaml --check-images --check-model --check-runtime
python -m tracer.train_sft --config configs/sft.yaml
python -m tracer.train_bpl --config configs/bpl.yaml
python -m tracer.evaluate generate --config configs/evaluation.yaml
python -m tracer.evaluate score --config configs/evaluation.yaml
```

SFT must complete before BPL can find its parent adapter. The reference remains a separate frozen copy of this SFT model throughout BPL. No project-specific checkpoint needs to be downloaded. Optional RSS requires the additional public SigLIP download.

## Preparation and smoke checks

```bash
python -m tracer.train_sft --config configs/sft.yaml --prepare-only
python -m tracer.train_bpl --config configs/bpl.yaml --prepare-only
python -m pytest
```

SFT preparation validates the teacher assets and balanced schedule. BPL preparation additionally requires the dataset, downloaded backbone metadata and parent SFT adapter files, but does not load weights into the GPU.

For a short SFT execution, keep the full recipe's schedule and explicitly cap updates:

```bash
python -m tracer.train_sft --config configs/sft.yaml --max-updates 1 --output-dir outputs/sft_smoke
```

A short BPL execution needs a parent SFT adapter. Use a copy of `configs/bpl.yaml` with `output_dir: outputs/bpl_smoke`, then:

```bash
python -m tracer.train_bpl --config configs/bpl_smoke.yaml --max-updates 1 --max-new-tokens 128
```

Reduced runs export `smoke_adapter`; they do not represent the reported model. For evaluation smoke tests, copy the evaluation config with separate output paths and pass `--limit 8`; score with `--allow-partial`. Restore the 4096-token limit for the reported setting.

## Resume

```bash
python -m tracer.train_sft --config configs/sft.yaml --resume
python -m tracer.train_bpl --config configs/bpl.yaml --resume
```

Checkpoints include learned parameters, optimizer state, update index and Python/NumPy/PyTorch RNG state. Resume requires the same recipe and source assets. Load only checkpoints you created or trust: optimizer state uses PyTorch serialization. Evaluation resumes automatically from its completed prediction prefix.

## Component ablations

Copy `configs/bpl.yaml`, keep the same parent adapter, image bags, rollout budget and decoding, and give each copy a separate output directory:

| Variant | `lambda_fork` | `lambda_path` |
| --- | ---: | ---: |
| Outcome RL | 0.0 | 0.0 |
| RL + path | 0.0 | 0.1 |
| RL + contextual fork | 0.1 | 0.0 |
| Full BPL | 0.1 | 0.1 |

Reference KL remains enabled in each of these RL variants. The report's supervised path+fork-only control and exploratory RRL continuation are outside the core command sequence; do not equate either with outcome RL.

## Memory and speed

- Start evaluation with batch size 4; increase it when memory allows.
- SFT microbatch size 2 accumulates to effective batch 8. Reducing `microbatch_size` to 1 changes memory use while retaining the effective batch.
- BPL uses paired actor batching and sequential, memory-conscious scoring/VJPs. It needs both policy and reference resident in memory.
- Keep the image-area and output-token limits unchanged for the reported comparison. Reducing either is a distinct evaluation setting.
- GPU kernels and batch execution can change stochastic sampling across environments. Runtime versions, data hashes and recipe settings are recorded with each run; the course report uses one seed.
