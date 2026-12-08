# TRACER

**Learning Taxonomic Reasoning for Candidate-Free Species Recognition**  
Hongliang Chen · HKUST (Guangzhou) · Course project, 2026

TRACER combines structured chain-of-thought supervised fine-tuning (SFT) with Branch-Aware Policy Learning (BPL). Given one image, it generates a species name and seven-rank taxonomic path without candidate names or inference-time retrieval. TRACER stands for **Taxonomic Reasoning with Ancestry Checking and Evidence-guided Recognition**.

This repository provides the training and evaluation pipeline, reviewed teacher trajectories, frozen data manifests, and taxonomy references. **Trained TRACER weights are not released here or on Hugging Face.** Train SFT first, then initialize BPL from that adapter. The backbone is downloaded separately. Built with Qwen.

## 1. Environment

Use Linux, Python **3.11**, and a BF16-capable NVIDIA GPU for full training. The recorded experiment used PyTorch **2.8.0+cu128**, Transformers **4.57.6**, PEFT **0.17.1**, and a **48 GB GPU**. BPL loads a trainable policy and a frozen SFT reference; allow approximately **32–44 GB VRAM** for the native recipe. A laptop GPU is suitable for small engineering checks, not the full published run.

Run commands from this repository's root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The CUDA wheel requires a compatible NVIDIA driver; a separately installed CUDA toolkit is not needed for these wheels. SDPA attention is used; FlashAttention, DeepSpeed, vLLM, and a teacher API are not required. See [PyTorch's wheel instructions](https://pytorch.org/get-started/previous-versions/) and the [Qwen2.5-VL documentation](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl).

For metadata validation and scoring saved predictions without a VLM:

```bash
python -m pip install -e '.[test]'
python -m tracer.validate --config configs/bpl.yaml
python -m pytest
```

Tests that need PyTorch/Transformers are skipped when those optional dependencies are absent.

## 2. Download the public models

| Purpose | Hugging Face model | Default local directory |
| --- | --- | --- |
| Student backbone | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | `models/Qwen2.5-VL-3B-Instruct` |
| Optional RSS scoring | [google/siglip-base-patch16-256](https://huggingface.co/google/siglip-base-patch16-256) | `models/siglip-base-patch16-256` |

```bash
python -m tracer.download_models backbone
python -m tracer.download_models rss  # optional: semantic RSS metric only
```

Each download records the resolved Hub commit in `download_receipt.json`. Use `--revision COMMIT_HASH` to pin a particular revision. Training and evaluation load local files only and never upload anything. Model licenses apply separately: the Qwen 3B checkpoint uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE).

## 3. Prepare CUB-200-2011

Obtain the images and annotations from the [official CUB-200-2011 page](https://www.vision.caltech.edu/datasets/cub_200_2011/). Extract the dataset so that the following structure exists:

```text
data/CUB_200_2011/
  images/
  images.txt
  image_class_labels.txt
  train_test_split.txt
  classes.txt
```

Images are not included in this repository. All checked-in paths are relative; change `data_root` in the YAML files if using another relative location. Paths are resolved from the repository root, even when a command is launched elsewhere.

The frozen assets specify **120 seen and 80 unseen species**. SFT uses **120 images and 240 reviewed trajectories**; BPL uses **480 images, four per seen species**, in **240 precomputed four-role bags**. Evaluation uses all **5,794 official test images** (3,483 seen; 2,311 unseen). Training and test images are disjoint. Unseen refers to adaptation, not unknown pretraining exposure. Some teacher hypotheses mention unseen names; unseen images are excluded from training.

```bash
python -m tracer.validate --config configs/bpl.yaml --check-images --check-model --check-runtime
```

The included bag manifest already freezes image choices, taxonomic forks and negative weights. Reproducing this setup does not require recomputing visual embeddings or calling an external taxonomy service. See [Data and provenance](docs/data.md).

## 4. Train structured CoT SFT

```bash
python -m tracer.train_sft --config configs/sft.yaml --prepare-only
python -m tracer.train_sft --config configs/sft.yaml
```

The output is `outputs/sft/final_adapter`. The default recipe uses ten epochs, 300 optimizer updates, effective batch size eight, learning rate `1e-4`, and language-attention LoRA with rank/alpha/dropout `16/32/0.05`. The vision encoder, visual merger, and base weights stay frozen. Reviewed erroneous prefixes and uncertain taxon values are context-only masked spans.

The released teacher trajectories are the training targets. They were primarily generated with Qwen3.8-Flash and reviewed; a fresh teacher model or API is not needed to reproduce student training. Teacher generation is not presented as a downloadable student checkpoint. Source provenance is retained in [assets/provenance.json](assets/provenance.json).

## 5. Train BPL

```bash
python -m tracer.train_bpl --config configs/bpl.yaml --prepare-only
python -m tracer.train_bpl --config configs/bpl.yaml
```

BPL initializes both policy and frozen reference from `outputs/sft/final_adapter`. Each bag contains an anchor, same-species positive, taxonomic negative, and visual negative. The two positive images generate four responses each. Eight own-image responses share a leave-one-out baseline. Negatives are differentiable teacher-forced rescoring passes, with no negative-image generation.

The objective is `L_PG + 0.02 K_ref + 0.1 L_fork + 0.1 L_path`. The fixed policy/reference denominator is **8,192**, not the realized token count. Contextual bidirectional fork discrimination and independent known-path CE are retained. The output after 240 updates / 1,920 sampled responses is `outputs/bpl/final_adapter`. See [Method and implementation](docs/method.md) for the exact objectives and fallback.

Checkpoint/resume and small-run switches are documented in [Running experiments](docs/running.md). A reduced run is an engineering smoke test and is exported separately from the full-recipe adapter.

## 6. Evaluate

Generation and scoring are separate so that metrics can be recomputed without rerunning the VLM:

```bash
python -m tracer.evaluate generate --config configs/evaluation.yaml
python -m tracer.evaluate score --config configs/evaluation.yaml
```

See `python -m tracer.evaluate --help` and the subcommand help for saved-prediction and optional RSS options. Greedy decoding uses the same candidate-free student prompt, one image, the native `[224^2, 512^2]` pixel-area budget, and a 4,096-token ceiling. Lower `evaluation.batch_size` if needed; increasing it can accelerate inference when memory permits.

Metrics are reported for overall, seen, and unseen groups:

- **Leaf ACC:** strict scientific-name correctness on all test images.
- **HCA:** all emitted order/family/genus/species fields correct on 5,734 reference-eligible images.
- **HCA(L):** ancestral correctness conditioned on a correct leaf within that eligible population.
- **RSS (optional):** SigLIP relative semantic similarity with scientific-name references and superclass `bird`.

Ancestors are scored from the generated fields, never recovered from a predicted species. HCA(L) need not equal HCA divided by Leaf ACC because the reference populations differ. Identity-equivalent name matching is a separate diagnostic. [Evaluation details](docs/evaluation.md) specify parsing and reference policies.

## Reference results

Single-seed results from the course report, not results produced by the repository's smoke tests:

| Method | Seen Leaf | Seen HCA | Unseen Leaf | Unseen HCA | Unseen HCA(L) | Unseen RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official direct answer | 44.56 | 33.39 | 33.58 | 21.53 | 65.12 | 55.68 |
| CoT SFT | 47.09 | 33.77 | 32.76 | 19.07 | 57.92 | 59.03 |
| TRACER (SFT + BPL, 480 images) | 58.66 | 46.92 | **45.05** | **34.81** | **76.86** | **67.23** |

Review-and-Revision Learning (RRL) is an exploratory continuation in the report and is not part of the core reproduction command sequence. The main TRACER result uses SFT + BPL.

## Repository contents

```text
assets/        Frozen manifests, teacher targets, taxonomy, prompt, provenance
configs/       Relative-path SFT, BPL and evaluation configurations
src/tracer/    Data checks, trainers, model loading, generation and scorers
tests/         Metadata, masks, gradients, parser and metric checks
docs/          Detailed method, data, running and evaluation notes
data/          User-provided dataset (ignored by Git)
models/        Downloaded public models (ignored by Git)
outputs/       Local adapters, checkpoints and predictions (ignored by Git)
```

Install in editable mode (`pip install -e .`) so that the code can find the adjacent assets and configs. No server addresses, credentials, private model files, or original workspace paths are required. See [Validation](docs/validation.md) for the checks completed during packaging and [NOTICE](NOTICE) for source/data/model attribution.
