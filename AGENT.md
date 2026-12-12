# TRACER Agent Handoff

Last reviewed: **2026-12-12 (Asia/Shanghai)**. This file describes the final paper's public reproduction pipeline. Paths below are relative to the repository root. The original laboratory dashboard and server orchestration are separate from this repository.

## 1. Start here

Read these files before changing the implementation:

1. [README.md](README.md): installation, model downloads and the complete command sequence.
2. [docs/method.md](docs/method.md): the implemented objectives and contextual fallback.
3. [docs/data.md](docs/data.md): frozen data, teacher targets and annotation provenance.
4. [docs/evaluation.md](docs/evaluation.md): generation, parsing and metric populations.
5. [docs/running.md](docs/running.md): checkpoints, smoke checks and supported RL ablations.
6. [docs/validation.md](docs/validation.md): packaging validation and its execution scope.

The user-provided paper and subsequent explicit user instructions determine the intended method. Frozen manifests, run identities and active code determine what was actually executed. Preserve both when documenting a discrepancy; do not silently reinterpret an old experiment as the final method.

## 2. Final method identity

- Title: **TRACER: Learning Taxonomic Reasoning for Candidate-Free Species Recognition**.
- Expansion: **Taxonomic Reasoning with Ancestry Checking and Evidence-guided Recognition**.
- Core training: **structured CoT SFT -> Branch-Aware Policy Learning (BPL)**.
- Review-and-Revision Learning (RRL) is an exploratory continuation in the paper, outside this repository's core training sequence.
- Input: one image and the student prompt; no candidate species, true ancestor path or inference-time retrieval.
- Output: structured reasoning followed by one seven-rank answer JSON. The main HCA metric scores order/family/genus/species, not all seven ranks.
- Backbone: `Qwen/Qwen2.5-VL-3B-Instruct`; train only language-attention Q/K/V/O LoRA. Freeze visual encoder, merger and base weights.
- The default trained adapter is the BPL result. Do not substitute an exploratory RRL, independent-JSON-supervision, divergence-loss, or actual-token-normalized BPL checkpoint.

## 3. Frozen recipe

| Setting | Final value |
| --- | --- |
| Class split | 120 seen / 80 unseen CUB species |
| SFT data | 240 trajectories on 120 images; 192 keep, 36 ancestor-repair, 12 species-repair |
| SFT optimizer | AdamW, LR `1e-4`, 10 epochs / 300 updates, effective batch 8, microbatch 2, 3% warmup and cosine decay |
| LoRA | rank 16, alpha 32, SFT dropout 0.05; 7,372,800 trainable parameters |
| BPL data | 480 seen-class training images, four per species; 240 fixed four-role bags |
| BPL sampling | anchor 4 + positive 4 = 8 responses per bag; 1,920 total responses |
| BPL optimizer | AdamW, LR `5e-6`, weight decay 0, 240 updates |
| Loss coefficients | reference KL `0.02`, fork `0.1`, path `0.1` |
| Fork margin / PPO clip | `0.2` / `0.2` |
| Policy/reference normalization | fixed denominator **8192**, not realized response length |
| Temperatures | native-context / policy / reference `0.8`; short-rank fallback / path CE `1.0` |
| Gradient handling | sum component gradients, global norm clip 1, one update per bag; no per-auxiliary caps |
| Images / output ceiling | native aspect ratio, area `[50176, 262144]`, at most 4096 generated tokens |
| Evaluation | seed 42, greedy decoding; 5794 test images, 5734 eligible four-rank references |

The visual-negative strata probabilities are **genus/family/order = 0.5/0.3/0.2**. They are distinct from normalized per-bag negative relation weights. The frozen manifest contains 480 negative slots and 476 distinct active relations after deduplication. All four bag roles are used; negative images do not generate answers.

## 4. Paper equations -> active code

Equation numbers below refer to the final paper; source function names are the durable anchors if line numbers change.

| Paper | Implementation |
| --- | --- |
| Main (1), Appendix (15)-(17): two gaps and fork objective | [core/context_fork.py](src/tracer/core/context_fork.py), `bidirectional_value_and_coefficients`; active model-side VJPs in [core/auxiliary.py](src/tracer/core/auxiliary.py), `auxiliary_gradients` |
| Main (2), Appendix (20): complete BPL objective | [train_bpl.py](src/tracer/train_bpl.py), `run`; [core/auxiliary.py](src/tracer/core/auxiliary.py), `geometry` |
| (3): masked SFT cross-entropy | [train_sft.py](src/tracer/train_sft.py), `TeacherCollator`, `per_record_masked_ce`, `balanced_batches`, `run` |
| (4): first taxonomic fork | frozen [bags240.json](assets/bags240.json); [core/policy.py](src/tracer/core/policy.py), `fork_triplets` |
| (5): frozen visual similarity | materialized in the bag manifest; visual features are not recomputed during portable training |
| (6)-(7): terminal reward and behavior cost | [core/rewards.py](src/tracer/core/rewards.py), `StaticBagScorer.score`, `behavior` |
| (8): leave-one-out advantage | [core/reward_state.py](src/tracer/core/reward_state.py), `pair_loo` |
| (9)-(12): ratio, reference KL, PG and RL objective | [core/policy.py](src/tracer/core/policy.py), `policy_reference_terms` |
| (13): A-side selected value score | [core/context_mask.py](src/tracer/core/context_mask.py), `verified_branch_mask`; [model.py](src/tracer/model.py), `selected_logprobs` |
| (14): N-side label in the safe original prefix | [core/context_fork.py](src/tracer/core/context_fork.py), `safe_negative_candidate` |
| (18)-(19): short-rank scoring / known-path CE | [core/action_utils.py](src/tracer/core/action_utils.py), `rank_probe`; [core/auxiliary.py](src/tracer/core/auxiliary.py), nested `short` and the path loop |
| (21)-(27): exploratory RRL | outside this portable core; do not claim `train_bpl.py` implements RRL |
| (28): Leaf / HCA / HCA(L) | [metrics.py](src/tracer/metrics.py), `score_output`, `summarize` |
| (29): RSS | [metrics.py](src/tracer/metrics.py), `add_rss` |
| (30)-(31): soft-HCA / RSS-weighted ancestry | paper diagnostics; not currently exported by the portable scorer |

The exact original-source hashes and rename/extraction mapping are in [core_provenance.json](assets/core_provenance.json). Packaging adapts imports, paths and orchestration; it is not a byte-for-byte copy of every historical script.

## 5. Numerical and gradient semantics

For eight scalar returns, `A_i = R_i - sum(R_j, j != i)/7`. Every response is scored and updated under its **own** image. A shared scalar baseline does not copy another image's response tokens. The same response advantage applies to its valid generated tokens.

The task reward uses identity-equivalent species correctness and complete OFGS correctness, gated by a unique complete seven-key final JSON. The bounded behavior penalty has coefficient `0.1`. Evaluation's primary species metric instead uses strict scientific-name matching. Do not conflate these two policies.

The active policy code computes:

```text
rho   = exp(logp_current - logp_old)
delta = logp_reference - logp_current
L_PG  = -sum(min(rho*A, clip(rho,0.8,1.2)*A)) / 8192
K_ref = sum(rho*(exp(delta)-delta-1)) / 8192
L_BPL = L_PG + 0.02*K_ref + 0.1*L_fork + 0.1*L_path
```

The reference is a frozen copy of the SFT initialization. Old-policy log probabilities are cached before the one bag update; they are not the frozen reference. KL remains in the outcome-RL control.

For an actor response and negative image:

```text
scores  = [own_A, negative_A, negative_N, own_N]
Delta_A = own_A - negative_A
Delta_N = negative_N - own_N
L_fork  = sum_i sum_n omega_n *
          [softplus(0.2-Delta_A) + softplus(0.2-Delta_N)] / (2*8)
```

All four image-conditioned scores carry gradients. Each score pair fixes its context and target tokens while switching the image. A scores retain verified correct taxon-value tokens at the first fork and finer ranks; they exclude shared ancestors, free prose and check text. N scores use the full negative rank label at the original response's first corresponding detection-value boundary. No LCP suffix truncation is used.

The safe prefix is not necessarily the prefix before the first detection globally. Already submitted shared ancestors must be compatible, and no same/finer-rank decision may precede that boundary. Unsafe prefixes or empty correct masks use short-rank fallback. The factor `2` averages two directions; negative weights separately average distinct relations.

Path CE teacher-forces each unique bag image's own known rank label under an independent short-rank prompt. It generates no extra answer and does not feed GT ancestors into later rank prompts. **Full name plus newline** remains supervised. Average over target tokens, known ranks per image and unique images.

`model.logprobs` and `selected_logprobs` obtain next-token logits at the preceding causal position, divide by the applicable temperature, apply `log_softmax`, and gather the fixed target IDs. Selected-position indexing must remain aligned when changing the model wrapper.

Important: `core/context_mask.py` also contains an unused historical `branch_loss` helper that detaches a negative score. It is **not** the final trainer's fork loss. Follow `train_bpl.run -> auxiliary_gradients -> bidirectional_value_and_coefficients`, whose four branches are live. Detached scalar probes in the VJP engine are followed by differentiable recomputation; they do not remove those branches' gradients.

## 6. Data and model locations

| Asset | Path |
| --- | --- |
| User-provided CUB dataset | `data/CUB_200_2011/` |
| Public student backbone download | `models/Qwen2.5-VL-3B-Instruct/` |
| Optional public SigLIP download | `models/siglip-base-patch16-256/` |
| Teacher targets / exact masks | `assets/teacher240.jsonl` |
| Split / support / bags / test manifest | `assets/class_split.json`, `support480.json`, `bags240.json`, `evaluation5794.jsonl` |
| Taxonomy / identity aliases / TRAIN-only overrides | `assets/taxonomy.json`, `aliases.json`, `train_annotations.json` |
| Student prompt / provenance / hashes | `assets/student_prompt.txt`, `provenance.json`, `checksums.json` |
| SFT / BPL exports after local training | `outputs/sft/final_adapter/`, `outputs/bpl/final_adapter/` |

The data, model and output folders initially contain placeholders. Downloaded public weights, CUB photographs, trained adapters and optimizer states are excluded from Git. No trained TRACER adapter is hosted by this repository. Teacher targets are supplied; no teacher API is required. Some teacher hypotheses mention unseen species names, while unseen images are excluded from adaptation. Preserve target text and reviewed mask coordinates together.

## 7. Commands and local progress

From the repository root, after installing the README environment:

```bash
python -m tracer.download_models backbone
python -m tracer.validate --config configs/bpl.yaml --check-images --check-model --check-runtime
python -m tracer.train_sft --config configs/sft.yaml
python -m tracer.train_bpl --config configs/bpl.yaml
python -m tracer.evaluate generate --config configs/evaluation.yaml
python -m tracer.evaluate score --config configs/evaluation.yaml
```

Optional RSS: download `rss`, then pass `--rss-model models/siglip-base-patch16-256` to `evaluate score`. Separate output directories are required for different models or protocols. SFT and BPL accept `--resume`. Reduced-budget checks use `smoke_adapter` and are not the published model.

The portable pipeline has console and JSON progress, not the original laboratory HTTP dashboard:

| Stage | Local records |
| --- | --- |
| SFT | `outputs/sft/prepared.json`, `runtime.json`, `metrics.jsonl`, `checkpoint.pt`, `summary.json` |
| BPL | `outputs/bpl/run_identity.json`, `runtime.json`, `training_history.jsonl`, `checkpoints/latest.pt`, `rollouts/update_*.json`, `summary.json` |
| Evaluation | `outputs/evaluation/run_identity.json`, `progress.json`, `predictions.jsonl`, `metrics.json` |
| Identity-equivalent diagnostic | `metrics_identity.json`; this is not the main strict metric |

BPL `mean_reward` is a TRAIN reward. `native_context_count` and `fallback_context_count` count response-negative comparisons, not images or test accuracy. `fork_grad_norm` and `path_grad_norm` already reflect their coefficients; `main_grad_norm` includes reference regularization. Read these alongside the loss and gradient-combination code.

## 8. Evaluation contract and reference result

All 5794 test images are used for strict Leaf ACC: 3483 seen, 2311 unseen. Four-rank eligibility is 5734: 3453 seen, 2281 unseen. With `E` eligibility, `L` leaf correctness and `U` correctness of the emitted O/F/G values:

```text
Leaf ACC = sum(L) / N
HCA      = sum(E*L*U) / sum(E)
HCA(L)   = sum(E*L*U) / sum(E*L)
```

Do not obtain ancestors from a predicted-species lookup. HCA(L) is not generally HCA divided by the all-image Leaf ACC. Missing/ambiguous final answers fail the corresponding content checks. Partial prediction files require explicit `--allow-partial`; never label them full-test results.

Final BPL reference percentages (Leaf / HCA / HCA(L) / RSS):

- Seen: **58.66 / 46.92 / 80.44 / 72.89**.
- Unseen: **45.05 / 34.81 / 76.86 / 67.23**.

RSS uses unchanged final species strings, frozen scientific references, superclass `bird`, FP32 normalized SigLIP text features and a 64-token limit. Do not silently replace scientific references with English names or identity aliases.

## 9. Validation and change discipline

```bash
python -m tracer.validate --config configs/bpl.yaml
python -m pytest
```

The packaging checks recorded in `docs/validation.md` include 22 tests, all 240 real-processor teacher records, a tiny-model execution check and exact strict-scoring parity on 5794 historical BPL outputs. They do not represent a fresh full 3B training run. The latest local handoff review checked this code/data mapping without starting training or contacting research servers.

Preserve relative paths, frozen assets, the main scoring policy and the published default recipe. Do not edit targets, taxonomy masks or manifests merely to improve a score. Record any deliberate experiment in a new config/output directory. Do not push, publish adapters, upload weights, launch costly training or resume historical jobs without an explicit user request.
