# Evaluation pipeline

`python -m tracer.evaluate generate` writes raw student outputs; `score` reads those outputs without loading a VLM. No image, label list, or ancestor path is added to the prompt beyond the image and the requested ranks. All normal model loading is local-only.

## Generation

```bash
python -m tracer.evaluate generate --config configs/evaluation.yaml
```

The default uses the BPL adapter at `outputs/bpl/final_adapter`. For the SFT checkpoint, use a copy of the evaluation config with a separate `output_dir` and `predictions_file`, then pass `--adapter outputs/sft/final_adapter`. `--base-model` evaluates the unadapted backbone with the same CoT prompt. The paper's official *direct-answer* baseline uses a different direct-answer prompt and is not this CoT-prompted `--base-model` command.

Generation is greedy, seed42, with at most 4,096 new tokens and no input truncation. Images keep their aspect ratio within the `[50,176, 262,144]` pixel-area limits. Change `evaluation.batch_size` or pass `--batch-size` to fit available memory. The loop writes each completed batch, reports progress, and resumes from the same ordered saved prefix when rerun with an unchanged model and protocol. Model/adapter mismatches are rejected.

Each prediction record includes `image_id`, `class_id`, `partition`, `raw_output`, generated token IDs, a truncation flag, and the run fingerprint. The expected final payload is:

```text
<think>...structured reasoning...</think>
<answer>{"kingdom": "...", "phylum": "...", "class": "...",
         "order": "...", "family": "...", "genus": "...", "species": "..."}</answer>
```

The parser requires a unique final answer object and rejects ambiguous duplicate keys. Structural trace compliance is audited separately from final-content accuracy.

## Strict scientific-name metrics

```bash
python -m tracer.evaluate score --config configs/evaluation.yaml
```

The output `metrics.json` contains per-image results and counts/percentages for all, seen and unseen examples. Full-test scoring requires exactly 5,794 unique known image IDs. An incomplete run needs explicit `--allow-partial`; the report then identifies the missing coverage and does not label itself full test.

Leaf ACC accepts exact scientific references after case, whitespace and Unicode normalization; it does not accept a common name merely because it is an equivalent identity. Let `E` be four-rank reference eligibility, `L` strict leaf correctness, and `U` correctness of the emitted order/family/genus:

```text
Leaf ACC = sum(L) / 5794
HCA      = sum(E * L * U) / sum(E)
HCA(L)   = sum(E * L * U) / sum(E * L)
```

The same equations apply within each partition. Four-rank eligibility is 5,734 overall, 3,453 seen and 2,281 unseen. Ancestor labels are compared against frozen references from the final answer fields; the scorer never replaces them with the ancestors of the predicted species. Seven-rank exact-path and parse statistics are supplementary report fields.

## RSS and identity-equivalent diagnostics

```bash
python -m tracer.evaluate score --config configs/evaluation.yaml --rss-model models/siglip-base-patch16-256
python -m tracer.evaluate score --config configs/evaluation.yaml --identity-equivalent
```

RSS embeds the unchanged generated species string and accepted scientific references with `google/siglip-base-patch16-256`, using FP32 normalized text features and a 64-token limit. For reference `g`, prediction `p`, and superclass `b = bird`:

```text
r(p,g) = clip((cos(p,g) - cos(b,g)) / (1 - cos(b,g)), 0, 1)
```

The score is the maximum over the class's frozen scientific references. Missing or invalid species values score zero; RSS is the image-level mean, reported as a percentage. It is not recomputed with English labels for the main results. `--rss-device cuda:0` can accelerate this text-only step.

Identity-equivalent scoring separately recognizes declared common/scientific names, verified synonyms and supported genus abbreviations. It can diagnose name realization, especially for the official CoT model. It continues to score the model's emitted ancestors and does not replace the strict primary metric. Its report is saved as `metrics_identity.json` by default.
