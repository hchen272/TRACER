# Method and implementation

The core reproduction has two stages: structured CoT SFT, then BPL. The name expands to Taxonomic Reasoning with Ancestry Checking and Evidence-guided Recognition. Revision events are part of the learned trace format; a separate RRL continuation is exploratory and is not required for the final BPL model.

## Structured SFT

`train_sft.py` uses the reviewed teacher targets and their character masks. The loss is the mean of eight per-record, supervised-token-mean causal cross-entropies. The native image and user-prompt tokens, padding and reviewed context-only spans are ignored. An assistant end token remains supervised. Ten epochs cover each of the 240 records once per epoch, for 300 optimizer updates.

Trainable parameters are language-attention `q_proj`, `k_proj`, `v_proj`, and `o_proj` LoRA modules (rank 16, alpha 32, dropout 0.05). The published model has 7,372,800 trainable parameters. The visual encoder, merger and base weights remain frozen.

## Four-role BPL bags

Each fixed bag contains anchor `a`, same-species positive `p`, taxonomically near negative `n_T`, and visually similar cross-branch negative `n_V`. Each support image is an actor once in the ordered 240-bag schedule. Frozen visual features come from mean-pooled, L2-normalized Qwen post-merger tokens. Half the classes use visually farthest same-class positive matchings; the remainder use ordinary matchings.

Taxonomic negatives prioritize the closest verified fork. Visual negative sampling uses genus/family/order fork strata with weights **0.5/0.3/0.2**. These are sampling probabilities, not per-rank loss weights. Negative relations are deduplicated and their weights normalized within a bag. The supplied manifest already materializes these decisions; the training loop does not resample donors or update the frozen visual representation.

## Policy learning and reference KL

The anchor and positive generate four responses each. All eight scalar returns share a leave-one-out baseline:

```text
A_i = R_i - sum(R_j for j != i) / 7
R_i = correct_species + correct_complete_OFGS - 0.1 * bounded_behavior_cost
```

Species reward uses the frozen identity-equivalent resolver. Complete-path reward requires the generated order/family/genus/species fields to be correct. The behavior cost covers protocol failure and repetition. Reward computation is detached. Each response updates only its own image-conditioned policy, with its scalar advantage applied to every valid generated token, including EOS.

The actor is the current policy at the start of the bag; old-policy log probabilities are cached before any update. The reference is the frozen SFT model. With `rho = exp(logp_current - logp_old)` and `delta = logp_reference - logp_current`:

```text
L_PG = -sum(min(rho * A, clip(rho, 0.8, 1.2) * A)) / 8192
K_ref = sum(rho * (exp(delta) - delta - 1)) / 8192
L_RL = L_PG + 0.02 * K_ref
```

The denominator is the fixed `8 * 1024` normalization from the reported experiment, not actual response length. Sampling and policy/reference scoring use temperature 0.8. No policy update occurs between actor responses in a bag.

## Contextual bidirectional fork discrimination

Let `r` be the first divergent known rank for an actor/negative pair in coarse-to-fine order. The A score averages log probabilities of retained correct taxon-value tokens at `r` and finer ranks in the actor's sampled trace. The N score averages log probabilities of the negative's true rank-`r` name inserted at the corresponding first detection position. A safe prefix requires compatible shared ancestors and an unambiguous detection boundary.

Each comparison fixes its own text context and target token IDs, then switches only the input image:

```text
Delta_A = s_A(actor image) - s_A(negative image)
Delta_N = s_N(negative image) - s_N(actor image)
L_fork = sum_i sum_n omega_n * (
    softplus(0.2 - Delta_A) + softplus(0.2 - Delta_N)
) / (2 * 8)
```

All four scores carry gradients. Negative images do not generate answers. The two score families use their defined value spans/prefixes; they are not a whole-response KL divergence. Missing correct spans or unsafe/malformed sampled contexts fall back to independent short-rank teacher-forced label scores, retaining the original name-plus-newline boundary. Context-mask construction, safe prefix selection, and exact scalar/VJP accumulation are in `core/context_mask.py`, `core/context_fork.py`, and `core/auxiliary.py`.

## Known-path supervision and joint update

For each unique image in the four-role bag, the path loss uses independent rank prompts for known order/family/genus/species labels. The target is the full known taxon name plus a newline. These are teacher-forced scoring passes, not newly generated answers or a direct-answer SFT continuation. Ground-truth ancestors are not chained into subsequent rank prompts. CE is averaged over target tokens, known ranks and unique images.

```text
L_BPL = L_RL + 0.1 * L_fork + 0.1 * L_path
```

The coefficients weight scalar objectives. There are no per-auxiliary gradient caps in the final recipe. FP32 component gradients are summed, globally clipped at norm 1, and applied in one AdamW update per bag. The original LoRA adapter is continued; the visual modules remain frozen.

The core is an RL objective with supervised auxiliary losses. Setting both auxiliary coefficients to zero gives outcome RL with reference KL; setting only one to zero gives the component ablations. Setting `beta` alone to zero removes reference regularization, not policy learning. See `core/policy.py` and the tests for the exact fixed normalization and differentiable score signs.
