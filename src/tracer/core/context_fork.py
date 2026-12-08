# Adapted from the original TRACER experiment source; see docs/method.md.
"""Bidirectional context-label contrasts and conservative native-prefix extraction.

No model, image I/O, sampling, optimizer, or network is used here.  Actor A
scores use the existing verified original-token mask.  Actor/negative N scores
use one identical actor prefix and a teacher-forced full negative taxon name.
"""
from __future__ import annotations

import json
import math

from .context_mask import _OriginalTokens, _string_fields, _JSON_BOUNDARY
from . import actions as actions

REVISION = 'bpl-context-bidirectional-value-v1'
SCORE_ORDER = ('own_A', 'negative_A', 'negative_N', 'own_N')
CORE_RANKS = ('order', 'family', 'genus', 'species')
_DECODE = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _softplus(value):
    return max(value, 0.) + math.log1p(math.exp(-abs(value)))


def _sigmoid(value):
    if value >= 0:
        return 1. / (1. + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1. + exponential)


def bidirectional_value_and_coefficients(scores, relation_weight=1.,
        actor_records=8, margin=.2, coefficient=.1):
    """Return loss before lambda, exact score VJP coefficients, and two gaps.

    Scores are [own_A, negative_A, negative_N, own_N].  The returned loss
    includes relation_weight / actor_records and the mean over the two gaps.
    The coefficients ALSO include ``coefficient`` (normally lambda_fork=.1).
    Each of the eight own-image records therefore contributes once; adding all
    eight does not multiply the original auxiliary budget by eight.
    """
    if len(scores) != 4:
        raise ValueError('Four scores required: ' + ','.join(SCORE_ORDER))
    values = [float(value) for value in scores]
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Finite scalar scores required')
    if (not isinstance(actor_records, int) or isinstance(actor_records, bool)
            or actor_records <= 0):
        raise ValueError('actor_records must be a positive integer')
    if (not math.isfinite(float(relation_weight)) or relation_weight < 0
            or not math.isfinite(float(coefficient)) or coefficient < 0
            or not math.isfinite(float(margin))):
        raise ValueError('Finite nonnegative weights and finite margin required')
    own_a, negative_a, negative_n, own_n = values
    gaps = [own_a - negative_a, negative_n - own_n]
    factor = float(relation_weight) / actor_records / 2.
    loss = factor * sum(_softplus(float(margin) - gap) for gap in gaps)
    da, dn = [-float(coefficient) * factor * _sigmoid(float(margin) - gap)
              for gap in gaps]
    coefficients = [da, -da, dn, -dn]
    return loss, coefficients, gaps


def bidirectional_loss(scores, relation_weight=1., actor_records=8,
                       margin=.2, coefficient=.1):
    """Differentiable tensor counterpart; all four score branches stay live."""
    import torch
    import torch.nn.functional as F
    if not isinstance(scores, torch.Tensor):
        scores = torch.stack(tuple(scores))
    if scores.ndim != 1 or scores.numel() != 4:
        raise ValueError('Exactly four scalar tensor scores required')
    # Reuse validation without adding any tensor-to-tensor detach operation.
    bidirectional_value_and_coefficients([0.] * 4, relation_weight,
                                        actor_records, margin, coefficient)
    gaps = torch.stack((scores[0] - scores[1], scores[2] - scores[3]))
    return (float(coefficient) * float(relation_weight) / actor_records
            * F.softplus(float(margin) - gaps).mean())


def masked_value_score(logprobs, mask):
    """Mean of exactly the supplied value tokens, retaining tensor gradients.

    Supports CPU float sequences for probes and one-dimensional torch tensors
    for training. Empty masks must trigger the caller's original-score fallback.
    """
    flags = [bool(flag) for flag in mask]
    if len(logprobs) != len(flags) or not any(flags):
        raise ValueError('Nonempty value mask aligned to every log probability required')
    if hasattr(logprobs, 'new_tensor'):
        import torch
        if logprobs.ndim != 1:
            raise ValueError('One-dimensional token log probabilities required')
        selected = torch.tensor(flags, device=logprobs.device, dtype=torch.bool)
        return logprobs[selected].float().mean()
    selected = [float(value) for value, use in zip(logprobs, flags) if use]
    if not all(math.isfinite(value) for value in selected):
        raise ValueError('Finite selected log probabilities required')
    return sum(selected) / len(selected)


def _result(reason, metadata, **kwargs):
    result = dict(valid=reason is None, prefix_ids=[], candidate_tail_ids=[],
                  candidate_value_mask=[], reason=reason, metadata=metadata)
    result.update(kwargs)
    return result


def safe_negative_candidate(raw, generated_ids, tokenizer, scorer, class_id,
        image_id, first_fork, negative_label, negative_known_targets):
    """Extract an own-actor prefix and a full negative-label value continuation.

    Only the FIRST detection at first_fork is considered. Prior shared
    ancestors, when submitted, must be known, correct for this actor, and shared
    with the negative. Earlier same/finer-rank submissions make this prefix
    unsafe. Missing coarse submissions need not be invented. A later wrong or
    malformed final answer is irrelevant to this prefix-only check.

    Original sampled prefix IDs are never re-encoded. The candidate encodes
    any inseparable JSON punctuation preceding the value plus the complete
    JSON-escaped negative name. Its closing quote is encoded separately and is
    explicitly unscored. No LF, EOS, free analysis, or LCP removal is inserted.
    """
    metadata = dict(revision=REVISION, source_image_id=int(image_id),
                    source_class_id=int(class_id), first_fork=first_fork,
                    negative_label=negative_label, original_prefix_ids_preserved=True,
                    shared_ancestor_tokens_scored=False, full_name_retained=True,
                    forced_lf=False, candidate_closing_quote_scored=False)
    if first_fork not in CORE_RANKS:
        return _result('unsupported_first_fork', metadata)
    if not isinstance(raw, str):
        return _result('raw_not_string', metadata)
    if not isinstance(negative_label, str) or not negative_label.strip():
        return _result('missing_negative_label', metadata)
    if not isinstance(negative_known_targets, dict):
        return _result('missing_negative_known_targets', metadata)
    ids = [int(value) for value in generated_ids]
    try:
        tokens = _OriginalTokens(raw, ids, tokenizer)
        think = raw.find('<think>')
        if think < 0:
            return _result('missing_think', metadata)
        end = raw.find('</think>', think + len('<think>'))
        end = len(raw) if end < 0 else end
        if raw.count('<think>', 0, end) != 1:
            return _result('ambiguous_think_prefix', metadata)
        detection = next((event for event in actions.EVENT.finditer(raw, think + 7, end)
                          if event['tag'] == 'taxon_detection'
                          and event['rank'] == first_fork), None)
        if detection is None:
            return _result('no_first_fork_detection', metadata)
        before_event = raw[:detection.start()]
        if '</think>' in before_event or '<answer>' in before_event:
            return _result('already_submitted_final', metadata)
        state, previous, errors = actions._parse_events(
            raw, think + len('<think>'), detection.start())
        if errors:
            return _result('invalid_prior_events', metadata)
        fork_index = actions.RANKS.index(first_fork)
        for prior in previous:
            if (prior['kind'] in ('taxon_detection', 'taxon_revision')
                    and actions.RANKS.index(prior['rank']) >= fork_index):
                return _result('same_or_finer_rank_already_submitted', metadata)
        _, truth, known_mask, override = scorer._context(int(class_id), int(image_id))
        # Existing known_targets supplies active OFGS only; constant K/P/C
        # still need verification when present in the generated prefix.
        known = {rank: value for rank, value in truth.items() if known_mask.get(rank)}
        known.update(scorer.known_targets(int(class_id), int(image_id)))
        actor_label = known.get(first_fork)
        verified_n = negative_known_targets.get(first_fork)
        if not isinstance(actor_label, str) or not actor_label.strip():
            return _result('unknown_actor_fork_label', metadata)
        if (not isinstance(verified_n, str) or not verified_n.strip()
                or not scorer._same(first_fork, negative_label, verified_n,
                                    negative_known_targets, override)):
            return _result('negative_label_not_known_target', metadata)
        if scorer._same(first_fork, actor_label, negative_label, known, override):
            return _result('labels_do_not_diverge_at_fork', metadata)
        ancestors = []
        for rank in actions.RANKS[:fork_index]:
            if rank not in state['submitted']:
                continue
            value = state['values'].get(rank)
            actor_target = known.get(rank)
            negative_target = negative_known_targets.get(rank)
            if (not isinstance(actor_target, str) or not actor_target.strip()
                    or not isinstance(negative_target, str) or not negative_target.strip()):
                return _result('unverified_submitted_shared_ancestor', metadata)
            if not scorer._same(rank, value, actor_target, state['values'], override):
                return _result('incorrect_submitted_shared_ancestor', metadata)
            if not scorer._same(rank, actor_target, negative_target, known, override):
                return _result('ancestor_not_shared_with_negative', metadata)
            if rank in state['pending'] or rank in state['uncertain']:
                return _result('unsettled_submitted_shared_ancestor', metadata)
            ancestors.append(rank)
        body = _string_fields(detection['body'], detection.start('body'))
        if set(body) != {'value'} or not isinstance(body['value'].get('value'), str):
            return _result('invalid_first_detection_value', metadata)
        value = body['value']
        if not value['value'].strip():
            return _result('empty_first_detection_value', metadata)
        positions, crossing, rejected = tokens.value_tokens(value['start'], value['end'])
        if rejected or not positions:
            return _result('unsafe_original_value_token_boundary', metadata)
        cut = min(positions)
        prefix_ids = ids[:cut]
        prefix_text = tokens.prefix(cut)
        if not raw.startswith(prefix_text) or len(prefix_text) > value['start']:
            return _result('prefix_not_before_value', metadata)
        head = raw[len(prefix_text):value['start']]
        if any(character not in _JSON_BOUNDARY for character in head):
            return _result('unsafe_punctuation_head', metadata)
        escaped = json.dumps(negative_label, ensure_ascii=False)[1:-1]
        value_tail = head + escaped
        value_ids = list(tokenizer.encode(value_tail, add_special_tokens=False))
        # Score through the full name, with a separately encoded, unscored quote.
        quote_ids = list(tokenizer.encode('"', add_special_tokens=False))
        if not value_ids or not quote_ids:
            return _result('empty_candidate_tokenization', metadata)
        if tokenizer.decode(value_ids, **_DECODE) != value_tail:
            return _result('candidate_value_decode_mismatch', metadata)
        if tokenizer.decode(quote_ids, **_DECODE) != '"':
            return _result('candidate_quote_decode_mismatch', metadata)
        candidate_tokens = _OriginalTokens(value_tail, value_ids, tokenizer)
        selected, boundary, unsafe = candidate_tokens.value_tokens(len(head), len(value_tail))
        if unsafe or not selected:
            return _result('unsafe_candidate_value_token_boundary', metadata)
        mask = [index in set(selected) for index in range(len(value_ids))]
        mask.extend([False] * len(quote_ids))
        tail_ids = value_ids + quote_ids
        if tokenizer.decode(prefix_ids + tail_ids, **_DECODE) != prefix_text + value_tail + '"':
            return _result('combined_prefix_decode_mismatch', metadata)
        metadata.update(actor_label=actor_label, detection_char_start=detection.start(),
            original_value=value['value'], original_value_char_start=value['start'],
            original_value_char_end=value['end'], prefix_token_count=cut,
            prefix_character_count=len(prefix_text), verified_shared_ancestors=ancestors,
            original_boundary_token_indices=crossing,
            candidate_boundary_token_indices=boundary, candidate_value_tokens=sum(mask),
            candidate_tail_tokens=len(tail_ids), punctuation_head=head,
            candidate_target_text=value_tail + '"',
            encoding='original sampled prefix; full name; separate unscored closing quote')
        return _result(None, metadata, prefix_ids=prefix_ids,
                       candidate_tail_ids=tail_ids, candidate_value_mask=mask)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        metadata['exception_type'] = type(error).__name__
        metadata['exception'] = str(error)
        return _result('unsafe_prefix_or_candidate', metadata)
