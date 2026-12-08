# Adapted from the original TRACER experiment source; see docs/method.md.
"""Verified taxon-value masks in actual generated CoT contexts.

Only the added branch objective uses these masks. The original actor/reference
loss still covers every completion token. Negative log probabilities are
teacher-forced scores for the same generated IDs. Masks are pure metadata;
all four score branches remain differentiable in the final BPL objective.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
import re

from .answer_parser import extract_final_content
from . import actions as actions

REVISION = 'verified-original-context-branch-value-mask-v1'
CORE_RANKS = ('order', 'family', 'genus', 'species')
_DECODE = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
_JSON_BOUNDARY = frozenset('{}[]":, \t\r\n')


def _string_fields(text, offset=0):
    """Locate flat JSON string values without searching names in other prose.

    ``start``/``end`` delimit the original escaped string contents, excluding
    the surrounding quotes. JSON decoding supplies semantic values separately.
    Duplicate keys and malformed input fail rather than select ambiguous text.
    """
    decoder = json.JSONDecoder()
    fields = {}
    i = 0

    def whitespace(index):
        while index < len(text) and text[index].isspace():
            index += 1
        return index

    i = whitespace(i)
    if i >= len(text) or text[i] != '{':
        raise ValueError('Expected a JSON object')
    i = whitespace(i + 1)
    while i < len(text) and text[i] != '}':
        key, i = decoder.raw_decode(text, i)
        if not isinstance(key, str) or key in fields:
            raise ValueError('Ambiguous JSON key')
        i = whitespace(i)
        if i >= len(text) or text[i] != ':':
            raise ValueError('Expected JSON key separator')
        i = whitespace(i + 1)
        start = i
        value, i = decoder.raw_decode(text, i)
        fields[key] = dict(value=value, start=offset + start + 1,
                           end=offset + i - 1) if isinstance(value, str) else dict(value=value)
        i = whitespace(i)
        if i < len(text) and text[i] == ',':
            i = whitespace(i + 1)
            if i >= len(text) or text[i] == '}':
                raise ValueError('Trailing JSON comma')
        elif i < len(text) and text[i] != '}':
            raise ValueError('Expected JSON field separator')
    if i >= len(text) or text[i] != '}' or text[whitespace(i + 1):]:
        raise ValueError('Malformed or trailing JSON object')
    return fields


class _OriginalTokens:
    """Map value spans to saved IDs using decoded-prefix coordinates.

    No re-encoding assumption is made: sampled IDs can be a noncanonical
    tokenization of the same text. Prefix results are cached while binary
    searches locate each value. A candidate token must have exact stable raw
    prefixes at both ends. This conservatively excludes partial Unicode bytes.
    """
    def __init__(self, raw, ids, tokenizer):
        self.raw = raw
        self.ids = tuple(int(i) for i in ids)
        self.tokenizer = tokenizer
        self.prefix = lru_cache(maxsize=None)(self._prefix)
        if self.prefix(len(self.ids)) != raw:
            raise ValueError('Raw completion does not decode from generated IDs')

    def _prefix(self, length):
        return self.tokenizer.decode(list(self.ids[:length]), **_DECODE)

    def _lower_length(self, length):
        lo, hi = 0, len(self.ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(self.prefix(mid)) >= length:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def value_tokens(self, start, end):
        if not 0 <= start < end <= len(self.raw):
            raise ValueError('Invalid value character span')
        # Include the token crossing either endpoint, then verify exact raw
        # prefixes and restrict any inseparable boundary to JSON punctuation.
        lo = max(0, self._lower_length(start) - 1)
        hi = min(len(self.ids), self._lower_length(end) + 1)
        selected, boundary, rejected = [], [], []
        for index in range(lo, hi):
            before, after = self.prefix(index), self.prefix(index + 1)
            if not self.raw.startswith(before) or not self.raw.startswith(after):
                continue
            a, b = len(before), len(after)
            if b <= a or b <= start or a >= end:
                continue
            outside = self.raw[a:min(b, start)] + self.raw[max(a, end):b]
            if any(ch not in _JSON_BOUNDARY for ch in outside):
                rejected.append(index)
                continue
            selected.append(index)
            if a < start or b > end:
                boundary.append(index)
        return selected, boundary, rejected


def verified_branch_mask(raw, generated_ids, tokenizer, scorer,
                         class_id, image_id, first_fork):
    """Select supported branch values from one real sampled trajectory.

    Only known TRAIN targets at/under ``first_fork`` qualify. Each selected
    rank's emitted final value must match its known target and its last replayed
    state. Only its latest genuine submission is credited; earlier incorrect,
    superseded or redundant decisions remain context. The corresponding final
    JSON value is also eligible. Correct individual ranks can contribute even
    when another rank is wrong; a wholly correct path is not a prerequisite.

    Returned mask is an ordinary bool list aligned to the *original* generated
    IDs, including a false position for a skipped EOS. Pure structure tokens,
    free prose, checks and shared ancestors are excluded. A token indivisibly
    containing both a name and adjoining JSON punctuation can be selected and
    is recorded in ``boundary_token_indices``.
    """
    if first_fork not in CORE_RANKS:
        raise ValueError('First fork must be one of order/family/genus/species')
    if not isinstance(raw, str):
        raise TypeError('Completion must be a string')
    ids = [int(i) for i in generated_ids]
    result = dict(mask=[False] * len(ids), selected_tokens=0, selected_spans=[],
        first_fork=first_fork, eligible_ranks=[], final_correct_ranks=[],
        boundary_token_indices=[], rejected_boundary_token_indices=[], reason=None,
        revision=REVISION,
        token_alignment='original-ID decoded prefixes; value overlap with punctuation-only boundaries',
        negative_generates=False, shared_ancestor_tokens_selected=False,
        unverified_prose_tokens_selected=False)
    tokens = _OriginalTokens(raw, ids, tokenizer)
    parsed = extract_final_content(raw)
    if not parsed['json_object_valid']:
        result['reason'] = 'no_unique_final_json'
        return result
    final = parsed['parsed_answer']
    known = scorer.known_targets(class_id, image_id)
    ranks = [rank for rank in CORE_RANKS[CORE_RANKS.index(first_fork):]
             if isinstance(known.get(rank), str) and known[rank].strip()]
    result['eligible_ranks'] = ranks
    if not ranks:
        result['reason'] = 'no_known_branch_targets'
        return result
    replay = scorer._replay(raw, int(class_id), image_id)
    override = replay['context'][3]
    retained = replay['state']['values']
    correct = [rank for rank in ranks if isinstance(final.get(rank), str)
        and scorer._same(rank, final[rank], known[rank], final, override)
        and scorer._same(rank, retained.get(rank), final[rank], retained, override)]
    result['final_correct_ranks'] = correct
    if not correct:
        result['reason'] = 'no_retained_correct_branch_values'
        return result

    # Last genuine submission rather than all repetitions of a correct name.
    last = {}
    for event in replay['ledger']:
        if (event['rank'] in correct and event['kind'] in ('taxon_detection', 'taxon_revision')
                and not event['errors'] and not event['redundant']):
            last[event['rank']] = event
    candidate_spans = []
    for rank, event in last.items():
        values = event['post_state']['values']
        if not scorer._same(rank, values.get(rank), final[rank], values, override):
            continue
        match = actions.EVENT.match(raw, event['start'])
        if match is None or match.end() != event['end']:
            raise ValueError('Replay event offsets differ from original completion')
        fields = _string_fields(match['body'], match.start('body'))
        value = fields.get('value', {})
        if 'start' in value and value['start'] < value['end']:
            candidate_spans.append(dict(kind=event['kind'], rank=rank, value=value['value'],
                char_start=value['start'], char_end=value['end'], event_index=event['event_index']))
    answer = re.search(r'<answer>([\s\S]*?)</answer>\s*\Z', raw)
    if answer is None:
        raise ValueError('Verified final JSON has no source answer span')
    fields = _string_fields(answer[1], answer.start(1))
    for rank in correct:
        value = fields.get(rank, {})
        if 'start' in value and value['start'] < value['end']:
            candidate_spans.append(dict(kind='final_answer', rank=rank, value=value['value'],
                char_start=value['start'], char_end=value['end']))
    boundary, rejected = set(), set()
    for span in sorted(candidate_spans, key=lambda item: item['char_start']):
        indices, crossing, skipped = tokens.value_tokens(span['char_start'], span['char_end'])
        boundary.update(crossing)
        rejected.update(skipped)
        if not indices:
            continue
        for index in indices:
            result['mask'][index] = True
        result['selected_spans'].append(dict(span, token_indices=indices,
            token_start=min(indices), token_end=max(indices) + 1))
    result['selected_tokens'] = sum(result['mask'])
    result['boundary_token_indices'] = sorted(boundary)
    result['rejected_boundary_token_indices'] = sorted(rejected)
    if not result['selected_tokens']:
        result['reason'] = 'no_safe_original_tokens_for_verified_values'
    return result


def branch_loss(own_logp, negative_logp, mask, margin=.2):
    """Mean-score softplus margin on supported values; negative is detached.

    The enclosing trainer supplies existing per-relation weights and balances
    this auxiliary gradient against the unchanged actor/reference gradient.
    No new cutoff, hinge, sampled rollout or reward is introduced here.
    """
    import torch
    import torch.nn.functional as F
    if own_logp.ndim != 1 or own_logp.shape != negative_logp.shape:
        raise ValueError('Own/negative log probabilities must be equal-length vectors')
    selected = torch.as_tensor(mask, dtype=torch.bool, device=own_logp.device)
    if selected.ndim != 1 or selected.shape != own_logp.shape:
        raise ValueError('Mask must align to every original generated token')
    if not math.isfinite(float(margin)):
        raise ValueError('Margin must be finite')
    if not bool(selected.any()):
        return own_logp.sum() * 0.
    own = own_logp[selected].float().mean()
    negative = negative_logp.detach().to(device=own_logp.device)[selected].float().mean()
    return F.softplus(float(margin) + negative - own)
