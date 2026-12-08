# Adapted from the original TRACER experiment source; see docs/method.md.
"""GT-free parser for the matched117 continuous single-pass event protocol.

Offsets are absolute Unicode character offsets in the unmodified input. No
taxonomy lookup, model, image tool, network or torch is used by this module.
"""
from __future__ import annotations

import copy
import json
import re

PARSER_REVISION = 'singlepass117_event_state_v1'
RANKS = ('kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species')
KINDS = ('taxon_detection', 'taxon_check', 'taxon_revision')
VERDICTS = {'keep', 'conflict', 'uncertain', 'defer'}
BASES = {'image', 'taxonomy', 'both'}
EVENT = re.compile(r'<(?P<tag>taxon_detection|taxon_check|taxon_revision)\s+'
                   r'rank\s*=\s*([\"\x27])(?P<rank>[a-z]+)\2\s*>'
                   r'(?P<body>.*?)</(?P=tag)\s*>', re.S)
OPEN = re.compile(r'<(?:taxon_detection|taxon_check|taxon_revision)\b')


def _key(value):
    return ' '.join(value.split()).casefold() if isinstance(value, str) else None


def _json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('duplicate JSON key: '+str(k))
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=pairs)


def empty_state():
    return dict(values={r: None for r in RANKS}, versions={r: 0 for r in RANKS},
                submitted=[], pending=[], uncertain=[])


def _transition(state, kind, rank, payload):
    result = copy.deepcopy(state)
    submitted, pending, uncertain = map(set, (result['submitted'], result['pending'], result['uncertain']))
    errors = []
    if rank not in RANKS:
        return result, ['unknown_rank']
    previous = result['values'][rank]
    if kind in ('taxon_detection', 'taxon_revision'):
        expected = {'value'} if kind == 'taxon_detection' else {'value', 'basis'}
        if set(payload) != expected or (kind == 'taxon_revision' and payload.get('basis') not in BASES):
            return result, ['invalid_event_keys_or_basis']
        value = payload['value']
        if value is not None and (not isinstance(value, str) or not value.strip()):
            return result, ['invalid_taxon_value']
        if isinstance(value, str) and value.strip().upper() in {'TAXON_OR_NULL', 'TAXON', 'RANK'}:
            return result, ['literal_schema_placeholder']
        changed = _key(value) != _key(previous)
        if kind == 'taxon_revision':
            if rank not in submitted:
                errors.append('revision_without_prior_submission')
            if not changed:
                errors.append('revision_does_not_change_value')
        elif rank in submitted and changed:
            errors.append('changed_value_requires_revision')
        if changed and rank in submitted:
            pending.update(r for r in RANKS[RANKS.index(rank)+1:] if r in submitted)
        result['values'][rank] = value
        result['versions'][rank] += 1
        submitted.add(rank); pending.discard(rank)
        if value is None:
            uncertain.add(rank)
        else:
            uncertain.discard(rank)
    else:
        if set(payload) != {'verdict', 'basis'} or payload.get('verdict') not in VERDICTS or payload.get('basis') not in BASES:
            return result, ['invalid_check_keys_verdict_or_basis']
        verdict = payload['verdict']
        if verdict == 'keep':
            if rank not in submitted:
                errors.append('keep_without_prior_submission')
            pending.discard(rank); uncertain.discard(rank)
        elif verdict == 'conflict':
            if rank not in submitted:
                errors.append('conflict_without_prior_submission')
            pending.add(rank)
        else:
            # Checks change confidence, not the submitted taxon. Replacing a
            # concrete taxon by null also requires an explicit revision.
            pending.discard(rank); uncertain.add(rank)
    result.update(submitted=sorted(submitted, key=RANKS.index),
                  pending=sorted(pending, key=RANKS.index),
                  uncertain=sorted(uncertain, key=RANKS.index))
    return result, errors


def _parse_events(raw, start, end):
    state = empty_state(); events = []; errors = []; previous_end = start
    matches = list(EVENT.finditer(raw, start, end))
    matched_starts = {m.start() for m in matches}
    for opened in OPEN.finditer(raw, start, end):
        if opened.start() not in matched_starts:
            errors.append('malformed_event_at_'+str(opened.start()))
    for index, match in enumerate(matches):
        kind, rank = match['tag'], match['rank']
        pre = copy.deepcopy(state)
        try:
            payload = _json(match['body'])
            if not isinstance(payload, dict):
                raise ValueError('event JSON is not an object')
            state, event_errors = _transition(state, kind, rank, payload)
        except (ValueError, TypeError) as exc:
            payload = {}; event_errors = ['invalid_event_json:'+str(exc)]
        errors.extend('event_'+str(index)+':'+x for x in event_errors)
        events.append(dict(event_index=index, tag=kind, kind=kind, rank=rank, payload=payload,
            value=payload.get('value'), verdict=payload.get('verdict'), basis=payload.get('basis'),
            start=match.start(), end=match.end(), analysis_start=previous_end,
            macro_start=previous_end, macro_end=match.end(),
            pre_state=pre, post_state=copy.deepcopy(state), errors=event_errors))
        previous_end = match.end()
    return state, events, errors


def trace_from_prefix(raw_prefix):
    """Replay a saved prefix ending immediately before the next macro action."""
    start = raw_prefix.find('<think>')
    if start < 0 or raw_prefix.count('<think>') != 1 or '</think>' in raw_prefix or '<answer>' in raw_prefix:
        return dict(valid=False, errors=['invalid_pre_action_think_prefix'], state=empty_state(), events=[])
    state, events, errors = _parse_events(raw_prefix, start+len('<think>'), len(raw_prefix))
    return dict(valid=not errors, errors=errors, state=state, events=events,
                prefix_char_end=len(raw_prefix), parser_revision=PARSER_REVISION)


def canonical_comparator(state, rank=None):
    """Construct a state-only keep/defer; never inspect the factual next action."""
    if rank is None:
        rank = next(iter(state.get('pending') or []), None)
        if rank is None:
            rank = next((r for r in reversed(RANKS) if r in state.get('submitted', [])), RANKS[0])
    if rank not in RANKS:
        raise ValueError('Unknown comparator rank')
    keep = rank in state.get('submitted', []) and state.get('values', {}).get(rank) is not None
    verdict = 'keep' if keep else 'defer'
    analysis = ('I will keep the current hypothesis and continue the identification.' if keep else
                'I will defer this rank and continue assessing the organism.')
    payload = json.dumps({'verdict': verdict, 'basis': 'both'}, separators=(',', ':'))
    text = '\n'+analysis+'\n<taxon_check rank="'+rank+'">'+payload+'</taxon_check>'
    return dict(text=text, rank=rank, verdict=verdict, state_only=True,
                parser_revision=PARSER_REVISION)


def validate_completion(raw):
    errors = []; final = None
    if not isinstance(raw, str):
        raise TypeError('completion must be a string')
    envelope = re.fullmatch(r'\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*', raw, re.S)
    counts_valid = all(raw.count(tag) == 1 for tag in ('<think>', '</think>', '<answer>', '</answer>'))
    if not envelope or not counts_valid:
        errors.append('invalid_unique_think_answer_envelope')
    think_start = raw.find('<think>')
    start = think_start+len('<think>') if think_start >= 0 else 0
    end = raw.find('</think>', start)
    if end < 0:
        end = len(raw)
    state, events, event_errors = _parse_events(raw, start, end)
    errors.extend(event_errors)
    for extra in re.finditer(r'</?([A-Za-z_][A-Za-z_0-9-]*)\b[^>]*>', raw[start:end]):
        name = extra[1]
        if name not in KINDS:
            errors.append('unsupported_think_tag:'+name)
    for opened in OPEN.finditer(raw):
        if not start <= opened.start() < end:
            errors.append('event_outside_think')
    if envelope:
        try:
            final = _json(envelope['answer'])
            if not isinstance(final, dict) or set(final) != set(RANKS):
                errors.append('final_requires_exactly_seven_rank_keys')
            elif any(v is not None and (not isinstance(v, str) or not v.strip()) for v in final.values()):
                errors.append('invalid_final_rank_value_type')
            else:
                for rank in RANKS:
                    if _key(final[rank]) != _key(state['values'][rank]):
                        errors.append('final_state_mismatch:'+rank)
                    if final[rank] is not None and rank not in state['submitted']:
                        errors.append('final_value_without_event:'+rank)
        except (ValueError, TypeError) as exc:
            errors.append('invalid_final_json:'+str(exc))
    if state['pending']:
        errors.append('pending_descendants_or_conflicts:'+','.join(state['pending']))
    stats = dict(event_count=len(events), detection_count=sum(e['kind']=='taxon_detection' for e in events),
                 check_count=sum(e['kind']=='taxon_check' for e in events),
                 revision_count=sum(e['kind']=='taxon_revision' for e in events),
                 changed_revision_count=sum(e['kind']=='taxon_revision' and
                    _key(e['pre_state']['values'].get(e['rank'])) != _key(e['payload'].get('value')) for e in events),
                 by_rank={r:sum(e['rank']==r for e in events) for r in RANKS})
    return dict(valid=not errors, errors=errors, events=events, final_path=final,
                final_state=state, action_stats=stats, parser_revision=PARSER_REVISION,
                think_start=start, think_end=end, envelope_valid=bool(envelope and counts_valid))


validate_trace = validate_completion
