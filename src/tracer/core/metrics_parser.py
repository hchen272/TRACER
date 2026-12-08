# Adapted from the original TRACER experiment source; see docs/method.md.
"""Answer-content metrics independent of seven-rank CoT/event compliance.

Only one complete answer block outside thinking supplies predictions. No GT
substring search, ontology lookup, ancestor completion, model, or network code.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping


RANKS = ('kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species')
CORE_RANKS = ('order', 'family', 'genus', 'species')
_DASH = re.compile(r'[-‐‑‒–—−]')
_EVENT = re.compile(r'<(?P<tag>taxon_detection|vision_fix)\s+rank\s*=\s*(?P<q>["\'])'
                    r'(?P<rank>[a-z]+)(?P=q)\s*>(?P<body>[\s\S]*?)</(?P=tag)>')


def basic_key(value):
    return ' '.join(value.split()).casefold() if isinstance(value, str) and value.strip() else None


def hyphen_key(value):
    return basic_key(_DASH.sub(' ', value)) if isinstance(value, str) else None


def _json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: '+key)
            result[key] = value
        return result
    def bad_constant(value):
        raise ValueError('Nonstandard JSON constant: '+value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad_constant)


def extract_answer(raw):
    """Extract without mining thinking; envelope format is a separate result."""
    result = dict(answer_block_valid=False, answer_text=None, parsed_answer=None,
                  json_object_valid=False, think_text=None, think_complete=False,
                  nonempty_think=False, envelope_valid=False, errors=[])
    if not isinstance(raw, str):
        result['errors'].append('Output is not text')
        return result
    if raw.count('<think>') == raw.count('</think>') == 1:
        start, end = raw.index('<think>')+7, raw.index('</think>')
        if end >= start:
            result.update(think_text=raw[start:end], think_complete=True,
                          nonempty_think=bool(raw[start:end].strip()))
    if raw.count('<answer>') != 1 or raw.count('</answer>') != 1:
        result['errors'].append('Require one complete unique answer block')
        return result
    start, end = raw.index('<answer>')+8, raw.index('</answer>')
    if end < start or not raw[start:end].strip():
        result['errors'].append('Empty or reversed answer block')
        return result
    depth = 0
    for tag in re.finditer(r'</?think>', raw[:start-8]):
        depth = depth+1 if tag.group() == '<think>' else max(0, depth-1)
    if depth or re.search(r'</?(?:think|answer)\b', raw[start:end]):
        result['errors'].append('Answer is inside unclosed thinking or contains nested control tags')
        return result
    content = raw[start:end].strip()
    result.update(answer_block_valid=True, answer_text=content)
    envelope = re.fullmatch(r'\s*<think>([\s\S]*?)</think>\s*<answer>([\s\S]*?)</answer>\s*', raw)
    result['envelope_valid'] = bool(envelope and result['nonempty_think']
        and not re.search(r'</?(?:think|answer)\b', envelope.group(1)))
    try:
        parsed = _json(content)
        if not isinstance(parsed, dict):
            raise ValueError('Answer JSON is not an object')
        result.update(parsed_answer=parsed, json_object_valid=True)
    except (ValueError, TypeError) as error:
        result['errors'].append(str(error))
    return result


def check_think_events(think, final_path):
    """Check textual event state/order, not the truth of free-form reasoning.

    Fine events need local prose since the prior event. One coarse paragraph
    may precede consecutive kingdom/phylum/class detections. No taxonomy lookup.
    """
    think = think if isinstance(think, str) else ''
    events = list(_EVENT.finditer(think))
    errors, values, pending = [], {}, set()
    previous_end, previous_rank, coarse_shared = 0, None, False
    if not events:
        return dict(event_count=0, detection_count=0, fix_count=0,
                    event_order_valid=False, events_match_answer=False,
                    errors=['No taxon detection events'])
    if len(re.findall(r'</?(?:taxon_detection|vision_fix)\b', think)) != 2*len(events):
        errors.append('Malformed or unmatched event tags')
    for index, match in enumerate(events):
        rank, kind = match['rank'], match['tag']
        prose = re.sub(r'<[^>]*>', ' ', think[previous_end:match.start()]).strip()
        if rank not in RANKS:
            errors.append(f'Event {index}: unknown rank {rank}')
            previous_end = match.end()
            continue
        position = RANKS.index(rank)
        shared = (not prose and kind == 'taxon_detection' and position in (1, 2)
                  and previous_rank == RANKS[position-1] and coarse_shared and rank not in values)
        if not prose and not shared:
            errors.append(f'Event {index}: missing local analysis before {rank}')
        try:
            payload = _json(match['body'])
            expected = {'value', 'reason'} if kind == 'vision_fix' else {'value'}
            if not isinstance(payload, dict) or set(payload) != expected:
                raise ValueError('Unexpected event payload keys')
            value = payload['value']
            if value is not None and basic_key(value) is None:
                raise ValueError('Event value must be nonempty text or null')
            if kind == 'vision_fix' and basic_key(payload['reason']) is None:
                raise ValueError('Fix requires a nonempty reason')
        except (ValueError, TypeError, KeyError) as error:
            errors.append(f'Event {index}: {error}')
            previous_end = match.end()
            continue
        for ancestor in RANKS[:position]:
            if ancestor not in values or ancestor in pending:
                errors.append(f'Event {index}: ancestor {ancestor} unset or pending')
        if kind == 'vision_fix' and rank not in values:
            errors.append(f'Event {index}: cannot fix unsubmitted {rank}')
        changed = rank in values and basic_key(value) != basic_key(values[rank])
        if changed and kind == 'taxon_detection' and rank not in pending:
            errors.append(f'Event {index}: active value change requires fix')
        if changed:
            pending.update(descendant for descendant in RANKS[position+1:] if descendant in values)
        values[rank] = value
        pending.discard(rank)
        coarse_shared = kind == 'taxon_detection' and position < 3 and (bool(prose) or shared)
        previous_rank, previous_end = rank, match.end()
    missing = [rank for rank in RANKS if rank not in values]
    if missing:
        errors.append('Missing event ranks: '+', '.join(missing))
    if pending:
        errors.append('Stale descendants: '+', '.join(rank for rank in RANKS if rank in pending))
    matches = bool(not missing and not pending and isinstance(final_path, Mapping)
        and all(rank in final_path and basic_key(values[rank]) == basic_key(final_path[rank]) for rank in RANKS))
    return dict(event_count=len(events), detection_count=sum(m['tag']=='taxon_detection' for m in events),
                fix_count=sum(m['tag']=='vision_fix' for m in events),
                event_order_valid=not errors, events_match_answer=matches, errors=errors)


def species_aliases_from_class(class_row):
    """Target-specific official taxonomy aliases; never reconstruct a path."""
    values = [class_row.get('class_name')]
    for row in class_row.get('reference_taxa', []):
        values.extend(row.get(key) for key in ('scientific_name', 'common_name'))
    unique = {}
    for value in values:
        if basic_key(value) is not None:
            unique.setdefault(basic_key(value), value)
    return list(unique.values())


def score_prediction(raw_output, target_path, rank_mask=None, *, partition=None,
                     truncated=False, species_aliases=()):
    """Score content independently of absent thinking/events or seven-key format.

    A complete answer may score even if generation hit its token budget; runtime
    truncation is reported separately. Incomplete/ambiguous answers never score.
    GT cub_class is renamed only for compatibility; output must use species.
    """
    if partition not in (None, 'seen', 'unseen'):
        raise ValueError('partition must be seen, unseen, or None')
    if not isinstance(target_path, Mapping):
        raise ValueError('target_path must be an object')
    truth = dict(target_path)
    if 'species' not in truth and 'cub_class' in truth:
        truth['species'] = truth['cub_class']
    supplied_mask = dict(rank_mask or {})
    if 'species' not in supplied_mask and 'cub_class' in supplied_mask:
        supplied_mask['species'] = supplied_mask['cub_class']
    known = {}
    for rank in RANKS:
        value = supplied_mask.get(rank, basic_key(truth.get(rank)) is not None)
        if type(value) is not bool:
            raise ValueError('GT mask must contain booleans')
        if value and basic_key(truth.get(rank)) is None:
            raise ValueError('Known GT rank lacks a nonempty label: '+rank)
        known[rank] = value
    parsed = extract_answer(raw_output)
    answer = parsed['parsed_answer']
    predicted = answer if isinstance(answer, dict) else {}
    correct = {rank: (basic_key(predicted.get(rank)) is not None
                     and basic_key(predicted.get(rank)) == basic_key(truth.get(rank)))
               if known[rank] else None for rank in RANKS}
    leaf = correct['species'] is True
    hyphen_leaf = bool(known['species'] and hyphen_key(predicted.get('species')) is not None
                      and hyphen_key(predicted.get('species')) == hyphen_key(truth['species']))
    aliases = [truth.get('species'), *species_aliases]
    alias_leaf = bool(known['species'] and basic_key(predicted.get('species')) is not None
                     and basic_key(predicted.get('species')) in {basic_key(name) for name in aliases if basic_key(name) is not None})
    combined_leaf = bool(known['species'] and hyphen_key(predicted.get('species')) is not None
                        and hyphen_key(predicted.get('species')) in {hyphen_key(name) for name in aliases if hyphen_key(name) is not None})
    core_complete, seven_complete = all(known[rank] for rank in CORE_RANKS), all(known.values())
    core_ancestors = all(correct[rank] is True for rank in CORE_RANKS if rank != 'species')
    seven_ancestors = all(correct[rank] is True for rank in RANKS if rank != 'species')
    keys7 = isinstance(answer, dict) and set(answer) == set(RANKS)
    field_types = bool(keys7 and all(answer[rank] is None or basic_key(answer[rank]) is not None for rank in RANKS))
    events = check_think_events(parsed['think_text'], predicted)
    text_format = bool(parsed['envelope_valid'] and keys7 and field_types
                       and events['event_order_valid'] and events['events_match_answer'])
    return dict(partition=partition, truncated=bool(truncated), parsed_path=answer,
        answer_block_valid=parsed['answer_block_valid'], answer_json_object_valid=parsed['json_object_valid'],
        species_content_valid=basic_key(predicted.get('species')) is not None,
        content_parse_errors=parsed['errors'], nonempty_think=parsed['nonempty_think'],
        think_complete=parsed['think_complete'], cot_envelope_valid=parsed['envelope_valid'],
        seven_answer_keys_valid=keys7, answer_field_types_valid=field_types,
        event_order_valid=events['event_order_valid'], events_match_answer=events['events_match_answer'],
        event_errors=events['errors'], detection_count=events['detection_count'], fix_count=events['fix_count'],
        text_format_compliant=text_format, format_compliant=text_format and not truncated,
        rank_mask=known, rank_correct=correct,
        rank_prediction_valid={rank: basic_key(predicted.get(rank)) is not None for rank in RANKS},
        leaf_correct=leaf, secondary_hyphen_leaf_correct=hyphen_leaf,
        secondary_alias_leaf_correct=alias_leaf, secondary_alias_hyphen_leaf_correct=combined_leaf,
        hca4_eligible=core_complete, hca4_correct=core_complete and leaf and core_ancestors,
        secondary_hyphen_hca4_correct=core_complete and hyphen_leaf and core_ancestors,
        secondary_alias_hca4_correct=core_complete and alias_leaf and core_ancestors,
        path7_eligible=seven_complete, path7_correct=seven_complete and leaf and seven_ancestors,
        secondary_alias_path7_correct=seven_complete and alias_leaf and seven_ancestors,
        note='Content comes only from the unique answer JSON. No thought search or ancestor lookup.')


def summarize_scores(scored_rows, expected_counts=None):
    """Return all/seen/unseen; optional expected_counts keeps partial official scores null."""
    rows = list(scored_rows)
    result = {}
    pct = lambda numerator, denominator: 100.*numerator/denominator if denominator else None
    for group in ('all', 'seen', 'unseen'):
        chosen = [row for row in rows if group == 'all' or row.get('partition') == group]
        n = len(chosen)
        expected = (expected_counts or {}).get(group, n)
        if expected < n:
            raise ValueError('More scored rows than expected in '+group)
        complete = n == expected
        core = [row for row in chosen if row['hca4_eligible']]
        seven = [row for row in chosen if row['path7_eligible']]
        leaf = sum(row['leaf_correct'] for row in chosen)
        matched_leaf = sum(row['leaf_correct'] for row in core)
        hca = sum(row['hca4_correct'] for row in core)
        path7 = sum(row['path7_correct'] for row in seven)
        metrics = dict(n_expected=expected, n_scored=n, missing_predictions=expected-n,
            is_complete=complete, prediction_coverage_pct=pct(n, expected),
            leaf_correct=leaf, leaf_denominator=sum(row['rank_mask']['species'] for row in chosen),
            leaf_acc_pct=pct(leaf, sum(row['rank_mask']['species'] for row in chosen)) if complete else None,
            leaf_acc_so_far_pct=pct(leaf, sum(row['rank_mask']['species'] for row in chosen)),
            hca4_correct=hca, hca4_denominator=len(core), hca4_gt_coverage_pct=pct(len(core), n),
            hca4_pct=pct(hca, len(core)) if complete else None, hca4_so_far_pct=pct(hca, len(core)),
            hca4_given_leaf_denominator=matched_leaf,
            hca4_given_leaf_pct=pct(hca, matched_leaf) if complete else None,
            hca4_given_leaf_so_far_pct=pct(hca, matched_leaf),
            path_exact7_correct=path7, path_exact7_denominator=len(seven),
            path_exact7_gt_coverage_pct=pct(len(seven), n),
            path_exact7_pct=pct(path7, len(seven)) if complete else None,
            path_exact7_so_far_pct=pct(path7, len(seven)),
            invalid_answer_block_count=sum(not row['answer_block_valid'] for row in chosen),
            invalid_answer_json_count=sum(not row['answer_json_object_valid'] for row in chosen),
            invalid_species_content_count=sum(not row['species_content_valid'] for row in chosen),
            truncation_count=sum(row['truncated'] for row in chosen),
            format_compliant_count=sum(row['format_compliant'] for row in chosen),
            format_compliance_pct=pct(sum(row['format_compliant'] for row in chosen), n),
            text_format_compliance_pct=pct(sum(row['text_format_compliant'] for row in chosen), n),
            nonempty_think_rate_pct=pct(sum(row['nonempty_think'] for row in chosen), n),
            event_order_valid_rate_pct=pct(sum(row['event_order_valid'] for row in chosen), n),
            seven_answer_key_rate_pct=pct(sum(row['seven_answer_keys_valid'] for row in chosen), n))
        for name in ('invalid_answer_block', 'invalid_answer_json', 'invalid_species_content', 'truncation'):
            metrics[name+'_rate_pct'] = pct(metrics[name+'_count'], n)
        metrics['per_rank'] = {}
        for rank in RANKS:
            known = [row for row in chosen if row['rank_mask'][rank]]
            hits = sum(row['rank_correct'][rank] is True for row in known)
            valid = sum(row['rank_prediction_valid'][rank] for row in known)
            metrics['per_rank'][rank] = dict(correct=hits, denominator=len(known),
                acc_pct=pct(hits, len(known)), prediction_coverage_pct=pct(valid, len(known)))
        for name in ('hyphen', 'alias', 'alias_hyphen'):
            hits = sum(row['secondary_'+name+'_leaf_correct'] for row in chosen)
            metrics['secondary_'+name+'_leaf_correct'] = hits
            metrics['secondary_'+name+'_leaf_acc_pct'] = pct(hits, metrics['leaf_denominator']) if complete else None
            metrics['secondary_'+name+'_leaf_acc_so_far_pct'] = pct(hits, metrics['leaf_denominator'])
        for name in ('hyphen', 'alias'):
            hits = sum(row['secondary_'+name+'_hca4_correct'] for row in core)
            denominator = sum(row['secondary_'+name+'_leaf_correct'] for row in core)
            metrics['secondary_'+name+'_hca4_pct'] = pct(hits, len(core)) if complete else None
            metrics['secondary_'+name+'_hca4_given_leaf_pct'] = pct(hits, denominator) if complete else None
        result[group] = metrics
    return result
