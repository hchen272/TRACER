# Adapted from the original TRACER experiment source; see docs/method.md.
"""Frozen terminal reward and bounded behavior diagnostics for static-bag RL.

Pure Python: no model, torch, image I/O, network, online mining or suffix rollouts.
The content resolver and TRAIN-only annotation scopes are inherited unchanged.
"""
from __future__ import annotations

from collections import Counter
import copy
import re

from .reward_state import FourRoleScorer, pair_loo, RANKS
from .answer_parser import extract_final_content

REVISION = 'cot240_staticbag_terminal_bounded_behavior_v1'
BEHAVIOR = dict(lambda_behavior=.1, combination='max', upper_bound=1.,
    long_prose_ngram_words=32, long_prose_free_fraction=.10,
    allowed_semantic_returns=1,
    check_tasks='image and taxonomy independently; both expands into both tasks',
    check_dependency='entire final-path version snapshot, matching current-final reverse-chain protocol',
    repeat_ratio='repeated task units plus noop actions / all check task units plus noop actions',
    cycle_ratio='max(0,semantic revisits-1) / max(1,genuine revisions)',
    failure='any severe protocol error OR absent unique complete seven-rank final OR absent current species-image then reverse six taxonomy/both checks',
    no_phi_bonus=True, no_revision_charge=True, no_false_keep_charge=True)
WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)


def _tasks(basis):
    return ('image', 'taxonomy') if basis == 'both' else (basis,)


def long_prose_repeat(raw):
    """Coverage of later repeated 32-word spans, excluding event/answer JSON."""
    text = raw.split('<answer>', 1)[0]
    text = re.sub(r'<[^>]*>', '\n\n', text)
    # Protocol payloads are flat JSON. Do not charge their repeated schema or names.
    text = re.sub(r'\{[^{}]*\}', '\n\n', text)
    segments = [[w.casefold() for w in WORD.findall(segment)]
                for segment in re.split(r'\n\s*\n',text) if segment.strip()]
    words = [w for segment in segments for w in segment]
    size = BEHAVIOR['long_prose_ngram_words']
    first = {}; covered = set()
    offset = 0
    for segment in segments:
        for i in range(max(0,len(segment)-size+1)):
            gram = tuple(segment[i:i+size])
            if gram in first:
                covered.update(range(offset+i,offset+i+size))
            else:
                first[gram] = offset+i
        offset += len(segment)
    fraction = len(covered)/max(1, len(words))
    free = BEHAVIOR['long_prose_free_fraction']
    return dict(word_count=len(words), repeated_word_coverage=len(covered),
                raw_repeat_fraction=fraction,
                severity=max(0., min(1., (fraction-free)/(1-free))))


class StaticBagScorer(FourRoleScorer):
    def __init__(self, taxonomy_path, alias_path, annotation_overrides=None):
        super().__init__(taxonomy_path, alias_path, annotation_overrides,
            costs={k:0. for k in ('revision','redundant','false_keep','invalid','incomplete')},
            weights={r:0. for r in ('order','family','genus','species')})

    def _replay(self, raw, cid, image_id=None):
        replay = super()._replay(raw, cid, image_id)
        # A null first hypothesis is not a concrete prior taxon. Its later
        # assignment is not evidence of learned correction, even with a revision tag.
        for event in replay['ledger']:
            if event['kind'] == 'taxon_revision' and event['genuine_revision']:
                prior = event['pre_state']['values'].get(event['rank'])
                if prior is None:
                    event['genuine_revision'] = False
                    event['errors'].append('revision_without_prior_concrete_value')
                    replay['errors'].append('event_'+str(event['event_index'])+
                                            ':revision_without_prior_concrete_value')
        return replay

    def behavior(self, raw, report, cid, image_id=None):
        context = self._context(cid, image_id)
        override = context[3]
        seen_checks = set(); repeated_units = total_units = noop_actions = 0
        semantic_seen = set(); semantic_returns = genuine = 0
        for event in report['ledger']:
            state = event['pre_state']; rank = event['rank']
            if event['errors']:
                continue
            if event['kind'] == 'taxon_check':
                for task in _tasks(event['payload']['basis']):
                    total_units += 1
                    # Existing final-chain protocol requires a common final
                    # snapshot. Any real change permits its required recheck;
                    # semantic cycles are independently detected below.
                    deps = RANKS
                    signature = (rank, task,
                        tuple((r,self._value_key(r,state['values'].get(r),state['values'],override),
                               state['versions'][r]) for r in deps))
                    repeated_units += signature in seen_checks
                    seen_checks.add(signature)
            elif event['kind'] in ('taxon_detection','taxon_revision') and event['redundant']:
                # No-op representation changes do not bump the inherited versions.
                noop_actions += 1
            if event['kind'] in ('taxon_detection','taxon_revision') and not event['redundant']:
                post = event['post_state']
                semantic = tuple((r,self._value_key(r,post['values'].get(r),post['values'],override))
                                 for r in RANKS if r in post['submitted'])
                if event['genuine_revision']:
                    genuine += 1
                    semantic_returns += semantic in semantic_seen
                semantic_seen.add(semantic)
        check_severity = (repeated_units+noop_actions)/max(1,total_units+noop_actions)
        cycle_excess = max(0,semantic_returns-BEHAVIOR['allowed_semantic_returns'])
        cycle_severity = cycle_excess/max(1,genuine)
        prose = long_prose_repeat(raw)
        parsed = extract_final_content(raw)
        unique_seven = bool(parsed['json_object_valid'] and isinstance(parsed['parsed_answer'],dict)
                            and set(parsed['parsed_answer']) == set(RANKS))
        failure = bool(not report['trace_valid'] or not unique_seven)
        severity = max(float(failure),check_severity,prose['severity'],cycle_severity)
        assert 0 <= severity <= 1
        return dict(B=severity, failure_flag=failure, unique_complete_sevenrank_final=unique_seven,
            repeat_check_or_noop_ratio=check_severity, repeated_check_task_units=repeated_units,
            all_check_task_units=total_units, noop_actions=noop_actions,
            prose=prose, semantic_revisits=semantic_returns,
            allowed_semantic_returns=BEHAVIOR['allowed_semantic_returns'],
            excess_semantic_revisits=cycle_excess, cycle_ratio=cycle_severity,
            genuine_revision_count=genuine, protocol_flags=report['protocol_flags'],
            cost=BEHAVIOR['lambda_behavior']*severity, definition_revision=REVISION)

    def score(self, raw, cid, image_id=None, **unused):
        report = super().score(raw, cid, image_id)
        behavior = self.behavior(raw, report, int(cid), image_id)
        content_task = report['task_reward']
        task_leaf = bool(report['leaf_correct'] and behavior['unique_complete_sevenrank_final'])
        task_hca = bool(report['hca_correct'] and behavior['unique_complete_sevenrank_final'])
        task = float(task_leaf)+float(task_hca)
        reward = task-behavior['cost']
        # There are no intermediate actor bonuses or D spans in this method.
        report.update(total_reward=reward, terminal_reward=reward,
            content_task_reward=content_task,content_leaf_correct=report['leaf_correct'],
            content_hca_correct=report['hca_correct'],task_reward=task,
            task_leaf_correct=task_leaf,task_hca_correct=task_hca,
            behavior=behavior, behavior_cost=behavior['cost'], action_cost=behavior['cost'],
            costs={'bounded_behavior':behavior['cost']},
            cost_counts={'unified_failure':int(behavior['failure_flag'])},
            reward_sequence=[0.]*len(report['ledger'])+[reward],
            returns_to_go=[reward]*(len(report['ledger'])+1),
            phi_final=0., phi_before_settlement=0., no_phi_bonus=True,
            no_revision_charge=True,no_false_keep_charge=True,
            revision=REVISION, fix_or_tag_count_bonus=False)
        report['terminal_settlement'] = dict(kind='terminal_settlement',
            leaf_reward=float(task_leaf),hca_reward=float(task_hca),
            event_cost=behavior['cost'],reward=reward)
        return report


def materialized_bags(plan):
    bags = plan.get('static_bags', plan.get('paired_bags'))
    if not isinstance(bags,list) or len(bags) != 240 or any('rows' not in b for b in bags):
        raise ValueError('Require exactly240 fully materialized static bags with rows')
    if plan.get('dynamic_confusion_enabled') is True:
        raise ValueError('Dynamic confusion is not part of the static-bag method')
    return bags


def completion_state(done, total, stop_after=None):
    if not 0 <= done <= total:
        raise ValueError('Invalid completed update count')
    if done == total:
        return dict(state='complete',save_final=True,save_greedy=False,paused=False)
    if stop_after is not None and done >= stop_after:
        return dict(state='paused_for_greedy_check',save_final=False,save_greedy=True,paused=True)
    return dict(state='running',save_final=False,save_greedy=False,paused=False)
