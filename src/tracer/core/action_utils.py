# Adapted from the original TRACER experiment source; see docs/method.md.
"""Pure CPU logic for singlepass117_actionpair; no model imports."""
from __future__ import annotations
import hashlib
import math

from .actions import RANKS, validate_completion, canonical_comparator, trace_from_prefix

REVISION = 'singlepass117_actionpair_signedD_loo_fork_v1'
CORE_RANKS = ('order', 'family', 'genus', 'species')


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big') % (2**31-1)


def reverse_chain_diagnostic(trace, required_ranks=tuple(reversed(RANKS[:-1]))):
    """Report checks after tentative/latest species; never a tag-count reward."""
    required=list(required_ranks)
    if len(set(required))!=len(required) or any(r not in RANKS[:-1] for r in required):
        raise ValueError('Invalid required reverse-chain ranks')
    species=[i for i,e in enumerate(trace['events']) if e['rank']=='species' and e['kind'] in ('taxon_detection','taxon_revision')]
    result={'required_ranks':required,'species_event_indices':species,'diagnostic_only':True}
    for name,anchor in [('first_species',species[0] if species else None),('latest_species',species[-1] if species else None)]:
        checks=[e for e in trace['events'][(anchor+1 if anchor is not None else len(trace['events'])):] if e['kind']=='taxon_check']
        cursor=0;matched=[]
        for e in checks:
            if cursor<len(required) and e['rank']==required[cursor]:
                matched.append(e['event_index']);cursor+=1
        result[name]=dict(anchor_index=anchor,complete=anchor is not None and cursor==len(required),
            matched_event_indices=matched,matched_ranks=required[:cursor],
            check_ranks=[e['rank'] for e in checks],check_verdicts=[e['payload']['verdict'] for e in checks])
    return result


def terminal_score(raw, class_id, scorer, check_cost=.005, revision_cost=.005,
                   required_reverse_ranks=tuple(reversed(RANKS[:-1]))):
    content = scorer.score(raw, class_id)
    trace = validate_completion(raw)
    # Reuse frozen identity/name resolution, not the old ancestor-shaped reward.
    content_valid = not content['invalid']
    leaf = bool(content_valid and content['leaf_correct'])
    hca = bool(content_valid and content['hca_correct'])
    stats = trace['action_stats']
    costs = check_cost*stats['check_count'] + revision_cost*stats['changed_revision_count']
    return dict(total_reward=float(leaf)+float(hca)-costs, leaf_correct=leaf, hca_correct=hca,
                task_reward=float(leaf)+float(hca), action_cost=costs,
                content=content, trace=trace, revision=REVISION,
                trace_valid=trace['valid'], fix_or_tag_count_bonus=False,
                reverse_chain=reverse_chain_diagnostic(trace,required_reverse_ranks))


def loo(values):
    if len(values) < 2 or not all(math.isfinite(float(x)) for x in values):
        raise ValueError('LOO requires at least two finite returns')
    total = sum(values)
    return [float(x)-(total-x)/(len(values)-1) for x in values]


def signed_difference(actual, comparator):
    if len(actual) != len(comparator) or not actual:
        raise ValueError('Actual/comparator need the same positive fixed M')
    differences = [float(a)-float(b) for a,b in zip(actual, comparator)]
    if not all(math.isfinite(x) for x in differences):
        raise ValueError('Nonfinite branch score')
    mean = sum(differences)/len(differences)
    variance = sum((x-mean)**2 for x in differences)/(len(differences)-1) if len(differences)>1 else None
    return dict(value=mean, differences=differences, sample_variance=variance,
                standard_error=math.sqrt(variance/len(differences)) if variance is not None else None,
                mean_centered=False, M=len(differences))


def assign_credit(length, global_advantage, span=None, local_credit=None):
    values = [float(global_advantage)]*length
    if span is not None:
        start,end=span
        if not 0 <= start < end <= length or local_credit is None:
            raise ValueError('Invalid macro token span')
        values[start:end] = [float(local_credit)]*(end-start)
    return values


def selection_plan(update, image_id, seed=42):
    # All choices are made before generating the current image's G4. The slots
    # cover initial O/F/G/S and later checks without post-hoc outcome selection.
    return dict(rollout_index=stable_seed(seed,update,image_id,'rollout')%4,
                macro_index=3+stable_seed(seed,update,image_id,'macro')%7,
                selected_before_sampling=True)


def token_boundary(raw, ids, tokenizer, offset):
    """Exact original-ID boundary, allowing trailing whitespace but no claims."""
    kw=dict(skip_special_tokens=True,clean_up_tokenization_spaces=False)
    if tokenizer.decode(ids,**kw) != raw:
        raise ValueError('Saved raw does not decode from original IDs')
    target=raw[:offset];lo,hi=0,len(ids)
    while lo<hi:
        mid=(lo+hi)//2
        if tokenizer.decode(ids[:mid],**kw).startswith(target):hi=mid
        else:lo=mid+1
    decoded=tokenizer.decode(ids[:lo],**kw)
    if not decoded.startswith(target) or decoded[offset:].strip():
        raise ValueError('No safe original-token event boundary')
    return lo


def selected_macro(raw, ids, tokenizer, macro_index):
    trace=validate_completion(raw)
    if macro_index >= len(trace['events']):
        return dict(eligible=False,reason='scheduled_macro_not_present')
    event=trace['events'][macro_index]
    try:
        start=token_boundary(raw,ids,tokenizer,event['macro_start'])
        end=token_boundary(raw,ids,tokenizer,event['macro_end'])
        prefix=tokenizer.decode(ids[:start],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        before=trace_from_prefix(prefix)
        if not before['valid']:
            return dict(eligible=False,reason='invalid_pre_action_state',errors=before['errors'])
        if start>=end:
            raise ValueError('empty token macro')
        comparator=canonical_comparator(before['state'])
        return dict(eligible=True,token_start=start,token_end=end,event=event,
                    pre_state=before['state'],comparator=comparator,
                    prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest())
    except ValueError as exc:
        return dict(eligible=False,reason=str(exc))


def known_targets(scorer, class_id):
    cl=scorer.classes[int(class_id)]
    # Keep the original full CUB leaf scope. Reference taxa can be one-to-many;
    # do not silently assign a modern Latin species to a historical class.
    result={r:cl['labels'][r] for r in ('order','family','genus') if cl['rank_mask'].get(r) and cl['labels'].get(r)}
    result['species']=cl['class_name']
    return result


def first_divergence(scorer, a_class, n_class):
    if int(a_class)==int(n_class):return None
    a,n=known_targets(scorer,a_class),known_targets(scorer,n_class)
    for rank in CORE_RANKS:
        if rank not in a or rank not in n:return None
        if a[rank].strip().casefold()!=n[rank].strip().casefold():return rank
    return None


def triplets(rows, scorer):
    byrole={r['role']:r for r in rows}
    if set(byrole)!={'anchor','T_pos','T_neg','V_neg'}:
        raise ValueError('Require one anchor, T_pos, T_neg and V_neg')
    a,p=byrole['anchor'],byrole['T_pos']
    if int(a['class_id'])!=int(p['class_id']) or int(a['image_id'])==int(p['image_id']):
        raise ValueError('Positive must be a different image of the same species')
    result=[]
    for role in ('T_neg','V_neg'):
        n=byrole[role]
        if int(n['class_id'])==int(a['class_id']):raise ValueError('Negative shares the anchor species')
        rank=first_divergence(scorer,a['class_id'],n['class_id'])
        if rank:
            result.append(dict(anchor=a,positive=p,negative=n,rank=rank,
                anchor_value=known_targets(scorer,a['class_id'])[rank],
                negative_value=known_targets(scorer,n['class_id'])[rank],negative_role=role))
    return result


def rank_probe(rank):
    if rank not in CORE_RANKS:raise ValueError('Only nonconstant active ranks are field probes')
    return ('Identify the organism in this image at the '+rank+' rank. '
            'Return only one complete taxon name followed by a newline. Do not provide other ranks or reasoning.')


def softplus(x):
    return max(x,0.)+math.log1p(math.exp(-abs(x)))


def fork_value(scores, margin):
    """Six differentiable scores in the actual torch path; float CPU analogue."""
    aa,ap,an,nn,na,np=scores
    return sum(softplus(margin-gap) for gap in (aa-an,ap-an,nn-na,nn-np))/4
