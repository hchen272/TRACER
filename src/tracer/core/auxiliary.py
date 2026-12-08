# Adapted from the original TRACER experiment source; see docs/method.md.
"""Model-side auxiliary VJPs for contextual, bidirectional BPL.

No optimizer is called here. Scalar probes are detached only to compute exact
chain-rule coefficients; every contributing image-conditioned score is then
recomputed with gradients before the single enclosing optimizer update.
"""
from __future__ import annotations

import hashlib
import math
import time

from .context_mask import verified_branch_mask
from .context_fork import (
    bidirectional_value_and_coefficients, safe_negative_candidate,
)
from .action_utils import rank_probe

CORE = ('order', 'family', 'genus', 'species')


def buffers(params, torch):
    return [torch.zeros_like(p, dtype=torch.float32) for _, p in params]


def add_vjp(loss, params, destination, torch, retain_graph=False):
    gradients = torch.autograd.grad(loss, [p for _, p in params],
                                    allow_unused=True, retain_graph=retain_graph)
    square = 0.
    for accumulator, gradient in zip(destination, gradients):
        if gradient is not None:
            if not bool(torch.isfinite(gradient).all()):
                raise RuntimeError('Nonfinite image-conditioned auxiliary gradient')
            value = gradient.detach().float()
            accumulator.add_(value)
            square += float(value.square().sum())
    return math.sqrt(square)


def geometry(params, main, branch_a, branch_n, path, torch, name=None, lf=None,
             assign=True):
    values = dict(main=main, context_a=branch_a, context_n=branch_n,
                  fork=[a+n for a,n in zip(branch_a,branch_n)], path=path)
    values['auxiliary'] = [a+n+p for a,n,p in zip(branch_a,branch_n,path)]
    values['combined'] = [m+a for m,a in zip(main,values['auxiliary'])]
    if name is not None: values['path_name'] = name
    if lf is not None: values['path_lf'] = lf
    flat = {k:torch.cat([v.detach().float().reshape(-1) for v in group])
            for k,group in values.items()}
    norms = {k:float(v.norm()) for k,v in flat.items()}
    if not all(math.isfinite(v) for v in norms.values()):
        raise RuntimeError('Nonfinite combined gradient')
    result = {k+'_grad_norm':v for k,v in norms.items()}
    for left,right in [('fork','main'),('path','main'),('fork','path'),
                       ('context_a','context_n'),('auxiliary','main')]:
        divisor=norms[left]*norms[right]
        result[left+'_'+right+'_cosine']=(float(torch.dot(flat[left],flat[right]))/divisor
                                            if divisor>0 else None)
    result.update(fork_weighted_grad_norm=norms['fork'],path_weighted_grad_norm=norms['path'],
                  fork_scale=1.,path_scale=1.,
                  aux_to_main_ratio=norms['auxiliary']/norms['main'] if norms['main'] else None,
                  gradient_combination='joint_no_auxiliary_cap',
                  auxiliary_gradient_cap_enabled=False,global_clip_limit=1.)
    if assign:
        for (_,parameter),gradient in zip(params,values['combined']):
            parameter.grad=gradient.to(parameter.dtype)
    return result


def auxiliary_gradients(*, params, policy, rows, records, relations, scorer,
                        tokenizer, xs, inputs, selected_logprobs, torch,
                        coefficient=.1, path_coefficient=.1, margin=.2,
                        split_path_diagnostic=False, progress=None):
    """Average eight actor trajectories, each with the frozen relation weights."""
    if len(records)!=8:
        raise ValueError('The auxiliary actor average must retain exactly eight trajectories')
    row_by_id={r['image_id']:r for r in rows}
    specifications={}
    comparisons=[]
    field_inputs={}
    checks=[]
    native=fallback=mask_tokens=0
    def register(row, tail_ids, mask, temperature, kind, prefix_ids=()):
        ids=tuple(int(v) for v in tail_ids); chosen=tuple(i for i,v in enumerate(mask) if v)
        if not ids or not chosen: raise ValueError('Empty scored value')
        prefix=tuple(int(v) for v in prefix_ids)
        # Key includes the actual language condition, target IDs and temperature.
        key=(kind,int(row['image_id']),prefix,ids,float(temperature))
        if key not in specifications:
            if kind.startswith('short:'):
                rank=kind.split(':',1)[1]
                cache_key=(row['image_id'],rank)
                if cache_key not in field_inputs:field_inputs[cache_key]=inputs(row,rank_probe(rank))
                x=field_inputs[cache_key]
            else:
                x=dict(xs[row['image_id']])
                if prefix:
                    context=torch.tensor(prefix,device=x['input_ids'].device,dtype=x['input_ids'].dtype)
                    x['input_ids']=torch.cat([x['input_ids'],context[None]],dim=1)
                    x['attention_mask']=torch.ones_like(x['input_ids'])
            specifications[key]=dict(row=row,x=x,tail=torch.tensor(ids,device=x['input_ids'].device,dtype=torch.long),
                selected=set(),temperature=temperature,a={},n={},kind=kind)
        specifications[key]['selected'].update(chosen)
        return key,chosen
    def short(row,rank,label):
        ids=tokenizer.encode(label+'\n',add_special_tokens=False)
        if len(ids)<2 or ids[-1]!=198:raise RuntimeError('Original name+LF boundary changed')
        return register(row,ids,[True]*len(ids),1.,'short:'+rank)
    for record in (records if coefficient else ()):
        actor=row_by_id[record['image_id']]
        for relation in relations:
            negative=relation['n'];rank=relation['rank']
            try:
                mask=verified_branch_mask(record['raw_answer'],record['generated_ids'],tokenizer,
                    scorer,actor['class_id'],actor['image_id'],rank)
                candidate=safe_negative_candidate(record['raw_answer'],record['generated_ids'],tokenizer,
                    scorer,actor['class_id'],actor['image_id'],rank,relation['N'],negative['known_targets'])
            except (ValueError,TypeError,KeyError) as exc:
                # Malformed sampled text receives the original label supervision;
                # it must not interrupt the remaining fixed bag schedule.
                mask=dict(selected_tokens=0,reason='sampled_text_boundary:'+str(exc))
                candidate=dict(valid=False,reason=mask['reason'])
            usable=bool(mask['selected_tokens'] and candidate.get('valid'))
            if usable:
                native+=1;mask_tokens+=mask['selected_tokens']
                aown=register(actor,record['generated_ids'],mask['mask'],.8,'native_A')
                aneg=register(negative,record['generated_ids'],mask['mask'],.8,'native_A')
                nn=register(negative,candidate['candidate_tail_ids'],candidate['candidate_value_mask'],
                            .8,'native_N',candidate['prefix_ids'])
                nown=register(actor,candidate['candidate_tail_ids'],candidate['candidate_value_mask'],
                              .8,'native_N',candidate['prefix_ids'])
            else:
                fallback+=1
                aown=short(actor,rank,relation['A']);aneg=short(negative,rank,relation['A'])
                nn=short(negative,rank,relation['N']);nown=short(actor,rank,relation['N'])
            comparisons.append(dict(actor_image_id=actor['image_id'],sample=record['sample'],
                negative_image_id=negative['image_id'],negative_role=relation['role'],rank=rank,
                relation_weight=relation['weight'],native=usable,refs=[aown,aneg,nn,nown],
                fallback_reason=None if usable else (candidate.get('reason') or mask.get('reason') or 'empty_A_mask'),
                mask_tokens=mask['selected_tokens'],candidate_metadata=candidate.get('metadata',{})))
    policy.eval()
    score_cache={};readout_difference=0.
    own_records={(int(r['image_id']),tuple(r['generated_ids'])):r for r in records}
    for number,(key,spec) in enumerate(specifications.items()):
        chosen=sorted(spec['selected'])
        with torch.no_grad():lp=selected_logprobs(policy,spec['x'],spec['tail'],chosen,spec['temperature'])
        if len(lp)!=len(chosen):raise RuntimeError('Selected score alignment changed')
        own=own_records.get((int(spec['row']['image_id']),tuple(spec['tail'].tolist())))
        if spec['kind']=='native_A' and own is not None and 'old_logprobs' in own:
            expected=torch.tensor([own['old_logprobs'][j] for j in chosen],device=lp.device)
            difference=float((lp.detach().float()-expected).abs().max())
            readout_difference=max(readout_difference,difference)
            if difference>.02:raise RuntimeError('Selected/full causal log-probability mismatch')
        score_cache[key]=dict(zip(chosen,lp.detach().float().cpu().tolist()))
        if progress and number%12==0:progress(stage='context_score_probe',auxiliary_probe_done=number,
                                             auxiliary_probe_total=len(specifications))
    fork_loss=loss_a=loss_n=0.
    def scalar(ref):
        key,chosen=ref
        return sum(score_cache[key][j] for j in chosen)/len(chosen)
    for comparison in comparisons:
        scores=[scalar(ref) for ref in comparison['refs']]
        value,coefficients,gaps=bidirectional_value_and_coefficients(scores,
            relation_weight=comparison['relation_weight'],actor_records=8,margin=margin,coefficient=coefficient)
        if not (coefficients[0]<=0 and coefficients[1]>=0 and coefficients[2]<=0 and coefficients[3]>=0):
            raise RuntimeError('Bidirectional label gradient signs changed')
        if not any(abs(coefficients[j])>0 for j in (1,2)):
            raise RuntimeError('Negative image has no branch coefficient')
        fork_loss+=value
        # Stable scalar softplus, purely for unweighted diagnostic reporting.
        phi=lambda v:max(v,0.)+math.log1p(math.exp(-abs(v)))
        weight=comparison['relation_weight']/8/2
        loss_a+=weight*phi(margin-gaps[0]);loss_n+=weight*phi(margin-gaps[1])
        for index,(ref,c) in enumerate(zip(comparison['refs'],coefficients)):
            key,chosen=ref;bucket=specifications[key]['a' if index<2 else 'n']
            for j in chosen:bucket[j]=bucket.get(j,0.)+c/len(chosen)
        checks.append({k:v for k,v in comparison.items() if k!='refs'} |
                      dict(scores=scores,score_coefficients=coefficients,gaps=gaps,
                           matched_grad_nonpositive=True,mismatched_grad_nonnegative=True))
    branch_a=buffers(params,torch);branch_n=buffers(params,torch)
    negative_vjps=[]
    policy.train()
    for number,(key,spec) in enumerate(specifications.items()):
        chosen=sorted(spec['selected'])
        lp=selected_logprobs(policy,spec['x'],spec['tail'],chosen,spec['temperature'])
        av=torch.tensor([spec['a'].get(j,0.) for j in chosen],device=lp.device,dtype=torch.float32)
        nv=torch.tensor([spec['n'].get(j,0.) for j in chosen],device=lp.device,dtype=torch.float32)
        has_a=bool((av!=0).any());has_n=bool((nv!=0).any())
        if has_a:
            norm=add_vjp((lp*av).sum(),params,branch_a,torch,retain_graph=has_n)
            if spec['row']['role'] in ('T_neg','V_neg'):
                negative_vjps.append(dict(image_id=spec['row']['image_id'],side='A',vjp_grad_norm=norm))
        if has_n:
            norm=add_vjp((lp*nv).sum(),params,branch_n,torch)
            if spec['row']['role'] in ('T_neg','V_neg'):
                negative_vjps.append(dict(image_id=spec['row']['image_id'],side='N',vjp_grad_norm=norm))
        if progress and number%12==0:progress(stage='context_bidirectional_backward',
                                             auxiliary_vjp_done=number,auxiliary_vjp_total=len(specifications))
    if coefficient and (not negative_vjps or any(not math.isfinite(v['vjp_grad_norm']) or v['vjp_grad_norm']<=0 for v in negative_vjps)):
        raise RuntimeError('Negative conditioned label VJP is detached or nonfinite')
    path=buffers(params,torch)
    name=buffers(params,torch) if split_path_diagnostic else None
    lf=buffers(params,torch) if split_path_diagnostic else None
    path_loss=path_name_loss=path_lf_loss=0.;path_names=path_fields=0
    unique={row['image_id']:row for row in rows}
    for row in (unique.values() if path_coefficient else ()):
        known={r:v for r,v in row['known_targets'].items() if r in CORE and v is not None}
        for rank,value in known.items():
            key,unused=short(row,rank,value);spec=specifications[key]
            lp=selected_logprobs(policy,spec['x'],spec['tail'],list(range(len(spec['tail']))),1.)
            weight=1/(len(unique)*len(known));full=-weight*lp.mean()
            names=-weight*lp[:-1].sum()/len(lp);last=-weight*lp[-1]/len(lp)
            path_loss+=float(full.detach());path_name_loss+=float(names.detach());path_lf_loss+=float(last.detach())
            add_vjp(path_coefficient*full,params,path,torch,retain_graph=split_path_diagnostic)
            if split_path_diagnostic:
                add_vjp(path_coefficient*names,params,name,torch,retain_graph=True)
                add_vjp(path_coefficient*last,params,lf,torch)
            path_names+=len(lp)-1;path_fields+=1
    return dict(branch_a=branch_a,branch_n=branch_n,path=path,path_name=name,path_lf=lf,
        metrics=dict(fork_loss=fork_loss,branch_loss=fork_loss,context_a_loss=loss_a,context_n_loss=loss_n,
            path_loss=path_loss,path_name_loss=path_name_loss,path_lf_loss=path_lf_loss,
            native_context_count=native,fallback_context_count=fallback,total_context_relations=len(comparisons),
            branch_mask_tokens=mask_tokens,negative_gradient_checks_passed=bool(coefficient),
            negative_response_requires_grad=True,context_negative_logp_enabled=True,
            negative_field_forward_differentiable=True,negative_generation_calls=0,
            path_fields=path_fields,path_unique_images=len(unique),path_name_token_count=path_names,
            path_lf_token_count=path_fields,path_target_lf_excluded_count=0,
            unique_field_score_count=len(specifications),valid_fork_triplets=len(relations)),
        receipt=dict(comparisons=checks,negative_vjps=negative_vjps,
                     path_boundary='complete name plus LF',no_auxiliary_cap=True,
                     selected_full_readout_max_difference=readout_difference))
