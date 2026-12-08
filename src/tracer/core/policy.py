"""Original fixed-normalizer policy/reference objective and bag utilities."""

def policy_reference_terms(new, old, reference, advantage, torch, beta=.02):
    if new.shape != old.shape or new.shape != reference.shape or new.shape != advantage.shape:
        raise ValueError('Policy/reference/advantage shapes differ')
    ratio=(new-old).exp()
    pg=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).sum()/8192
    delta=reference-new
    kl=(ratio*(delta.exp()-delta-1.)).sum()/8192
    return pg+beta*kl,pg,kl


def capture_gradients(params, torch):
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for _,p in params]



def fork_triplets(bag):
    by={r['role']:r for r in bag['rows']};a,p=by['anchor'],by['T_pos'];result=[]
    for relation in bag['negative_relations']:
        if not relation.get('unique_comparison',True) or relation['weight']<=0:continue
        n=by[relation['role']];rank=relation['first_fork']
        A,N=a['known_targets'].get(rank),n['known_targets'].get(rank)
        if A is None or N is None or p['known_targets'].get(rank)!=A or A.casefold()==N.casefold():
            raise ValueError('Invalid fixed first-fork targets')
        result.append(dict(a=a,p=p,n=n,rank=rank,A=A,N=N,role=relation['role'],weight=relation['weight']))
    return result

