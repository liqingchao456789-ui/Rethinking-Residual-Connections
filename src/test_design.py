"""Balanced, disjoint donor maps for the fixed final check. No model training."""
import numpy as np
def maps(y):
    n=len(y)
    assert n==10000 and np.all(np.bincount(y)==1000)
    members=np.stack([np.flatnonzero(y==i) for i in range(10)])
    rng=np.random.default_rng(2026122309)
    # Randomize all within-class orderings, then permute separately per
    # (recipient class, donor class, site). Each mapping is a full permutation.
    p=np.stack([rng.permutation(ids) for ids in members])
    outputs={k:np.full((9,n),-1,dtype=np.int32) for k in ('skip','F')}
    order=rng.permutation(10)
    for j,shift in enumerate(rng.permutation(np.arange(1,10))):
        for i,klass in enumerate(order):
            rc=p[klass];tg=p[order[(i+shift)%10]]
            vals=rng.permutation(tg)
            # Independent uniform matching with no coincident image for a recipient.
            alt=rng.permutation(tg)
            while np.any(alt==vals):alt=rng.permutation(tg)
            outputs['skip'][j,rc]=vals
            outputs['F'][j,rc]=alt
    for ids in outputs.values():
        assert ids.shape==(9,n) and np.all(np.sort(ids,axis=1)==np.arange(n))
        assert np.all(np.sort(np.vstack([y,y[ids]]),axis=0)==np.arange(10)[:,None])
    assert np.all(np.diff(np.sort(np.vstack(list(outputs.values())),axis=0),axis=0)>0)
    return outputs
def group_ids(y,log_odds):
    assert len(y)==10000
    ix=np.lexsort((np.arange(len(y)),log_odds,y)).reshape(100,100)
    assert (y[ix]==np.arange(100)[:,None]//10).all()
    return ix
