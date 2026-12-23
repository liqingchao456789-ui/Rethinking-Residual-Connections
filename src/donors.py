"""Balanced, paired image permutations for two inference-only interventions."""
import numpy as np

SEED=2026122301
KINDS=('cross','same')
SITES=('F','skip')
LEVELS=(100,25,50,75)

def build_maps(y):
    # Each class is permuted once per sweep. Avoid repeats across both sites,
    # including fixed points. Repair any collisions by valid random swaps.
    n=len(y)
    groups=[np.where(y==c)[0] for c in range(10)]
    assert n==5000 and all(len(g)==500 for g in groups)
    used=np.eye(n,dtype=bool)
    banks={}
    for site_id,site in enumerate(SITES):
        for kind_id,kind in enumerate(KINDS):
            rng=np.random.default_rng([SEED,site_id,kind_id])
            idx=np.empty((36,n),np.int32)
            for b in range(4):
                order=rng.permutation(10)
                shifts=rng.permutation(np.arange(1,10))
                for j,step in enumerate(shifts):
                    row=idx[9*b+j]
                    for ci,c in enumerate(order):
                        d=order[(ci+step)%10] if kind=='cross' else c
                        src=groups[c]
                        alt=rng.permutation(groups[d])
                        for k in np.flatnonzero(used[src,alt]):
                            if not used[src[k],alt[k]]:continue
                            allowed=~used[src[k],alt]&~used[src,alt[k]]
                            z=rng.choice(np.flatnonzero(allowed))
                            alt[k],alt[z]=alt[z],alt[k]
                        assert not used[src,alt].any()
                        used[src,alt]=True
                        row[src]=alt
            banks[site+'_'+kind]=idx
    check_maps(y,banks)
    return banks

def check_maps(y,banks):
    allids=np.arange(len(y))
    mats=[]
    for site in SITES:
        for kind in KINDS:
            a=banks[site+'_'+kind]
            assert a.shape==(36,5000)
            assert np.all(np.sort(a,axis=1)==allids)
            assert np.all(a!=allids)
            if kind=='same':
                assert np.all(y[a]==y[None,:])
            else:
                assert np.all(y[a]!=y[None,:])
                for j in range(0,36,9):
                    # Every target sees all nine other classes exactly once.
                    z=np.vstack([y,y[a[j:j+9]]])
                    assert np.all(np.sort(z,axis=0)==np.arange(10)[:,None])
            mats.append(a)
    assert np.all(np.diff(np.sort(np.concatenate(mats),axis=0),axis=0)>0)
