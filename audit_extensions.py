"""Core statistical identities and reference-table comparisons. No PyTorch or dataset required."""
import argparse
import csv
import importlib.util
import itertools
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
SEL=ROOT/'selection' if (ROOT/'selection/src/common.py').exists() else ROOT
ROUTE=ROOT/'routing'
BN=ROOT/'branch_bn'
sys.path[:0]=[str(SEL/'src'),str(ROUTE),str(BN)]

def compare(old,new):
    """Verify row identities and all numeric columns, including conditional bootstrap endpoints."""
    def read(p):
        with p.open(encoding='utf-8-sig',newline='') as f:
            return list(csv.reader(f))
    paths=sorted(old.glob('*.csv'))
    assert paths,old
    n=0
    for path in paths:
        a=read(path)
        b=read(new/path.name)
        assert len(a)==len(b) and a[0]==b[0],path.name
        for i,(u,v) in enumerate(zip(a,b)):
            assert len(u)==len(v), (path.name,i)
            for j,(r,t) in enumerate(zip(u,v)):
                if r!=t:
                    try:
                        ok=np.isclose(float(r),float(t),atol=1.e-7,rtol=1.e-7)
                    except ValueError:
                        ok=False
                    assert ok,(path.name,i,j,r,t)
        n+=len(a)-1
    print('PASS',old.parent.parent.name,'|',len(paths),'CSV files,',n,'rows',flush=True)

def check():
    from summarize import effects
    from common import ALL
    from stats_bn import effects as bn_effects
    from statistics_routes import by_class, derive, arrays
    from recovery import selfcheck
    selfcheck()
    # On four examples the gate gets two otherwise interchangeable alternatives right.
    ka=np.array([1,1,0,0],bool)
    kb=np.array([1,0,1,0],bool)
    gate=ka[None,:]
    h=np.ones((1,len(ALL),4),dtype=bool)
    h[:,ALL.index('hard_SB')]=ka
    h[:,ALL.index('hard_SA')]=kb
    h[:,ALL.index('hard_SAFA'),0]=False
    pr,mech,_=effects(h,gate,np.array([True]),'hard')
    assert pr['gate'].item()==75 and pr['fixed'].item()==50
    assert mech['same_candidate'].item()==12.5 and mech['cross_candidate'].item()==0.
    perm=np.array(list(itertools.permutations(ka)))
    np.testing.assert_allclose(100.*np.where(perm,ka,kb).mean(),pr['shuffle'][0])
    np.testing.assert_allclose(mech['net_enrichment'][0],-12.5)
    rng=np.random.default_rng(741)
    y=np.repeat(np.arange(10),4)
    key=lambda:rng.uniform(size=(3,len(y)))>.5
    a,b,p=key(),key(),key()
    z=dict(y=y,choice=p,actions=np.stack([a,b],axis=1),hit=np.stack([key(),key(),np.where(p,a,b)],axis=1),
        fixed=np.array([False,True,True]),act_ce=np.zeros((3,2,len(y))))
    m=arrays(z);cp,_=by_class(y,m)
    for j in range(3):
        exact=[]
        for i in range(10):
            ix=y==i
            g=np.array(list(itertools.permutations(p[j,ix])))
            exact.append(np.where(g,a[j,ix],b[j,ix]).mean())
        np.testing.assert_allclose(cp[j],np.mean(exact))
    flat=derive({k:v.mean(1) for k,v in m.items()},cp)
    np.testing.assert_allclose(flat['G_minus_I'],flat['gate_only']-flat['identity_only'])
    # A zero intervention has exactly zero incremental contribution for both contrasts.
    hit=rng.normal(size=(3,2,2,4,70))>0
    diff=bn_effects(hit[:,:,[0,0,0,0,1]])
    for k in ('off','on'):
        assert not diff['D_BN-minus-D',k].any()
        np.testing.assert_array_equal(diff['J-minus-D',k],diff['J-minus-D_BN',k])
    print('PASS route orientation, exhaustive gate permutations, conditional event rates and paired BN identity')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',nargs=2,type=Path)
    args=parser.parse_args()
    if args.compare:compare(*args.compare)
    else:check()
