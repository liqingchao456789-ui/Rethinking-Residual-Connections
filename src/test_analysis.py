"""Fast reproducible mathematical checks of signs, paired indices, donor controls and the stopping rule."""
import tempfile,sys
from analyze import *
def run():
    rng=np.random.default_rng(987)
    y=rng.permutation(np.repeat(np.arange(10),10))
    raw={name:rng.normal(size=(3,2,2,4,len(y))) for name in ('acc','ce','old_excess','old_cross','old_same','old_ce_excess','other_excess','specific_excess')}
    rows,eff=condition_rows(raw,[23,41,67])
    ci=estimates(raw,{},y,[23,41,67])
    for v in ci:
        key='replication' if v['policy']=='replication' else 'all'
        policy='J-D' if key=='replication' else v['policy']
        t=next(r for r in rows+eff if r['seed']==key and r['origin']=='*' and r['policy']==policy and r.get('mask',r.get('effect'))==v['term'])
        assert abs(v['mean']-t[v['metric']])<1e-10
    for v in raw.values():
        for left,right in [('remove_off','add_removed'),('remove_on','add_kept'),('remove_mean','add_mean')]:
            np.testing.assert_allclose(con(v,left)+con(v,right),con(v,'switch'),atol=1e-14)
        np.testing.assert_allclose(con(v,'remove_on')-con(v,'remove_off'),con(v,'interaction'),atol=1e-14)
        np.testing.assert_allclose(con(v,'add_removed')-con(v,'add_kept'),con(v,'interaction'),atol=1e-14)
    qs=[(1,1,90,True),(1,-1,90,False),(-1,-1.1,91,True),(1,1,74,False),(.3,.2,90,False)]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'23'/'validation'
        for va,vb,floor,want in qs:
            arr=[]
            for g,val in zip('AB',(va,vb)):
                for k in K:
                    for pol in M:
                        for kind in ('cross','same'):
                            extra=float(pol=='J' and k=='Z'and kind=='cross')*val
                            arr.append(dict(seed=23,tag=pol+g+k,kind=kind,site='F',group='old',split='validation',normal=floor,drop=3+extra))
            write(p/'measures.csv',arr)
            assert decide(p)['expand']==want
    print(len(ci),'paired effect means checked, all identities and five decision examples passed')
if __name__=='__main__':run()
