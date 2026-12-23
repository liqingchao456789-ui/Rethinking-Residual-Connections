"""Offline replay of per-image comparisons. No neural networks needed for 'replay'."""
from common import *
from scipy.special import logsumexp
import argparse
LEVEL=('hard','mild')
def logs(z,y):
    a=z.astype('float64')
    yi=np.arange(len(y))
    true=a[yi,y].copy()
    ce=logsumexp(a,axis=1)-true
    a[yi,y]=-np.inf
    return ce,true-a.max(axis=1)

def export(split):
    from selector import predict
    lock=get(CHECK/'locked.json');check_hashes(lock['files'])
    rows=[];dd={}; detail=[]
    for i,(s,t) in enumerate(ORDER):
        check_hashes(get(CHECK/f'forward_{s}_{split}.json')['files'])
        h=load(featfile(s,split));y=h['y'];mt=load(fname(s,t,split))
        assert list(mt['keys'])==ALL
        rec=lock['choices'][i];assert (rec['seed'],rec['tag'])==(s,t)
        model=load(OUT/f'{s}_{t}_gate.npz')
        choose=predict(h['x'],model,rec['candidate'])
        # Use the same frozen selector at both attenuation levels.
        hits=mt['logits'].argmax(2)==y[None]
        assert (i==0 or np.array_equal(label,y))
        label=y
        dd.setdefault('hit',[]).append(hits)
        dd.setdefault('gate',[]).append(choose)
        dd.setdefault('fixed',[]).append(rec['fixed']=='A')
        ces=[];ms=[];rr=[]
        for j,k in enumerate(ALL):
            ce,m=logs(mt['logits'][j],y)
            ces.append(ce);ms.append(m);rr.append(mt['rms'][j])
            rows.append(dict(split=split,seed=s,tag=t,cell=k,acc=100*hits[j].mean(),ce=ce.mean(),
                             true_margin=m.mean(),rms=mt['rms'][j].mean(dtype='float64')))
        for j,level in enumerate(LEVEL):
            a=ALL.index(level+'_SB');b=ALL.index(level+'_SA')
            pred=mt['logits'][[a,b]].argmax(2)
            za,zb=mt['logits'][a],mt['logits'][b]
            for name,pr in [('A',1.),('B',0.),('fixed',float(rec['fixed']=='A')),('random',.5),('shuffle',choose.mean()),('gate',choose)]:
                prob=np.broadcast_to(pr,choose.shape).astype('float64')
                w=lambda v:(prob*v[a]+(1-prob)*v[b]).mean()
                detail.append(dict(split=split,seed=s,tag=t,level=level,policy=name,acc=100*w(hits),
                                   ce=w(ces),true_margin=w(ms),rms=w(rr)))
        # Only the 17 mean statistics are needed to replay magnitude comparisons.
        dd.setdefault('means',[]).append(np.array([[float(np.mean(u,dtype=np.float64)) for u in item] for item in (ces,ms,rr)]))
    folder=ROOT/'compact'
    store(folder/(split+'.npz'),**{k:np.array(v) for k,v in dd.items()},y=label.astype(np.uint8),order=np.array(ALL))
    csvout(TAB/(split+'_cell_metrics.csv'),rows);csvout(TAB/(split+'_decision_metrics.csv'),detail)

def pct(m):return 100*np.mean(m,axis=-1)
def cond(m,b):return 100*((m&b).sum(axis=-1)/np.maximum(b.sum(axis=-1),1))

def effects(h,g,fixed,level):
    """Return vectors, one entry per checkpoint. Inference decisions are made for all images."""
    gethit=lambda k:h[:,ALL.index(level+'_'+k)]
    base=h[:,0]
    ka,kb=gethit('SB'),gethit('SA') # keeping A deletes B
    active=ka^kb
    picked=np.where(g,ka,kb)
    fixedhit=np.where(fixed[:,None],ka,kb)
    p=g.mean(axis=1,keepdims=True)
    shuffle=p*ka+(1-p)*kb
    rnd=.5*ka+.5*kb
    assert np.all(picked<= (ka|kb)) and np.all(picked>=(ka&kb))
    rat=cond(picked,active)
    pc=dict(full=pct(base),keepA=pct(ka),keepB=pct(kb),fixed=pct(fixedhit),even=pct(rnd),
            shuffle=pct(shuffle),gate=pct(picked),oracle=pct(ka|kb),p_keepA=pct(g),
            only_A=pct(ka&~kb),only_B=pct(kb&~ka),both=pct(ka&kb),neither=pct(~ka&~kb),
            disagreement=pct(active),select_acc=rat,
            balanced=.5*(cond(g,ka&~kb)+cond(~g,kb&~ka)),
            fixed_on_disagree=cond(fixedhit,active),regain=pct(picked&~fixedhit),lost=pct(~picked&fixedhit))
    pairs=dict(gate_fixed=pc['gate']-pc['fixed'],gate_shuffle=pc['gate']-pc['shuffle'],
               gate_full=pc['gate']-pc['full'],oracle_full=pc['oracle']-pc['full'],oracle_fixed=pc['oracle']-pc['fixed'])
    pc.update(pairs)
    np.testing.assert_allclose(pc['gate_fixed'],pc['regain']-pc['lost'],atol=1e-10)
    np.testing.assert_allclose(pc['gate'],pc['both']+pc['disagreement']*pc['select_acc']/100,atol=1e-10)
    # Candidate: correct at base and after either single change, incorrect after both.
    cand={}; other={};panel={}
    for drop in 'AB':
        a=gethit('S'+drop)
        for flip in 'AB':
            b=gethit('F'+flip); ab=gethit('S'+drop+'F'+flip)
            cell=drop+flip
            eligible=a&b
            cand[cell]=a&b&~ab
            other[cell]=~a&~b
            panel[cell]=dict(skip_only_error=cond(~a,base),branch_only_error=cond(~b,base),
                combined_error=cond(~ab,base),single_survival=cond(eligible,base),
                candidate=cond(cand[cell],base),candidate_if_survived=cond(~ab,eligible&base),
                both_single_hurt=cond(other[cell],base),skip_only_hurt=cond(~a&b,base),
                branch_only_hurt=cond(a&~b,base),all_preserve=cond(a&b&ab,base),
                acc_interaction=100*((~ab).astype(float)-(~a).astype(float)-(~b).astype(float)+(~base).astype(float)).mean(axis=-1))
    table={}
    for k in panel['AA']:
        table['same_'+k]=.5*(panel['AA'][k]+panel['BB'][k])
        table['cross_'+k]=.5*(panel['AB'][k]+panel['BA'][k])
        table['excess_'+k]=table['same_'+k]-table['cross_'+k]
    for typ,dA,dB in [('same','AA','BB'),('cross','AB','BA')]:
        # g is True means B deleted. Compare to uniformly permuted decisions, exact expectation.
        ca,cb=cand[dA],cand[dB]
        v=np.where(g,cb,ca);z=p*cb+(1-p)*ca
        table[typ+'_chosen']=cond(v,base)
        table[typ+'_permuted']=100*(z*base).sum(1)/base.sum(1)
        table[typ+'_enrichment']=table[typ+'_chosen']-table[typ+'_permuted']
        table[typ+'_discordant_enrichment']=100*((v-z)*base*active).sum(1)/(base&active).sum(1)
        table[typ+'_concordant_enrichment']=100*((v-z)*base*ka*kb).sum(1)/(base&ka&kb).sum(1)
    for k in ['enrichment','discordant_enrichment','concordant_enrichment']:
        table['net_'+k]=table['same_'+k]-table['cross_'+k]
    return pc,table,panel

def bootstrap(y,h,g,fx,level,b=2000):
    """All six models share the same resampled images. Re-estimate the gate prevalence per replicate."""
    n=len(y)
    base=h[:,0]
    ix=lambda c:h[:,ALL.index(level+'_'+c)]
    a,bk=ix('SB'),ix('SA')
    target=np.where(g,a,bk)
    fix=np.where(fx[:,None],a,bk)
    discord=a^bk
    cands={(l,r):(ix('S'+l)&ix('F'+r)&~ix('S'+l+'F'+r)) for l in 'AB' for r in 'AB'}
    mA,mB,cA,cB=[cands[p] for p in [('A','A'),('B','B'),('A','B'),('B','A')]]
    prog=[a,bk,target,fix,base,g,a|bk,discord,discord&target,base&mA,base&mB,base&cA,base&cB,
          base&np.where(g,mB,mA),base&np.where(g,cB,cA)]
    matrix=np.ascontiguousarray(np.vstack(prog).T,dtype=np.float64)
    assert matrix.shape==(n,len(prog)*len(ORDER))
    rng=np.random.default_rng(2026122401)
    idx=[np.flatnonzero(y==i) for i in range(10)]
    out={}
    for start in range(0,b,80):
        sz=min(80,b-start)
        sam=np.concatenate([rng.choice(z,size=(sz,len(z))) for z in idx],axis=1)
        w=np.bincount((sam+np.arange(sz)[:,None]*n).ravel(),minlength=sz*n).reshape(sz,n).astype(np.float64)/n
        v=(w@matrix).reshape(sz,len(prog),len(ORDER)).transpose(1,0,2)
        aa,bb,u,f,r,p,oracle,conf,use,ma,mb,ca,cb,sm,sc=v
        same=(ma+mb)/2/r;other=(ca+cb)/2/r
        d=dict(full=r,gate=u,fixed=f,shuffle=aa*p+bb*(1-p),oracle=oracle,select_acc=use/conf,
            gate_fixed=u-f,gate_shuffle=u-(aa*p+bb*(1-p)),gate_full=u-r,oracle_full=oracle-r,
            same_candidate=same,cross_candidate=other,excess_candidate=same-other,
            same_enrichment=(sm-p*mb-(1-p)*ma)/r,cross_enrichment=(sc-p*cb-(1-p)*ca)/r)
        d['net_enrichment']=d['same_enrichment']-d['cross_enrichment']
        for k,val in d.items():out.setdefault(k,[]).append(100*val.mean(1))
    return {k:np.percentile(np.concatenate(v),[2.5,97.5]) for k,v in out.items()}

def summary(folder,split,to):
    d=load(folder/(split+'.npz'))
    y,h,g,f=d['y'],d['hit'],d['gate'],d['fixed']
    assert list(d['order'])==ALL and h.shape==(6,len(ALL),len(y))
    assert g.shape==(6,len(y)) and f.shape==(6,) and all(q.dtype==bool for q in [g,h,f])
    assert np.array_equal(np.bincount(y),np.repeat(len(y)//10,10))
    combined=[];raw=[];cases=[];stats=[]
    for idx,j in enumerate(ALL):
        stats.append(dict(split=split,cell=j,acc=h[:,idx].mean()*100,
                         ce=d['means'][:,0,idx].mean(),mean_margin=d['means'][:,1,idx].mean(),
                         output_RMS=d['means'][:,2,idx].mean()))
    for level in LEVEL:
        pr,ev,pan=effects(h,g,f,level)
        ci=bootstrap(y,h,g,f,level)
        for family,data in [('choice',pr),('mechanism',ev)]:
            for k,x in data.items():
                lo,hi=ci.get(k,('',''))
                combined.append(dict(split=split,level=level,analysis=family,metric=k,mean=x.mean(),
                    seed23=x[:2].mean(),seed41=x[2:4].mean(),seed67=x[4:].mean(),lo=lo,hi=hi))
                for j,(s,t) in enumerate(ORDER):
                    raw.append(dict(split=split,level=level,analysis=family,seed=s,tag=t,metric=k,value=x[j]))
        for k,v in pan.items():
            for j,(s,t) in enumerate(ORDER):
                cases.append(dict(split=split,level=level,seed=s,tag=t,skip_drop=k[0],F_drop=k[1],
                                  **{m:r[j] for m,r in v.items()}))
        for i in range(6):
            for k in pan:
                vals=pan[k]
                tot=sum(vals[j][i] for j in ['both_single_hurt','skip_only_hurt','branch_only_hurt','candidate','all_preserve'])
                assert abs(tot-100)<1e-8
        print(split,level,{k:round(q.mean(),4) for k,q in {**pr,**ev}.items() if k in ['gate','fixed','full','oracle','gate_fixed','gate_shuffle','select_acc','balanced','same_candidate','cross_candidate','excess_candidate','same_enrichment','net_enrichment']},flush=True)
    for k,v in [('summary',combined),('by_model',raw),('pairs',cases),('interventions',stats)]:csvout(to/f'{split}_{k}.csv',v)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('export','replay','both'))
    parser.add_argument('--compact',type=Path,default=ROOT/'compact')
    parser.add_argument('--out',type=Path,default=TAB)
    parser.add_argument('--split',choices=['validation','test','all'],default='all')
    a=parser.parse_args()
    for split in (['validation','test'] if a.split=='all' else [a.split]):
        if a.mode in ['export','both']:export(split)
        if a.mode in ['replay','both']:summary(a.compact,split,a.out)
if __name__=='__main__':main()
