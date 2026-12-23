"""Frozen-network comparisons with paired additive score counterfactuals."""
from common import *
import argparse

ORDER9=[(s,t) for s in SEEDS for t in ('BASE',)+TAGS]
CELLS4=['AA','AB','BA','BB']

def export(split):
    from baseline import source,output
    from selector import predict
    lock=get(CHECK/'base_locked.json')
    check_hashes(lock['files'])
    ref=load(ROOT/'compact'/f'{split}.npz')
    chosen={(m['seed'],m['tag'],m['level']):m for m in lock['choices']}
    results=[]
    for s,t in ORDER9:
        check_hashes(get(CHECK/f'base_{s}_{split}.json')['files'])
        check_hashes(get(CHECK/f'forward_{s}_{split}.json')['files'])
        r=load(source(s,t,split));x=load(featfile(s,split))
        y=x['y'];np.testing.assert_array_equal(y,ref['y'])
        assert list(r['keys'])==ALL
        z=r['logits'].astype('float64')
        h=z.argmax(-1)==y[None]
        if t!='BASE':np.testing.assert_array_equal(h,ref['hit'][ORDER.index((s,t))])
        pred=[];fx=[];null=[]
        for lv in LEVELS:
            if (s,t,lv) in chosen:
                info=chosen[s,t,lv]
                p=predict(x['x'],load(output(s,t,lv)),info['candidate'])
                f=info['fixed']=='A'
            else:
                assert t!='BASE' and lv=='hard'
                i=ORDER.index((s,t));p=ref['gate'][i];f=ref['fixed'][i]
            getz=lambda cell:z[ALL.index(lv+'_'+cell)]
            zh=[getz('S'+g)+getz('F'+j)-z[0] for g,j in CELLS4]
            null.append(np.stack(zh).argmax(-1)==y[None])
            pred.append(p);fx.append(f)
        results.append(dict(hit=h,add=null,gate=pred,fix=fx))
    store(ROOT/'compact'/f'{split}_paired.npz',y=y.astype('uint8'),keys=np.array(ALL),
          **{k:np.stack([d[k] for d in results]) for k in results[0]})

def arrays(r,level):
    z=lambda k:r['hit'][:,ALL.index(level+'_'+k)]
    b=r['hit'][:,0];ci=list(LEVELS).index(level)
    a,c=z('SB'),z('SA')
    p=r['gate'][:,ci];fix=r['fix'][:,ci,None]
    choice=np.where(p,a,c)
    vals=dict(full=b,A=a,B=c,fixed=np.where(fix,a,c),decision=p,
              gate=choice,oracle=a|c,discord=a^c,picked=choice&(a^c))
    part={}
    for k,(i,j) in enumerate(CELLS4):
        eligible=b&z('S'+i)&z('F'+j)
        real=eligible&~z('S'+i+'F'+j)
        null=eligible&~r['add'][:,ci,k]
        part[i+j]=dict(actual=real,additive=null,shared=real&null,actual_only=real&~null,additive_only=~real&null)
    for name,left,right in [('same','AA','BB'),('cross','AB','BA')]:
        for key in part[left]:
            # First index specifies which group was suppressed at the shortcut.
            u,v=part[left][key],part[right][key]
            vals[name+'_'+key]=(u.astype(float)+v)/2.
            if key=='actual':
                vals[name+'_selected']=np.where(p,v,u)
                vals[name+'_dropB']=v
                vals[name+'_dropA']=u
    return vals

def stats(v):
    a,b,p,full=[v[k] for k in ['A','B','decision','full']]
    shuffle=a*p+b*(1.-p)
    u={k:v[k] for k in ('full','fixed','gate','oracle','discord','A','B','decision')}
    u.update(shuffle=shuffle,gate_fixed=v['gate']-v['fixed'],gate_shuffle=v['gate']-shuffle,
             gate_full=v['gate']-full,choice_rate=v['picked']/v['discord'])
    for key in ['actual','additive','shared','actual_only','additive_only']:
        u['same_'+key]=v['same_'+key]/full
        u['cross_'+key]=v['cross_'+key]/full
        u['excess_'+key]=(v['same_'+key]-v['cross_'+key])/full
    u['beyond_additive']=u['excess_actual']-u['excess_additive']
    for k in ['same','cross']:
        u[k+'_enrichment']=(v[k+'_selected']-p*v[k+'_dropB']-(1.-p)*v[k+'_dropA'])/full
    u['net_enrichment']=u['same_enrichment']-u['cross_enrichment']
    return u

def paired_ci(vals,y,draws=2000):
    n=len(y);k=len(ORDER9)
    dat=np.ascontiguousarray(np.vstack(list(vals.values())).T,dtype=np.float64)
    rng=np.random.default_rng(2026122401)
    sets=[np.flatnonzero(y==j) for j in range(10)]
    acc={}
    for i in range(0,draws,80):
        q=min(80,draws-i)
        sample=np.concatenate([rng.choice(ix,(q,len(ix))) for ix in sets],axis=1)
        w=np.bincount((sample+np.arange(q)[:,None]*n).ravel(),minlength=q*n).reshape(q,n)/n
        draw=stats(dict(zip(vals,(w@dat).reshape(q,len(vals),k).transpose(1,0,2))))
        for key,v in draw.items():
            acc.setdefault(key,[]).append(v)
    return {key:np.concatenate(v)*100. for key,v in acc.items()}

def summarize(folder,split,to):
    ref=load(folder/f'{split}.npz');r=load(folder/f'{split}_paired.npz')
    np.testing.assert_array_equal(r['y'],ref['y'])
    assert list(r['keys'])==ALL and r['add'].shape==(9,2,4,len(r['y']))
    np.testing.assert_array_equal(r['hit'].reshape(3,3,len(ALL),-1)[:,1:].reshape(6,len(ALL),-1),ref['hit'])
    by=[];means=[]
    for level in LEVELS:
        obs=arrays(r,level)
        raw=stats({k:x.mean(axis=1) for k,x in obs.items()})
        limits=paired_ci(obs,r['y'])
        for name,value in raw.items():
            for j,(s,t) in enumerate(ORDER9):
                by.append(dict(split=split,level=level,seed=s,tag=t,metric=name,value=value[j]*100.))
        for tag,idx in [('BASE',[0,3,6]),('L',[1,2,4,5,7,8])]:
            for k,v in raw.items():
                z=100.*v[idx].reshape(3,-1).mean(1)
                lo,hi=np.percentile(limits[k][:,idx].mean(1),[2.5,97.5])
                means.append(dict(split=split,level=level,family=tag,metric=k,mean=z.mean(),
                                  seed23=z[0],seed41=z[1],seed67=z[2],lo=lo,hi=hi))
            print(split,level,tag,{m:round(float(raw[m][idx].mean()*100),4) for m in
                ['full','fixed','gate','gate_fixed','gate_shuffle','excess_actual','excess_additive','beyond_additive','net_enrichment']},flush=True)
        for side in ('same','cross','excess'):
            for key in ('actual','additive'):
                np.testing.assert_allclose(raw[side+'_'+key],raw[side+'_'+key+'_only']+raw[side+'_shared'],atol=1e-12)
    csvout(to/f'{split}_paired.csv',means);csvout(to/f'{split}_paired_models.csv',by)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['export','both','replay'])
    ap.add_argument('--compact',type=Path,default=ROOT/'compact')
    ap.add_argument('--out',type=Path,default=TAB)
    ap.add_argument('--split',choices=['validation','test','all'],default='all')
    a=ap.parse_args()
    for s in (['validation','test'] if a.split=='all' else [a.split]):
        if a.mode in ['export','both']:export(s)
        if a.mode in ['replay','both']:summarize(a.compact,s,a.out)
