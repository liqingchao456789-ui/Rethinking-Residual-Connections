"""Compute paired factorial contrasts from image-level predictions. No PyTorch or training required.
Indexing order: seed, original channel block A/B, training D/J, mask H/Z/L/S, recipient.
Each donor sweep is averaged within image. Summaries never count repeated predictions as independent samples.
"""
from pathlib import Path
import sys,json,csv,hashlib,os
import numpy as np
from scipy.stats import rankdata
from decide import EFFECT,decide
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'tables';RES=ROOT/'results'
K='HZLS';M='DJ';G='AB'
NAMES={'H':'保持','Z':'移除','L':'新增','S':'切换'}
TERMS={**EFFECT,'switch':{'S':1,'H':-1},'remove_mean':{'S':.5,'Z':.5,'H':-.5,'L':-.5},
       'add_mean':{'S':.5,'Z':-.5,'H':-.5,'L':.5}}
LABEL={'remove_off':'另一组关闭时移除原组','remove_on':'另一组开启时移除原组',
       'add_kept':'保留原组时新增另一组','add_removed':'移除原组后新增另一组',
       'interaction':'交互作用','switch':'直接切换','remove_mean':'移除平均效应','add_mean':'新增平均效应'}
def load(p):return json.loads(p.read_text())
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rs):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader();w.writerows(rs)
def save(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def summary(z,y):
    z=z.astype(float)
    ok=100.*(z.argmax(1)==y)
    correct=z[np.arange(len(y)),y].copy()
    z[np.arange(len(y)),y]=-np.inf
    margin=correct-np.logaddexp.reduce(z,axis=1)
    return ok,np.logaddexp(0,-margin),margin
def con(arr,e):
    return sum(a*arr[...,K.index(k),:] for k,a in TERMS[e].items())
def measure_pair(folder,tag,site,role,y,acc,ce):
    measures={}
    for kind in ('cross','same'):
        a=np.load(folder/'raw'/('_'.join([tag,site,role,kind])+'.npz'))
        measures[kind]=acc-(a['pred']==y).mean(0)*100
        measures['ce_'+kind]=a['ce'].mean(0,dtype=float)-ce
    for pre in ('','ce_'):
        measures[pre+'excess']=measures[pre+'cross']-measures[pre+'same']
    return measures
def rankcorr(a,b):
    x=rankdata(a,axis=1);y=rankdata(b,axis=1)
    x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True)
    d=np.sqrt(np.sum(x*x,1)*np.sum(y*y,1))
    v=np.divide(np.sum(x*y,1),d,out=np.full(len(d),np.nan),where=d>0)
    assert np.isfinite(v).sum()>=98
    return float(np.nanmean(v))
def group_idx(y,margin,dep):
    n=len(y)//100
    idx=np.lexsort((np.arange(len(y)),margin,y)).reshape(100,n)
    assert (y[idx]==np.arange(100)[:,None]//10).all()
    tier=np.take_along_axis(idx,np.argsort(dep[idx],axis=1,kind='stable'),axis=1)
    side=round(n/3)
    return idx,tier[:,:side],tier[:,-side:]
def expand(sample):
    return {k:np.stack(v,0) for k,v in sample.items()}
def parse_seed(seed,split):
    d=RES/str(seed)/split
    meta=load(d/'complete.json')
    assert all(sha(d/f)==v for f,v in meta['files'].items())
    y=np.load(d/'bank.npz')['y']
    geom=[];atomic={};delta={};dependency=[];common=[]
    for i,g in enumerate(G):
        tag='P'+g+'H'
        acc0,ce0,margin=summary(np.load(d/(tag+'.npz'))['z'],y)
        x=measure_pair(d,tag,'skip','old',y,acc0,ce0)
        bins,lo,hi=group_idx(y,margin,x['ce_cross'])
        for j,m in enumerate(M):
            for z,k in enumerate(K):
                tag=m+g+k
                pack=np.load(d/(tag+'.npz'))
                acc,ce,_=summary(pack['z'],y)
                row={'acc':acc,'ce':ce}
                for role in ('old','other'):
                    met=measure_pair(d,tag,'F',role,y,acc,ce)
                    row.update({role+'_'+key:v for key,v in met.items()})
                    if m=='J' and split=='validation':
                        a=measure_pair(d,tag,'delta',role,y,acc,ce)
                        for key,v in a.items():
                            delta.setdefault(role+'_'+key,np.zeros((2,4,len(y))))[i,z]=v
                for metric in ['cross','same','excess','ce_cross','ce_same','ce_excess']:
                    row['specific_'+metric]=row['old_'+metric]-row['other_'+metric]
                for key,v in row.items():
                    atomic.setdefault(key,np.zeros((2,2,4,len(y))))[i,j,z]=v
                if 'geometry' in pack:
                    target,change,err,raw,post=pack['geometry'].sum(0)
                    geom.append(dict(seed=seed,origin=g,mask=k,target_squared=target,change_squared=change,
                         error_squared=err,pre_relu_reduction=100*(1-err/target),
                         relu_reduction=100*(1-post/raw),cosine=(target+change-err)/(2*np.sqrt(target*change))))
        if split=='validation':
            for name in ('cross','same','excess','ce_cross','ce_same','ce_excess'):
                delta.setdefault('specific_'+name,np.zeros((2,4,len(y))))[i]=delta['old_'+name][i]-delta['other_'+name][i]
        both=np.all(atomic['acc'][i]>0,axis=(0,1))
        for m in ['D','J','J-D']:
            def cur(k):
                v=atomic[k][i]
                return v[1]-v[0] if m=='J-D' else v[M.index(m)]
            for e in TERMS:
                for role in ('old','other'):
                    yce=con(cur(role+'_ce_cross'),e)
                    ydrop=con(cur(role+'_cross'),e)
                    rce=con(cur(role+'_ce_excess'),e)
                    rdrop=con(cur(role+'_excess'),e)
                    dependency.append(dict(seed=seed,origin=g,policy=m,effect=e,role=role,
                        rho=rankcorr(x['ce_cross'][bins],yce[bins]),low=ydrop[lo].mean(),high=ydrop[hi].mean(),
                        high_low=ydrop[hi].mean()-ydrop[lo].mean(),parent_drop=x['cross'].mean(),
                        rho_excess=rankcorr(x['ce_cross'][bins],rce[bins]),excess_high_low=rdrop[hi].mean()-rdrop[lo].mean(),
                        tier_n=int(hi.size),images=len(y)))
                common.append(dict(seed=seed,origin=g,policy=m,effect=e,n=int(both.sum()),
                                  old=con(cur('old_excess'),e)[both].mean(),
                                  other=con(cur('other_excess'),e)[both].mean(),
                                  specific=con(cur('specific_excess'),e)[both].mean()))
    return atomic,delta,y,dependency,geom,common
def stack_seeds(seeds,split):
    data=[];extras=[];labels=None;ds=[];gs=[];cs=[]
    for seed in seeds:
        raw,d,y,deps,geom,common=parse_seed(seed,split)
        if labels is not None:np.testing.assert_array_equal(y,labels)
        data.append(raw);extras.append(d);labels=y
        ds+=deps;gs+=geom;cs+=common
    def cat(rows):return {q:np.stack([r[q]for r in rows])for q in rows[0]}
    return cat(data),cat(extras),labels,ds,gs,cs
def compress(values):
    return {k:float(np.mean(v,dtype=float)) for k,v in values.items()}
def bootstrap(y,contrasts,rep=2000,initial=2026122323):
    # Same recipient indices in all models. Each class keeps its original number of images.
    rng=np.random.default_rng(initial)
    keys=list(contrasts)
    k=len(y)//10
    ix=np.concatenate([np.flatnonzero(y==c) for c in range(10)])
    assert (y[ix]==np.repeat(np.arange(10),k)).all()
    v=np.array([contrasts[t][ix] for t in keys],dtype=float)
    est=v.mean(1);samples=np.empty((rep,len(keys)))
    for lo in range(0,rep,80):
        size=min(rep-lo,80)
        w=rng.multinomial(k,np.full(k,1./k),size=(size,10)).reshape(size,-1)
        samples[lo:lo+size]=(w.astype(float)@v.T)/len(y)
    low,high=np.percentile(samples,[2.5,97.5],axis=0)
    return {q:[float(est[j]),float(low[j]),float(high[j])] for j,q in enumerate(keys)}
def condition_rows(raw,seeds):
    rows=[];effects=[]
    raw={name:a.mean(axis=-1) for name,a in raw.items()}
    plans=[(str(s),[i]) for i,s in enumerate(seeds)]+[('all',list(range(len(seeds))))]
    if len(seeds)>1:plans.append(('replication',list(range(1,len(seeds)))))
    for label,idx in plans:
        for i,g in enumerate('AB*'):
            a={k:v[idx].mean(0) for k,v in raw.items()}
            a={k:(v[i] if g!='*' else v.mean(0)) for k,v in a.items()}
            for m in ['D','J','J-D']:
                b={k:v[M.index(m)] if m!='J-D' else v[1]-v[0] for k,v in a.items()}
                for z,k in enumerate(K):
                    rows.append(dict(seed=label,origin=g,policy=m,mask=k,**{n:v[z] for n,v in b.items()}))
                for e in TERMS:
                    effects.append(dict(seed=label,origin=g,policy=m,effect=e,
                            **{n:float(con(v[:,None],e)[0]) for n,v in b.items()}))
    return rows,effects
def estimates(raw,delta,y,seeds):
    pool={}
    for name in ('acc','ce','old_excess','old_cross','old_same','old_ce_excess','other_excess','specific_excess'):
        arr=raw[name].mean((0,1))
        for m,v in zip(['D','J','J-D'],[arr[0],arr[1],arr[1]-arr[0]]):
            for k in K:pool[m+'|'+k+'|'+name]=v[K.index(k)]
            for e in TERMS:pool[m+'|'+e+'|'+name]=con(v,e)
    if delta:
        for name in ['old_excess','other_excess','specific_excess']:
            arr=delta[name].mean((0,1))
            for k in K:pool['delta|'+k+'|'+name]=arr[K.index(k)]
            for e in TERMS:pool['delta|'+e+'|'+name]=con(arr,e)
    if len(seeds)>1:
        for name in ['acc','old_excess','specific_excess']:
            arr=raw[name][1:].mean((0,1))
            for e in TERMS:pool['replication|'+e+'|'+name]=con(arr[1]-arr[0],e)
    ci=bootstrap(y,pool)
    return [dict(policy=k.split('|')[0],term=k.split('|')[1],metric=k.split('|')[2],mean=v[0],lo=v[1],hi=v[2])
             for k,v in ci.items()]
def translate(r):
    def n(d):return NAMES[d['mask']] if 'mask' in d else LABEL[d['effect']]
    return dict(种子=r['seed'],原直通组=r['origin'],训练方式=r['policy'],项目=n(r),
                准确率=r['acc'],交叉熵=r['ce'],原组异类降幅=r['old_cross'],原组同类降幅=r['old_same'],
                原组异类减同类=r['old_excess'],另一组异类降幅=r['other_cross'],另一组同类降幅=r['other_same'],
                另一组异类减同类=r['other_excess'],原组减另一组=r['specific_excess'],原组交叉熵异类减同类=r['old_ce_excess'])
def compute(seeds,split):
    folder=T/split
    if split=='test':assert set(load(ROOT/'frozen.json')['snapshots'])==set(map(str,seeds))
    plan=decide(RES/'23/validation')
    assert plan==load(RES/'23/validation/decision.json')
    if len(seeds)>1:assert seeds==[23,41,67] and plan['expand']
    raw,delta,y,assoc,geo,common=stack_seeds(seeds,split)
    rows,effects=condition_rows(raw,seeds)
    write(folder/'endpoints.csv',rows);write(folder/'effects.csv',effects)
    write(folder/'逐组结果.csv',[translate(r)for r in rows])
    write(folder/'因素分解.csv',[translate(r)for r in effects])
    write(folder/'dependence.csv',assoc)
    write(folder/'common_correct.csv',common)
    if geo:
        write(folder/'geometry.csv',geo)
        d=[]
        for t,s in enumerate(seeds):
            for i,g in enumerate(G):
                for j,k in enumerate(K):
                    d.append(dict(seed=s,origin=g,mask=k,**{name:v[t,i,j].mean()for name,v in delta.items()}))
        write(folder/'delta.csv',d)
    if split=='validation':
        for e,rec in plan['effects'].items():
            for k,g in [('A','A'),('B','B'),('mean','*')]:
                hit=next(r for r in effects if r['effect']==e and r['seed']=='23' and r['origin']==g and r['policy']=='J-D')
                assert abs(hit['old_excess']-rec[k])<1e-8
    # Pair the two models on the same natural images, separately for each gate.
    shifts=[];byclass=[]
    for t,s in enumerate(seeds):
        for i,g in enumerate(G):
            for j,k in enumerate(K):
                ok=raw['acc'][t,i,:,j]>0
                win=~ok[0]&ok[1];loss=ok[0]&~ok[1]
                shifts.append(dict(seed=s,origin=g,mask=k,both=int((ok[0]&ok[1]).sum()),neither=int((~ok[0]&~ok[1]).sum()),
                    gain=int(win.sum()),loss=int(loss.sum()),net=int(win.sum()-loss.sum()),change=(win.sum()-loss.sum())*100/len(y)))
                for label in range(10):
                    idx=y==label
                    row=dict(seed=s,origin=g,mask=k,label=label)
                    for name in ('acc','old_excess','other_excess','specific_excess'):
                        a,b=raw[name][t,i,:,j][:,idx].mean(-1)
                        row.update({name+'_D':a,name+'_J':b,name+'_change':b-a})
                    byclass.append(row)
    write(folder/'paired_hits.csv',shifts)
    write(folder/'per_class.csv',byclass)
    print(split,'starting paired image resampling',flush=True)
    ci=estimates(raw,delta,y,seeds)
    write(folder/'intervals.csv',ci)
    for a in ci:
        if a['policy']=='J-D' and a['metric']=='old_excess' and a['term'] in EFFECT:print(a,flush=True)
    save(folder/'summary.json',dict(seeds=seeds,split=split,n=len(y),decision=plan,
        measurements=rows,effects=effects,intervals=ci,results={str(s):sha(RES/str(s)/split/'complete.json') for s in seeds},
        paired_draws=2000,bootstrap_seed=2026122323))
if __name__=='__main__':compute(list(map(int,sys.argv[2:])),sys.argv[1])
