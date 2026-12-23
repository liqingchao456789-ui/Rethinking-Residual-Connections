"""Replay routing effects, train/test gaps and held-out channel reconstruction on a CPU."""
from pathlib import Path
import argparse, csv, json, hashlib
import numpy as np
from recovery import REP, summarize_errors

HERE=Path(__file__).resolve().parent
SEEDS=(23,41,67)
ARMS='IFG'
SETS=('train','validation','test')

def load(path):
    with np.load(path,allow_pickle=False) as p:return {k:p[k] for k in p.files}
def write(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def arrays(data):
    i,f,g=data['hit'].transpose(1,0,2)
    a,b=data['actions'][:,:2].transpose(1,0,2)
    c=data['choice'];y=data['y']
    assert np.array_equal(g,np.where(c,a,b))
    ca,cb=data['act_ce'].astype('float64').transpose(1,0,2)
    m=dict(I=i,F=f,G=g,keepA=a,keepB=b,frequency_A=c,opposite=np.where(c,b,a),
           forced=np.where(data['fixed'][:,None],a,b),oracle=a|b,disagreement=a^b,
           gate_only=g&~i,identity_only=i&~g,loss_A=ca,loss_B=cb,loss_G=np.where(c,ca,cb))
    if data['actions'].shape[1]==6:
        aa,ab,ba,bb=data['actions'][:,2:].transpose(1,0,2)
        # First letter = retained group at the shortcut. Second = ablated group at F's input.
        m.update(drop_skipped=np.where(c,ab,ba),drop_retained=np.where(c,aa,bb),
                 opposite_drop_skipped=np.where(c,ba,ab),opposite_drop_retained=np.where(c,bb,aa))
    return m

def derive(m,class_perm):
    p=m['frequency_A'];g=m['G']
    shuffle=p*m['keepA']+(1.-p)*m['keepB']
    result={k:v for k,v in m.items() if not k.startswith('loss_')}
    result.update(shuffle=shuffle,class_shuffle=class_perm,G_minus_I=g-m['I'],G_minus_F=g-m['F'],
        F_minus_I=m['F']-m['I'],G_minus_shuffle=g-shuffle,G_minus_class_shuffle=g-class_perm,
        G_minus_forced=g-m['forced'],oracle_minus_G=m['oracle']-g,G_minus_opposite=g-m['opposite'])
    if 'drop_skipped' in m:
        result.update(cost_skipped=g-m['drop_skipped'],cost_retained=g-m['drop_retained'],
          skipped_minus_retained=m['drop_retained']-m['drop_skipped'],
          opposite_cost_skipped=m['opposite']-m['opposite_drop_skipped'],
          opposite_cost_retained=m['opposite']-m['opposite_drop_retained'])
    return result

def by_class(y,m):
    out=[]
    cp=np.zeros(m['I'].shape[0])
    for j in range(10):
        idx=y==j
        a,b,p,g,i,f=[m[k][:,idx].mean(1) for k in ('keepA','keepB','frequency_A','G','I','F')]
        perm=a*p+b*(1.-p)
        cp+=perm*idx.mean()
        for r,s in enumerate(SEEDS):
            out.append(dict(seed=s,label=j,n=int(idx.sum()),I=100*i[r],F=100*f[r],G=100*g[r],
                            frequency_A=100*p[r],class_shuffle=100*perm[r],delta=100*(g[r]-perm[r])))
    return cp,out

def draw(y,m,b=2000):
    """One image resample for all models. Recompute choice frequencies inside each draw."""
    rng=np.random.default_rng(2026122401)
    n=len(y);K=len(SEEDS)
    ids=[np.flatnonzero(y==k) for k in range(10)]
    d=np.ascontiguousarray(np.vstack(list(m.values())).T,dtype='float64')
    prior=np.empty(len(y));dparts=np.ascontiguousarray(np.vstack([m[k] for k in ('keepA','keepB','frequency_A')]).T,dtype='float64')
    allstats={}
    for it in range(0,b,80):
        q=min(b-it,80)
        w=np.empty((q,n),'float64')
        cp=np.zeros((q,K))
        for k,g in enumerate(ids):
            j=len(g)
            src=rng.integers(0,j,size=(q,j))
            weights=np.bincount((src+np.arange(q)[:,None]*j).ravel(),minlength=q*j).reshape(q,j)/j
            w[:,g]=weights*(j/n)
            a,bb,p=(weights@dparts[g]).reshape(q,3,K).transpose(1,0,2)
            cp+=(a*p+bb*(1.-p))*(j/n)
        mu=dict(zip(m,(w@d).reshape(q,len(m),K).transpose(1,0,2)))
        for k,x in derive(mu,cp).items():
            allstats.setdefault(k,[]).append(x.mean(1)*100.)
    return {k:np.percentile(np.concatenate(v),[2.5,97.5]) for k,v in allstats.items()}

def row(split,key,values,interval=('','')):
    v=np.array(values,dtype=float).reshape(3)
    return dict(split=split,metric=key,mean=v.mean(),seed23=v[0],seed41=v[1],seed67=v[2],
                lo=interval[0],hi=interval[1])

def recovery(d,split):
    assert d['recovery'].shape==(3,3,2,2,3,len(d['y']))
    vals=[]
    for i,s in enumerate(SEEDS):
        for col,arm in enumerate(ARMS):
            for j,rep in enumerate(REP):
                err=d['recovery'][i,col,j]
                choice=d['choice'][i] if arm=='G' else np.ones(len(d['y']),bool)
                order=summarize_errors(err,choice)
                for label,v in order.items():
                    if label not in ('balanced','retain_A','retain_B') and arm=='I':continue
                    if label in ('permuted','policy_minus_permuted') and arm=='F':continue
                    vals.append(dict(split=split,seed=s,arm=arm,scale=rep,policy=label,**v))
    return vals

def check_training(folder):
    # Hash of epoch/order/augmentation triples, using exactly the training script convention.
    rows=read(folder/'training.csv')
    desc=json.loads((folder/'run_summary.json').read_text(encoding='utf-8'))
    assert len(rows)==900 and len(desc)==9
    for seed in SEEDS:
        plans=[];init=[];groups=[]
        for arm in ARMS:
            name=f'{seed}_{arm}';cfg=desc[name]['configuration']
            assert cfg['arm']==arm and cfg['seed']==seed
            assert cfg['params']==1727962+32*(arm=='G')
            r=[a for a in rows if int(a['seed'])==seed and a['arm']==arm]
            assert [int(a['epoch']) for a in r]==list(range(1,101))
            v='\n'.join(','.join(a[k] for k in ('epoch','order','aug')) for a in r).encode()
            assert hashlib.sha256(v).hexdigest()==cfg['schedule']
            plans.append(cfg['schedule']);init.append(cfg['init']);groups.append(tuple(cfg['group_A']))
        assert len(set(init))==len(set(plans))==len(set(groups))==1

def compute(folder,out,draws=2000):
    check_training(folder)
    tables=[];raw=[];classes=[];recover=[];summ={};per_seed={}
    for subset in SETS:
        data=load(folder/f'{subset}.npz')
        n={'train':45000,'validation':5000,'test':10000}[subset]
        assert data['hit'].shape==(3,3,n)
        assert tuple(data['seeds'])==SEEDS and ''.join(data['arms'])==ARMS
        assert np.array_equal(np.bincount(data['y']),np.full(10,n//10))
        if subset=='validation':
            fx=(data['actions'][:,0].sum(1)>=data['actions'][:,1].sum(1))
            assert np.array_equal(fx,data['fixed'])
        if subset=='test':assert np.array_equal(fx,data['fixed'])
        m=arrays(data);cp,crows=by_class(data['y'],m)
        classes.extend(dict(split=subset,**r) for r in crows)
        v={k:t.mean(1) for k,t in m.items()}
        s=derive(v,cp)
        np.testing.assert_allclose(s['G_minus_I'],s['gate_only']-s['identity_only'],atol=1.e-10)
        np.testing.assert_allclose(s['G']+s['opposite'],s['keepA']+s['keepB'],atol=1.e-10)
        np.testing.assert_allclose(v['loss_G'],data['ce'][:,2],atol=1.e-6)
        limits=draw(data['y'],m,draws) if subset!='train' and draws else {}
        for k,b in s.items():
            tables.append(row(subset,k,100*b,limits.get(k,('',''))))
        for i,seed in enumerate(SEEDS):
            for k,arm in enumerate(ARMS):
                rx,rs,rf,ry=data['rms'][i,k]
                raw.append(dict(split=subset,seed=seed,arm=arm,n=n,acc=100*v[arm][i],ce=data['ce'][i,k],
                                x_rms=rx,skip_rms=rs,branch_rms=rf,output_rms=ry,
                                pA=100*v['frequency_A'][i] if arm=='G' else ('100' if arm=='F' else ''),
                                val_forced=('A' if data['fixed'][i] else 'B') if arm=='G' else ''))
        if subset!='train':recover+=recovery(data,subset)
        summ[subset]={k:t*100 for k,t in s.items()}
        print(subset,{k:round(float(t.mean()),4) for k,t in summ[subset].items()
            if k in ['I','F','G','G_minus_I','G_minus_F','G_minus_shuffle','G_minus_class_shuffle','frequency_A']},flush=True)
    for k in ['I','F','G','G_minus_I','G_minus_F','F_minus_I']:
        tables.append(row('gap',k,summ['train'][k]-summ['test'][k]))
    rec_summary=[]
    for subgroup in sorted({(r['split'],r['arm'],r['scale'],r['policy']) for r in recover}):
        rows=[r for r in recover if tuple(r[k] for k in ('split','arm','scale','policy'))==subgroup]
        assert [r['seed'] for r in rows]==list(SEEDS)
        for key in list(rows[0])[5:]:
            rec_summary.append(dict(arm=subgroup[1],scale=subgroup[2],policy=subgroup[3],
                **row(subgroup[0],key,[r[key] for r in rows])))
    for name,rows in [('routes',tables),('accuracy',raw),('by_class',classes),
                      ('recovery',recover),('recovery_summary',rec_summary)]:
        write(out/f'{name}.csv',rows)
    return tables

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compact',type=Path,default=HERE/'replayed/compact')
    p.add_argument('--out',type=Path,default=HERE/'tables')
    args=p.parse_args()
    compute(args.compact,args.out)
