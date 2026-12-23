"""Replay the difference in paired gains and the two BN-only swaps from compact hits."""
from pathlib import Path
import csv
import argparse
import numpy as np

HERE=Path(__file__).resolve().parent
MODES=['D','D_post','D_BN','D_BN_old','J']
SEEDS=[23,41,67]
MASKS='HZLS'
def load(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def effects(hit):
    normal={name:hit[:,:,i].astype('float64') for i,name in enumerate(MODES)}
    for plus,minus in [('J','D'),('D_BN','D'),('J','D_BN'),('D_post','D'),
                       ('D_BN','D_post'),('D_BN_old','D_BN'),('D_BN_old','D')]:
        normal[plus+'-minus-'+minus]=normal[plus]-normal[minus]
    d={}
    for name,x in normal.items():
        for i,k in enumerate(MASKS):d[name,k]=x[:,:,i]
        d[name,'off']=d[name,'Z']-d[name,'H']
        d[name,'on']=d[name,'S']-d[name,'L']
        d[name,'on_minus_off']=d[name,'on']-d[name,'off']
    for k in (*MASKS,'off','on','on_minus_off'):
        np.testing.assert_array_equal(d['J-minus-D',k],d['D_BN-minus-D',k]+d['J-minus-D_BN',k])
        np.testing.assert_array_equal(d['D_BN-minus-D',k],d['D_BN-minus-D_post',k]+d['D_post-minus-D',k])
    return d

def bootstrap(contrasts,y,draws=2000):
    # Reuse the paired image draws from the main study (src/analyze.py).
    rng=np.random.default_rng(2026122323)
    n=len(y);k=n//10
    ix=np.concatenate([np.flatnonzero(y==i) for i in range(10)])
    assert np.array_equal(y[ix],np.repeat(np.arange(10),k))
    a=np.stack([v.mean((0,1))[ix]*100 for v in contrasts.values()])
    records=[]
    for start in range(0,draws,80):
        size=min(draws-start,80)
        w=rng.multinomial(k,np.full(k,1./k),size=(size,10)).reshape(size,-1)
        records.append((w.astype(float)@a.T)/n)
    return np.percentile(np.concatenate(records),[2.5,97.5],axis=0).T

def analyze(folder,out,split,main=None):
    data=load(folder/f'{split}.npz');h=data['hit'];y=data['y']
    assert list(data['seeds'])==SEEDS and list(data['order'])==MODES
    assert list(data['masks'])==list(MASKS)
    n=10000 if split=='test' else 5000
    assert h.shape==(3,2,5,4,n) and data['ce'].shape==h.shape[:-1]
    assert h.dtype==bool and (np.bincount(y)==n//10).all()
    if main:
        prev=load(main/f'{split}.npz')
        np.testing.assert_array_equal(prev['y'],y)
        np.testing.assert_array_equal(prev['correct'],h[:,:,[0,4]])
    e=effects(h)
    bounds=bootstrap(e,y)
    overall=[];by=[]
    for i,((name,k),z) in enumerate(e.items()):
        v=z.mean(2)*100.;s=v.mean(1)
        overall.append(dict(split=split,comparison=name,condition=k,mean=s.mean(),seed23=s[0],
                            seed41=s[1],seed67=s[2],parentA=v[:,0].mean(),parentB=v[:,1].mean(),
                            lo=bounds[i,0],hi=bounds[i,1]))
        if k in ('off','on') and name in ('J-minus-D','D_BN-minus-D','J-minus-D_BN'):
            print(split,k,name,round(float(s.mean()),4),s.round(3),flush=True)
        for j,seed in enumerate(SEEDS):
            for t,g in enumerate('AB'):
                by.append(dict(split=split,comparison=name,condition=k,seed=seed,parent=g,estimate=v[j,t]))
    aux=[]
    for i,name in enumerate(MODES):
        for k,key in enumerate(MASKS):
            z=data['ce'][:,:,i,k].mean(1)
            aux.append(dict(split=split,mode=name,mask=key,ce=z.mean(),seed23=z[0],seed41=z[1],seed67=z[2]))
    save(out/f'{split}_bn.csv',overall)
    save(out/f'{split}_by_parent.csv',by)
    save(out/f'{split}_ce.csv',aux)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--compact',type=Path,default=HERE/'records/compact')
    ap.add_argument('--out',type=Path,default=HERE/'tables')
    ap.add_argument('--main',type=Path,help='Compare original D and J hits to the preceding main study.')
    args=ap.parse_args()
    for split in ['validation','test']:analyze(args.compact,args.out,split,args.main)
