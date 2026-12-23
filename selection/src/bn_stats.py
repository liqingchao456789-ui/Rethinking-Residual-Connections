"""Summarize calibration without treating the two initializations as independent seeds."""
from common import *
import argparse

def export(split):
    from selector import predict
    from calibrated import scores,gatefile
    from summarize import logs
    current=get(CHECK/'bn_locked.json')
    earlier=get(CHECK/'locked.json')
    check_hashes(current['files'])
    dat=[];item=[]
    for i,(s,t) in enumerate(ORDER):
        ph='dev' if split=='validation' else 'test'
        check_hashes(get(CHECK/f'bn_{s}_{ph}.json')['files'])
        h=load(featfile(s,split));info=current['decisions'][i]
        orig=earlier['choices'][i];x,y=h['x'],h['y']
        assert (info['seed'],info['tag'])==(s,t)
        raw=load(scores(s,t,split))
        assert list(raw['keys'])==['pooled_A','pooled_B','A','B','full']
        p=predict(x,load(gatefile(s,t)),info['candidate'])
        old=predict(x,load(OUT/f'{s}_{t}_gate.npz'),orig['candidate'])
        za,zb,zsa,zsb,zf=raw['z']
        fixed=info['fixed']=='A';sep=info['fixed_sep']=='A'
        for label,z in [('pooled_A',za),('pooled_B',zb),('full',zf),('separate_A',zsa),('separate_B',zsb),
            ('pooled_gate',np.where(p[:,None],za,zb)),('pooled_fixed',za if fixed else zb),
            ('pooled_transfer',np.where(old[:,None],za,zb)),('separate_fixed',zsa if sep else zsb)]:
            ce,mar=logs(z,y)
            item.append(dict(split=split,seed=s,tag=t,phase=label,acc=100*(z.argmax(1)==y).mean(),ce=ce.mean(),margin=mar.mean()))
        dat.append(dict(hit=raw['z'].argmax(2)==y[None],gate=p,transfer=old,fix=fixed,sepfix=sep))
    csvout(TAB/f'{split}_calibration_details.csv',item)
    store(ROOT/'compact'/f'{split}_bn.npz',**{k:np.stack([q[k] for q in dat]) for k in dat[0]},y=y.astype(np.uint8))

def panel(m):
    # Each m[key] is a matrix [weights, models] of sample means.
    a,b,p,f,o=(m[k] for k in ['a','b','p','fixed','full'])
    base=dict(full=o,pooled_A=a,pooled_B=b,pooled_fixed=f,pooled_equal=(a+b)/2,pooled_pA=p,
       pooled_shuffle=a*p+b*(1-p),pooled_gate=m['picked'],pooled_transfer=m['transfer'],
       pooled_oracle=m['oracle'],pooled_disagree=m['dis'],choice_rate=m['chose_right']/m['dis'],
       separate_A=m['sa'],separate_B=m['sb'],separate_fixed=m['sfx'],separate_oracle=m['sopt'])
    return dict(**base,gate_fixed=m['picked']-f,gate_shuffle=m['picked']-base['pooled_shuffle'],
      gate_full=m['picked']-o,oracle_full=m['oracle']-o,transfer_fixed=m['transfer']-f,
      transfer_shuffle=m['transfer']-a*m['op']-b*(1-m['op']),shared_recovery=f-m['prevfx'],
      full_vs_original=o-m['prevfull'],separate_vs_shared=m['sfx']-f,gate_vs_original=m['picked']-m['prevfull'])

def summarize(folder,split,to):
    c=load(folder/f'{split}_bn.npz');d=load(folder/f'{split}.npz')
    y=d['y'];n=len(y);np.testing.assert_array_equal(c['y'],y)
    a,b,sa,sb,full=c['hit'].transpose(1,0,2)
    u=c['gate'];old=c['transfer'];assert np.array_equal(old,d['gate'])
    pf=d['fixed']
    res=dict(a=a,b=b,fixed=np.where(c['fix'][:,None],a,b),oracle=a|b,full=full,p=u,op=old,
      picked=np.where(u,a,b),transfer=np.where(old,a,b),sa=sa,sb=sb,
      sfx=np.where(c['sepfix'][:,None],sa,sb),sopt=sa|sb,dis=a^b,chose_right=np.where(u,a,b)&(a^b),
      prevfx=np.where(pf[:,None],d['hit'][:,ALL.index('hard_SB')],d['hit'][:,ALL.index('hard_SA')]),
      prevfull=d['hit'][:,0])
    data=np.ascontiguousarray(np.vstack(list(res.values())).T,dtype='float64')
    obs=panel({k:x.mean(1) for k,x in res.items()})
    rng=np.random.default_rng(2026122401)
    ids=[np.flatnonzero(y==i) for i in range(10)]
    draws={}
    for i in range(25):
        x=np.concatenate([rng.choice(ix,size=(80,len(ix))) for ix in ids],axis=1)
        w=np.bincount((x+np.arange(80)[:,None]*n).ravel(),minlength=80*n).reshape(80,n).astype('float64')/n
        batch=(w@data).reshape(80,len(res),6).transpose(1,0,2)
        draw=panel(dict(zip(res,batch)))
        for k,v in draw.items():draws.setdefault(k,[]).append(100*v.mean(1))
    rows=[];values=[]
    for key,raw in obs.items():
        v=100.*raw
        lo,hi=np.percentile(np.concatenate(draws[key]),[2.5,97.5])
        rows.append(dict(split=split,metric=key,mean=v.mean(),seed23=v[:2].mean(),seed41=v[2:4].mean(),seed67=v[4:].mean(),lo=lo,hi=hi))
        for j,(s,t) in enumerate(ORDER):
            values.append(dict(split=split,metric=key,seed=s,tag=t,value=v[j]))
    csvout(to/f'{split}_calibration.csv',rows);csvout(to/f'{split}_calibration_models.csv',values)
    print(split, {k:round(float(obs[k].mean()*100),3) for k in ['full','pooled_fixed','pooled_gate','pooled_transfer','pooled_oracle','separate_fixed','gate_fixed','gate_shuffle','oracle_full']})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['both','export','replay'])
    ap.add_argument('--compact',type=Path,default=ROOT/'compact')
    ap.add_argument('--out',type=Path,default=TAB)
    ap.add_argument('--split',choices=['validation','test','all'],default='all')
    args=ap.parse_args()
    for split in (['validation','test'] if args.split=='all' else [args.split]):
        if args.mode in ('export','both'):export(split)
        if args.mode in ('replay','both'):summarize(args.compact,split,args.out)
