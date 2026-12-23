"""Offline replay of the paired manipulation using sufficient statistics and correctness."""
import argparse
import csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(23,41,67)
ARMS=('G','I')
POLICY=('C','X','W')
RIDGE=.001


def sample_moments(values):
    """First moment and uncentered second moment of four corresponding cells per image."""
    flat=values.reshape(-1,32).astype(np.float64)
    assert flat.shape[0]==4*len(values) and np.isfinite(flat).all()
    return flat.mean(0),flat.T@flat/len(flat)


def correlation(mean,second):
    cov=second-np.outer(mean,mean)
    scale=np.maximum(np.diag(cov),0.)**.5
    stable=scale.clip(1.e-6)
    mat=cov/np.outer(stable,stable)
    assert np.abs(mat).max()<1.00001
    return mat,scale


def representation(train,data,group):
    a=np.asarray(group,dtype=int)
    b=np.setdiff1d(np.arange(32),a)
    assert len(a)==len(b)==16
    r,std=correlation(*data)
    cross=np.zeros((32,32),dtype=bool)
    cross[np.ix_(a,b)]=True
    cross=cross|cross.T
    upper=np.triu(np.ones_like(cross),1)
    cross_val=r[upper&cross]**2
    within_val=r[upper&~cross]**2
    assert len(cross_val)==256 and len(within_val)==240
    mu=train[0]
    source,scale=correlation(*train)
    m,s=data
    test=(s-np.outer(m,mu)-np.outer(mu,m)+np.outer(mu,mu))/np.outer(scale.clip(1.e-6),scale.clip(1.e-6))
    base=0.
    error=0.
    for keep,omit in [(a,b),(b,a)]:
        coef=np.linalg.solve(source[np.ix_(keep,keep)]+RIDGE*np.eye(16),source[np.ix_(keep,omit)])
        residual=np.eye(32)[:,omit].copy()
        residual[keep,:]=-coef
        error+=np.trace(residual.T@test@residual)
        base+=np.trace(test[np.ix_(omit,omit)])
    assert base>0 and error>=-1.e-8
    return dict(cross_r2=cross_val.mean(),within_r2=within_val.mean(),
                overall_r2=(r[upper]**2).mean(),ridge_r2=1.-error/base,
                min_sd=std.min(),mean_sd=std.mean(),near_flat=np.sum(std<1.e-6))


def balanced_partitions():
    """512 distinct unordered bipartitions, each balanced by padding origin."""
    rng = np.random.Generator(np.random.PCG64(2026122401))
    first, second = np.arange(8, 24), np.r_[0:8, 24:32]
    left, seen = [], set()
    while len(left) < 512:
        a = sorted([*rng.permutation(first)[:8], *rng.permutation(second)[:8]])
        if 0 not in a:
            a = sorted(set(range(32)).difference(a))
        if tuple(a) not in seen:
            left.append(a)
            seen.add(tuple(a))
    right = [sorted(set(range(32)).difference(a)) for a in left]
    return np.asarray(left), np.asarray(right)


def resplit(train, data, bank):
    """Change only the readout boundary. Each readout is fitted on training moments."""
    left, right = bank
    train_r, sd = correlation(*train)
    r, _ = correlation(*data)
    center = train[0]
    mu, raw = data
    sd = sd.clip(1.e-6)
    moment = (raw - np.outer(mu, center) - np.outer(center, mu) + np.outer(center, center)) / np.outer(sd, sd)

    def select(mat, rows, cols):
        return mat[rows[:, :, None], cols[:, None, :]]

    cross = select(r, left, right)
    baseline = np.trace(moment)
    assert baseline > 0.
    sse = np.zeros(len(left))
    for x, y in ((left, right), (right, left)):
        coeff = np.linalg.solve(select(train_r, x, x) + RIDGE * np.eye(16), select(train_r, x, y))
        # Each column of the residual map represents one target channel.
        residual = np.eye(32)[y].transpose(0, 2, 1).copy()
        residual[np.arange(len(x))[:, None], x] = -coeff
        sse += ((moment @ residual) * residual).sum(axis=(1, 2))
    assert np.isfinite(sse).all() and np.min(sse) > -1.e-8
    return dict(resplit_ridge_r2=float((1. - sse / baseline).mean()),
                resplit_cross_r2=float(np.mean(cross ** 2)))


def read(path):
    with np.load(path,allow_pickle=False) as v:
        return {k:v[k] for k in v.files}


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bootstrap(y,hits,draws=2000):
    # Stack gates and seeds on the same image draw. No inference on re-training variability.
    rng=np.random.default_rng(2026122323)
    n=len(y)
    k=n//10
    ids=np.concatenate([np.flatnonzero(y==c) for c in range(10)])
    assert np.array_equal(y[ids],np.repeat(np.arange(10),k))
    v=hits.astype(float).mean(axis=0).reshape(-1,n)[:,ids]
    boot=[]
    for start in range(0,draws,80):
        size=min(draws-start,80)
        w=rng.multinomial(k,np.full(k,1/k),size=(size,10)).reshape(size,-1)
        boot.append((w.astype(float)@v.T)*100/n)
    return np.concatenate(boot).reshape(draws,len(ARMS),len(POLICY))


def analyze(folder,out):
    rows=[]
    contrasts=[]
    train=read(folder/'train.npz')
    bank=balanced_partitions()
    for actual in train['group_A']:
        for side in bank:
            assert not np.any(np.all(side == np.sort(actual), axis=1))
    for split in ('train','validation','test'):
        z=read(folder/(split+'.npz'))
        assert np.array_equal(train['group_A'],z['group_A'])
        assert tuple(z['arms'])==ARMS and tuple(z['rules'])==POLICY and tuple(z['seeds'])==SEEDS
        n={'train':45000,'validation':5000,'test':10000}[split]
        assert z['hit'].shape==(3,2,3,n) and z['hit'].dtype==np.bool_
        assert z['mean'].shape==(3,2,3,32) and z['second'].shape==(3,2,3,32,32)
        assert z['y'].shape==(n,)
        point={}
        for i,s in enumerate(SEEDS):
            for j,arm in enumerate(ARMS):
                for k,t in enumerate(POLICY):
                    idx=i,j,k
                    values=representation((train['mean'][idx],train['second'][idx]),
                        (z['mean'][idx],z['second'][idx]),z['group_A'][i])
                    values.update(resplit((train['mean'][idx],train['second'][idx]),
                                          (z['mean'][idx],z['second'][idx]),bank))
                    values['accuracy']=100*z['hit'][idx].mean()
                    values['train_minus_split']=100*train['hit'][idx].mean()-values['accuracy']
                    values['ce']=z['ce'][idx].mean(dtype=np.float64)
                    values['gate_A']=100*z['gate'][idx].mean() if arm=='G' else np.nan
                    point[idx]=values
                    rows.append(dict(split=split,seed=s,arm=arm,rule=t,**{key:(v if np.isfinite(v) else '') for key,v in values.items()}))
        boot=bootstrap(z['y'],z['hit']) if split!='train' else None
        for j,arm in enumerate(ARMS):
            for k,b in [(0,None),(1,None),(2,None),(1,0),(2,0),(1,2)]:
                key=POLICY[k] if b is None else POLICY[k]+'-minus-'+POLICY[b]
                for metric in point[0,j,k]:
                    if metric=='gate_A' and arm=='I':
                        continue
                    if metric=='train_minus_split' and split!='test':
                        continue
                    a=np.array([point[i,j,k][metric] for i in range(3)],dtype=float)
                    if b is not None:
                        a-=np.array([point[i,j,b][metric] for i in range(3)],dtype=float)
                    lo=hi=''
                    if metric=='accuracy' and boot is not None:
                        v=boot[:,j,k] if b is None else boot[:,j,k]-boot[:,j,b]
                        lo,hi=np.percentile(v,[2.5,97.5])
                    assert np.isfinite(a).all()
                    contrasts.append(dict(split=split,arm=arm,comparison=key,metric=metric,
                        mean=a.mean(),seed23=a[0],seed41=a[1],seed67=a[2],lo=lo,hi=hi))
                    if split=='test' and b is not None and metric in ('cross_r2','ridge_r2','accuracy'):
                        print(split,arm,key,metric,round(a.mean(),6),a.round(5))
    save(out/'conditions.csv',rows)
    save(out/'contrasts.csv',contrasts)


def check():
    rng=np.random.default_rng(701)
    tr=rng.normal(size=(725,4,32))
    te=rng.normal(size=(140,4,32))
    for x in tr,te:
        x[:,:,16:]=x[:,:,:16]*1.7+13.
    r=representation(sample_moments(tr),sample_moments(te),range(16))
    assert .999<r['ridge_r2']<=1.
    assert r['cross_r2']>r['within_r2']
    assert np.isclose(256*r['cross_r2']+240*r['within_r2'],496*r['overall_r2'])
    te[:,:,16:]=rng.normal(size=te[:,:,16:].shape)*1.7+13.
    r=representation(sample_moments(tr),sample_moments(te),range(16))
    assert r['ridge_r2']<0
    bank = balanced_partitions()
    assert bank[0].shape == bank[1].shape == (512, 16)
    for side in bank:
        assert ((side >= 8) & (side < 24)).sum(1).tolist() == [8]*512
    subset = [side[:12] for side in bank]
    btrain, btest = sample_moments(tr), sample_moments(te)
    alt = resplit(btrain, btest, subset)
    direct = [representation(btrain, btest, group) for group in subset[0]]
    for key in ('cross_r2', 'ridge_r2'):
        np.testing.assert_allclose(alt['resplit_'+key], np.mean([v[key] for v in direct]), atol=1.e-10)
    print('PASS alternative partitions equal independent single-boundary fits')
    y=np.repeat(np.arange(10),8)
    z=rng.random((3,2,1,len(y)))>.5
    b=bootstrap(y,np.repeat(z,3,axis=2),160)
    assert np.max(abs(b[:,:,0]-b[:,:,2]))==0.
    print('PASS matched resampling, exact linear reconstruction, sign and pair weights')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compact',type=Path,default=HERE/'records/compact')
    p.add_argument('--out',type=Path,default=HERE/'tables')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.smoke:
        check()
    else:
        analyze(args.compact,args.out)
