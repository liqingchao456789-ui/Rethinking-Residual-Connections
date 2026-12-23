"""Estimate held-out within-block linear predictability. No labels are used to fit a probe."""
from pathlib import Path
import numpy as np

LAMBDA=.001
EPS=1.e-6
REP=('quadrant','point')
MODES=('skip','skip_branch')
def standardized(train):
    x=train.reshape(-1,train.shape[-1]).astype('float64')
    mean=x.mean(0)
    sd=x.std(0)
    return mean,sd.clip(1.e-6)

def fit(train,group):
    """train: images x 4 spatial regions x 64 channels. A and B are disjoint."""
    assert train.ndim==3 and train.shape[1:]==(4,64)
    assert sorted(group)==sorted(set(group)) and len(group)==16 and min(group)>=0 and max(group)<32
    mu,sd=standardized(train)
    x=(train.reshape(-1,64)-mu)/sd
    cov=(x.T@x)/len(x)
    split={'A':np.array(group),'B':np.setdiff1d(np.arange(32),group)}
    models={}
    for keep,drop in [('A','B'),('B','A')]:
        target=split[drop]
        models[keep]=[]
        for ids in [split[keep],np.r_[split[keep],32:64]]:
            coef=np.linalg.solve(cov[np.ix_(ids,ids)]+LAMBDA*np.eye(len(ids)),
                                 cov[np.ix_(ids,target)])
            models[keep].append((ids,target,coef))
    return mu,sd,models

def residuals(data,model):
    """Return [retained group, baseline/skip/skip+branch, image] in standardized units."""
    mean,sd,maps=model
    rows=len(data)
    z=(data.reshape(-1,64)-mean)/sd
    error=[]
    for key in ('A','B'):
        scores=[]
        for j,(ids,targets,coef) in enumerate(maps[key]):
            v=z[:,targets];hat=z[:,ids]@coef
            if j==0:scores.append((v**2).reshape(rows,-1).mean(1))
            scores.append(((v-hat)**2).reshape(rows,-1).mean(1))
        error.append(scores)
    out=np.asarray(error,dtype='float32')
    assert out.shape==(2,3,rows) and np.isfinite(out).all()
    return out

def summarize_errors(err,choice):
    """Aggregate sample-level squared errors. Baselines and denominators use training statistics."""
    a,b=err.astype('float64')
    m=choice.astype('float64')
    p=m.mean()
    weights={'retain_A':np.ones_like(m),'retain_B':np.zeros_like(m),'balanced':np.full_like(m,.5),
             'policy':m,'permuted':np.full_like(m,p)}
    scores={}
    for mode,w in weights.items():
        q=(a*w+b*(1.-w)).mean(1)
        d={'target_energy':q[0]}
        for j,name in enumerate(MODES,1):
            d['r2_'+name]=1.-q[j]/max(q[0],EPS)
            # Compute expected relative error, not ratio of per-image expected errors.
            d['relative_error_'+name]=np.mean(w*a[j]/a[0].clip(EPS)+(1.-w)*b[j]/b[0].clip(EPS))
        d['r2_increment']=d['r2_skip_branch']-d['r2_skip']
        scores[mode]=d
    scores['policy_minus_permuted']={k:scores['policy'][k]-scores['permuted'][k] for k in scores['policy']}
    return scores

def selfcheck():
    r=np.random.default_rng(341)
    train=r.normal(size=(1500,4,64))
    test=r.normal(size=(500,4,64))
    ids=list(range(16))
    for array in (train,test):
        array[:,:,32:48]=array[:,:,16:32]   # A contains no information about B, F is an exact copy of B.
    ev=residuals(test,fit(train,ids))
    q=summarize_errors(ev,np.ones(len(test),bool))
    assert q['retain_A']['r2_skip']<.05
    assert q['retain_A']['r2_skip_branch']>.999
    assert all(abs(v)<1e-12 for v in q['policy_minus_permuted'].values())
    # Duplicating channels makes the shortcut alone sufficient.
    for a in (train,test):a[:,:,16:32]=a[:,:,:16]
    e=residuals(test,fit(train,ids))
    q=summarize_errors(e,r.random(len(test))>.5)
    assert q['balanced']['r2_skip']>.999
    print('PASS synthetic linear recovery and constant-choice null')

if __name__=='__main__':selfcheck()
