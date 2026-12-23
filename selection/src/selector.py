"""Train a small diagnostic readout. Test-time choices require only the current x features."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from common import *

NAMES=['logistic','mlp04','mlp12']

def train_candidates(X,zA,zB,y,seed):
    # Orientation: 1=keep A. Exclude training ties; no such filter at prediction.
    a=zA.argmax(1)==y;b=zB.argmax(1)==y
    differing=a^b
    mu=X.mean(0,dtype=np.float64);sd=X.std(0,dtype=np.float64).clip(1.e-5)
    Z=((X-mu)/sd).clip(-8.,8.)
    xa=Z[differing];target=a[differing].astype(np.float64)
    if len(target)<2 or np.unique(target).size!=2:
        raise ValueError('Insufficient examples for this readout')
    design=np.c_[xa,np.ones(len(xa))]
    def objective(w):
        s=design@w
        ll=np.logaddexp(0.,s)-target*s
        grad=design.T@(expit(s)-target)/len(ll)
        grad[:-1]+=.01*w[:-1]
        return ll.mean()+.005*(w[:-1]@w[:-1]),grad
    sol=minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',
                 options={'maxiter':250,'gtol':1.e-6,'ftol':1.e-11})
    assert sol.success or np.linalg.norm(sol.jac,np.inf)<2e-5
    p=dict(mean=mu,sd=sd,coef=sol.x)
    torch.manual_seed(int(seed))
    x=torch.from_numpy(xa).float();t=torch.from_numpy(target).float()
    mlp=nn.Sequential(nn.Linear(x.size(1),32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(mlp.parameters(),lr=.002,weight_decay=.01)
    for epoch in range(1,13):
        for idx in torch.randperm(len(t)).split(256):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(mlp(x[idx]).flatten(),t[idx])
            loss.backward()
            opt.step()
        if epoch in (4,12):
            for name,par in mlp.named_parameters():
                p['mlp%02d_'%epoch+name]=par.detach().numpy().copy()
    stat=dict(n_train=len(y),n_disagree=int(differing.sum()),n_onlyA=int(target.sum()),
              n_onlyB=int(len(target)-target.sum()),solver_steps=int(sol.nit))
    return p,stat

def predict(X,p,name):
    """Predict 1 (A) or 0 (B). No access to row IDs, targets, either route's outputs or batch statistics."""
    Z=((X-p['mean'])/p['sd']).clip(-8.,8.)
    if name=='logistic':
        score=Z@p['coef'][:-1]+p['coef'][-1]
    else:
        assert name in NAMES
        a={k[len(name)+1:]:v for k,v in p.items() if k.startswith(name+'_')}
        v=np.maximum(Z@a['0.weight'].T+a['0.bias'],0.)
        score=(v@a['2.weight'].T+a['2.bias']).ravel()
    assert np.isfinite(score).all()
    return score>=0

def choices(X,p,y,zA,zB):
    ca=zA.argmax(1)==y;cb=zB.argmax(1)==y
    val={name:int(np.where(predict(X,p,name),ca,cb).sum()) for name in NAMES}
    # Python's first maximum honors the deterministic simplicity tie-break.
    win=max(NAMES,key=val.get)
    fixed='A' if ca.sum()>=cb.sum() else 'B'
    return win,fixed,dict(val_correct=val,validation_n=len(y),A_correct=int(ca.sum()),B_correct=int(cb.sum()))

def intervention(table,name):
    return table['logits'][list(table['keys']).index(name)]
def read_pair(seed,tag,split,level='hard'):
    dataset=load(featfile(seed,split))
    table=load(fname(seed,tag,split))
    return dataset['x'],dataset['y'],intervention(table,level+'_SB'),intervention(table,level+'_SA')

def model_fit(seed,tag):
    X,y,a,b=read_pair(seed,tag,'train')
    random_state=2000000+seed*10+TAGS.index(tag)
    params,meta=train_candidates(X,a,b,y,random_state)
    val,labels,va,vb=read_pair(seed,tag,'validation')
    name,fixed,validation=choices(val,params,labels,va,vb)
    p=OUT/f'{seed}_{tag}_gate.npz'
    store(p,**params)
    meta.update(seed=seed,tag=tag,fixed=fixed,candidate=name,mlp_rng=random_state,**validation)
    # Serialization and inference independence from batch size.
    pred=predict(val,load(p),name)
    sel=np.concatenate([predict(val[i:i+77],params,name) for i in range(0,len(labels),77)])
    np.testing.assert_array_equal(pred,sel)
    return meta,p

def lock():
    setup();torch.set_num_threads(2)
    files=[ROOT/'src'/k for k in ('common.py','frozen.py','extract.py','selector.py')]
    rows=[]
    for s in SEEDS:
        for split in ('train','validation'):
            ff=CHECK/f'forward_{s}_{split}.json'
            chk=get(ff)
            check_hashes(chk['files'])
            check_hashes({'src/'+k:v for k,v in chk['code'].items()})
            assert chk['inputs']==clean_inputs()
            files.extend([ff]+[ROOT/k for k in chk['files']])
        for t in TAGS:
            r,p=model_fit(s,t)
            rows.append(r);files.append(p)
            print('validation',r,flush=True)
    put(CHECK/'locked.json',dict(locked_utc=now(),inputs=clean_inputs(),files=manifest(files),choices=rows))
    print('Choice rules locked before new test inference',flush=True)

if __name__=='__main__':lock()
