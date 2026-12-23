"""Matched ten-epoch continuations from the I and G routing checkpoints. No test images."""
import argparse
import csv
import gc
import sys
import time
import zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'routing'))
from router import Engine, group_a, n, np, torch, F, nn, SEEDS
from train_routes import verify, get, put, write_ckpt, write_csv, cpu, sha_file, validation, plan_hash

ARMS = ('G', 'I')
TREATMENTS = ('C', 'X', 'W')
ORDERS = {23: 'CXW', 41: 'XWC', 67: 'WCX'}
LR = 1.e-4
ALPHA = 1.
CIFAR = 'c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
FILES = ('config.json', 'curve.csv', 'net.pt', 'validation.npz')


def masks(seed):
    group = torch.zeros(32, dtype=torch.bool)
    group[group_a(seed)] = True
    cross = group[:, None] != group[None, :]
    within = (~cross) & ~torch.eye(32, dtype=torch.bool)
    assert int(cross.sum()) == 512 and int(within.sum()) == 480
    return torch.stack([cross.float()/512, within.float()/480])


def moments(x, mask):
    """Two mean squared correlations. The stabilized training denominator includes epsilon."""
    q = F.avg_pool2d(x, 8, stride=8).permute(0, 2, 3, 1).reshape(-1, 32)
    u = q - q.mean(0)
    z = u * torch.rsqrt(u.square().mean(0)+1.e-6)
    corr = z.T @ z / z.shape[0]
    return (mask * corr.square()).sum((1, 2))


class Continuation(Engine):
    def __init__(self, seed, arm, device, rule):
        super().__init__(seed, arm, device)
        assert rule in TREATMENTS
        self.rule = rule
        self.pairs = masks(seed).to(device)
        self.sums = torch.zeros(4, device=device)
        self.coeff = torch.tensor([ALPHA*(rule=='X'), ALPHA*(rule=='W')], device=device)

    def step(self, x, y):
        self.g.zero_()
        h = self.net[:20](x)
        penalty = moments(h, self.pairs)
        pred = self.net[20:](h)
        ce = F.cross_entropy(pred, y)
        loss = ce + (penalty*self.coeff).sum()
        loss.backward()
        with torch.no_grad():
            self.optimizer.step()
            self.sums[0].add_(ce.detach()*len(y))
            self.sums[1].add_((pred.detach().argmax(1)==y).sum())
            self.sums[2:].add_(penalty.detach()*len(y))

    def graph_check(self, ds):
        seed, arm, device = self.params
        ref = Continuation(seed, arm, device, self.rule)
        old = cpu(self.net)
        ref.net.load_state_dict(old)
        assert self.count.item() == 0
        ref.rate.fill_(LR)
        self.rate.fill_(LR)
        for i in range(2):
            ids = torch.from_numpy(ds.train[i*128:(i+1)*128]).to(device)
            x = ds.norm(ds.pad[ids, 4:36, 4:36]).contiguous(memory_format=torch.channels_last)
            y = ds.y[ids]
            self.xb.copy_(x)
            self.yb.copy_(y)
            self.graph.replay()
            ref.step(x, y)
            torch.cuda.synchronize()
            assert self.count.item() == ref.count.item() == i+1
            assert self.net[0][1].num_batches_tracked.item() == 35200+i+1
            delta = float((self.w-ref.w).norm()/ref.w.norm())
            assert delta < .002 and torch.isfinite(self.sums).all(), delta
            if not i:
                torch.testing.assert_close(self.sums, ref.sums, rtol=.0005, atol=.001)
        print('CUDA check', seed, arm, self.rule, 'relative L2', delta, flush=True)
        self.net.load_state_dict(old)
        for x in (self.count, self.v, self.q, self.g, self.sums):
            x.zero_()
        assert all(torch.equal(t.detach().cpu(), old[k]) for k,t in self.net.state_dict().items())

    def epoch10(self, x, y, step):
        self.net.train()
        self.rate.fill_(LR)
        self.sums.zero_()
        assert len(y) == 45000
        for j in range(0,len(y),128):
            u, v = x[j:j+128], y[j:j+128]
            if self.graph is not None and len(v)==128:
                self.xb.copy_(u)
                self.yb.copy_(v)
                self.graph.replay()
            else:
                self.step(u,v)
        assert self.count.item()==352*step
        assert self.net[0][1].num_batches_tracked.item()==35200+352*step
        values = self.sums.cpu().numpy().copy()/len(y)
        assert np.isfinite(values).all()
        return map(float, values)


def source():
    files = [HERE/'train_decor.py', HERE/'PROTOCOL.md', ROOT/'routing/router.py',
             ROOT/'routing/train_routes.py', ROOT/'warmup/network.py', ROOT/'warmup/train.py',
             ROOT/'warmup/cifar.py', ROOT/'warmup/pairing.json']
    return {str(f.relative_to(ROOT)): sha_file(f) for f in files}


def check_source(start, seed, arm):
    p = start/f'{seed}_{arm}'
    verify(p)
    cfg = get(p/'config.json')
    assert (cfg['epochs'],cfg['seed'],cfg['arm'],cfg['group_A']) == (100,seed,arm,group_a(seed))
    assert all(sha_file(ROOT/k)==v for k,v in cfg['source'].items())
    ck = torch.load(p/'net.pt', weights_only=True, map_location='cpu')
    assert ck['config']==cfg
    return ck['model'], sha_file(p/'net.pt')


def check_end(folder):
    meta = get(folder/'done.json')
    assert set(meta) == set(FILES)
    assert all(sha_file(folder/k)==meta[k] for k in FILES)
    cfg = get(folder/'config.json')
    assert cfg['source'] == source()
    with (folder/'curve.csv').open(newline='') as f:
        curve=list(csv.DictReader(f))
    assert [int(v['epoch']) for v in curve]==list(range(101,111))
    assert cfg['schedule']==plan_hash(curve)
    return cfg


def expected_plan(train, seed):
    n.SEED = seed
    result = []
    for ep in range(101,111):
        ids, aug = n.order_and_crops(train,ep)
        result.append(dict(epoch=ep,order=n.sha(ids.tobytes()),aug=n.sha(aug.tobytes())))
    return result


def fit(seed, arm, treatment, state, parent, raw, ds, target, plan, device):
    folder = target / f'{seed}_{arm}_{treatment}'
    folder.mkdir(parents=True,exist_ok=True)
    cfg = dict(seed=seed, arm=arm, treatment=treatment, parent=parent, schedule=plan_hash(plan),
               group_A=group_a(seed), optimizer='reset Adam', epochs=10, start_epoch=100,
               lr=LR, weight=0. if treatment=='C' else ALPHA, batch=128, source=source(),
               torch=str(torch.__version__), numpy=str(np.__version__),
               device=torch.cuda.get_device_name() if device=='cuda' else device)
    if (folder/'done.json').exists():
        assert check_end(folder) == cfg
        print('Verified prior completion',folder.name,flush=True)
        return
    put(folder/'config.json',cfg)
    n.SEED = seed
    engine = Continuation(seed,arm,device,treatment)
    net = engine.net
    net.load_state_dict(state)
    assert all(b.num_batches_tracked.item()==35200 for b in net.modules()
               if isinstance(b,(nn.BatchNorm1d,nn.BatchNorm2d)))
    if device=='cuda':
        engine.capture(ds)
        engine.graph_check(ds)
    assert engine.count.item()==0 and not engine.v.any() and not engine.q.any()
    assert all(torch.equal(t.detach().cpu(),state[k]) for k,t in net.state_dict().items())
    curve=[]
    tic=time.monotonic()
    for step,item in enumerate(plan,1):
        x,y,order=ds.epoch(item['epoch'])
        assert item['order']==order
        aug=n.sha(n.order_and_crops(ds.train,item['epoch'])[1].tobytes())
        assert item['aug']==aug
        ce,acc,cross,within=engine.epoch10(x,y,step)
        del x,y
        loss,va,z=validation(net,ds)
        curve.append(dict(seed=seed,arm=arm,treatment=treatment,**item,train_ce=ce,
                          train_acc=acc,cross=cross,within=within,val_loss=loss,val_acc=va))
        write_csv(folder/'curve.csv',curve)
        if step in (1,5,10):
            print('DECOR',folder.name,step,'elapsed',round(time.monotonic()-tic,1),flush=True)
    assert plan_hash(curve)==cfg['schedule']
    assert all(b.num_batches_tracked.item()==38720 for b in net.modules()
               if isinstance(b,(nn.BatchNorm1d,nn.BatchNorm2d)))
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())
    np.savez_compressed(folder/'validation.npz',ids=raw[3],labels=raw[1][raw[3]],logits=z)
    write_ckpt(folder/'net.pt',dict(model=cpu(net),config=cfg))
    put(folder/'done.json',{k:sha_file(folder/k) for k in FILES})
    assert check_end(folder)==cfg


def pack(out,seed):
    tmp=out/f'decor_{seed}.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for arm in ARMS:
            for rule in TREATMENTS:
                folder=out/f'{seed}_{arm}_{rule}'
                check_end(folder)
                for k in (*FILES,'done.json'):
                    z.write(folder/k, folder.name+'/'+k)
    path=tmp.with_suffix('.zip')
    tmp.replace(path)
    print('PACK',path.name,path.stat().st_size,sha_file(path),flush=True)


def smoke():
    torch.manual_seed(2412)
    x=torch.randn(16,32,16,16,requires_grad=True)
    mask=masks(23)
    loss=moments(x,mask)
    q=x.detach().numpy().reshape(16,32,2,8,2,8).mean((3,5)).transpose(0,2,3,1).reshape(-1,32)
    u=q-q.mean(0)
    z=u/np.sqrt(u.var(0)+1.e-6)
    mat=(z.T@z/len(z))**2
    a=group_a(23)
    b=sorted(set(range(32))-set(a))
    expected=[mat[np.ix_(a,b)].mean(), np.mean([mat[i,j] for ids in (a,b) for i in ids for j in ids if i<j])]
    np.testing.assert_allclose(loss.detach(),expected,rtol=.0001)
    loss.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm()>0
    u=torch.randn(8,3,32,32).contiguous(memory_format=torch.channels_last)
    v=torch.arange(8)
    for arm in ARMS:
        ref=Engine(23,arm,'cpu')
        before=cpu(ref.net)
        ref.rate.fill_(LR)
        ref.step(u,v)
        for rule in TREATMENTS:
            net=Continuation(23,arm,'cpu',rule)
            net.net.load_state_dict(before)
            net.rate.fill_(LR)
            net.step(u,v)
            if rule=='C':
                torch.testing.assert_close(ref.w,net.w,rtol=1.e-6,atol=1.e-7)
            else:
                assert (net.g-ref.g).norm()>0
                torch.testing.assert_close(net.net[20].branch[0].weight.grad,ref.net[20].branch[0].weight.grad)
            assert torch.isfinite(net.w).all() and net.count==1
    print('PASS independent pair enumeration, intact baseline optimizer step and upstream-only penalty gradients')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--data',type=Path,default=ROOT/'cifar-10-binary.tar.gz')
    p.add_argument('--start',type=Path,default=ROOT/'routing/runs')
    p.add_argument('--out',type=Path,default=HERE/'runs')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.smoke:
        smoke()
        return
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert sha_file(args.data)==CIFAR
    raw=n.load_data(args.data)
    ds=n.Dataset(raw,args.device)
    args.out.mkdir(parents=True,exist_ok=True)
    for s in args.seeds:
        plan=expected_plan(raw[2],s)
        for arm in (ARMS if s!=41 else ARMS[::-1]):
            state,parent=check_source(args.start,s,arm)
            for t in ORDERS[s]:
                fit(s,arm,t,state,parent,raw,ds,args.out,plan,args.device)
                gc.collect()
                if args.device=='cuda':
                    torch.cuda.empty_cache()
        pack(args.out,s)
    print('ALL DECORRELATION CONTROLS COMPLETE',flush=True)


if __name__=='__main__':
    main()
