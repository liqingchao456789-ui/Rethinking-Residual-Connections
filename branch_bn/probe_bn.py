"""Measure donor sensitivity in D_BN. Reuses the original pairing code and downstream graph."""
import argparse
import gc
import time
import zipfile
from train_bn import (Path, CORE, HERE, SEEDS, np, torch, n, ck, check, columns, design,
                      parts, sha, loadj, dump, parent, now)
from lib import batch, restore, install, state, gate, model_file, verify_done
from probe import verify_bank, test_bank, read_test, graph_tail
from donors import check_maps

MASKS = 'HZLS'
ROLES = ['old', 'other']
KINDS = ['same', 'cross']
ARCHIVE = 'c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'


def images(archive, split, device):
    if split == 'validation':
        raw, labels, _, val = n.load_data(archive)
        x = torch.from_numpy(raw[val]).to(device)
        x = ((x.float()*(1/255)-torch.tensor([.4914,.4822,.4465],device=device)) /
             torch.tensor([.2470,.2435,.2616],device=device)).permute(0,3,1,2)
        y = torch.as_tensor(labels[val],device=device)
        with np.load(CORE/'inputs/donors.npz',allow_pickle=False) as data:
            check_maps(labels[val], data)
            bank = {k: data[k][:9] for k in data}
        with np.load(CORE/'inputs/samples.npz',allow_pickle=False) as data:
            np.testing.assert_array_equal(val,data['val_ids'])
            np.testing.assert_array_equal(labels[val],data['labels'])
    else:
        x,y = read_test(archive,device)
        bank = test_bank(y.cpu().numpy())
    verify_bank(y.cpu().numpy(),bank)
    return x,y,bank


def model_hashes(mode, runs):
    digests = {}
    for seed in SEEDS:
        if mode == 'B':
            setup = loadj(runs/str(seed)/'environment.json')
            assert setup['environment']['input_manifest'] == sha(CORE/'inputs/checks.json')
            assert setup['source'] == {k:sha(HERE/k) for k in ('PROTOCOL.md','train_bn.py')}
        for g in 'AB':
            for k in MASKS:
                tag = mode+g+k
                if mode=='B':
                    rec = check(runs/str(seed),tag)
                    assert rec['seed']==seed and rec['tag']==tag
                    assert rec['parent']==sha(parent(seed,g))
                    path = runs/str(seed)/(tag+'.pt')
                else:
                    verify_done(seed,tag)
                    path = model_file(seed,tag)
                digests[f'{seed}/{tag}'] = sha(path)
    return digests


def configuration(mode, runs, device):
    meta = dict(mode=mode,models=model_hashes(mode,runs),manifest=sha(CORE/'inputs/checks.json'),
                device=str(device),torch=str(torch.__version__),numpy=np.__version__,
                code={k:sha(HERE/k) for k in ('SENSITIVITY.md','probe_bn.py','train_bn.py')},
                core={k:sha(CORE/'src'/k) for k in ('probe.py','inference.py','test_design.py',
                                                    'network.py','donors.py','lib.py')})
    if device=='cuda':
        meta['gpu']=torch.cuda.get_device_name()
    return meta


def restore_one(net, seed, tag, runs):
    mode,g,k = tag
    if mode!='B':
        restore(net,seed,tag)
        assert parts(net)==verify_done(seed,tag)['final']
        return
    meta=check(runs/str(seed),tag)
    saved=ck(runs/str(seed)/(tag+'.pt'))
    assert saved['seed']==seed and saved['arm']==tag and saved['step']==7040 and saved['mode']=='D_BN'
    net.load_state_dict(saved['model'])
    gate(net,columns(design(seed)['groups'],g,k))
    assert torch.equal(net[20].gate.cpu(),saved['gate'])
    assert parts(net)==meta['final']
    net.eval()


@torch.no_grad()
def measure(net, h, y, indices, groups, parent_group):
    """Use recipient shortcut in every intervention; vectorized rows are checked by explicit assignment."""
    assert not any(m.training for m in net.modules())
    device=h.device
    size=500 if device.type=='cuda' else 250
    fg=net[20].branch
    shortcut=net[20].gate*h
    im=h.permute(0,2,3,1).contiguous()
    tail=graph_tail(net,h,size) if device.type=='cuda' else (lambda u:batch(net[21:],u.relu(),size))
    original=batch(net[20:],h,250)
    control=tail(batch(fg,h,size)+shortcut)
    torch.testing.assert_close(control,original,rtol=.0004,atol=.0012)
    assert int((original.argmax(-1)!=control.argmax(-1)).sum())<=2
    pred=np.empty((2,2,9,len(y)),np.uint8)
    maxerr=0.
    for r,g in enumerate([parent_group,'B' if parent_group=='A' else 'A']):
        cols=groups[g]
        select=torch.zeros_like(net[20].gate,dtype=torch.bool)
        select[:,cols]=True
        for j,kind in enumerate(KINDS):
            for i,donor in enumerate(indices['F_'+kind]):
                alt=im.index_select(0,donor).permute(0,3,1,2)
                changed=torch.where(select,alt,h).contiguous(memory_format=torch.channels_last)
                score=tail(batch(fg,changed,size)+shortcut)
                assert torch.isfinite(score).all()
                if i==0:
                    a=h[:125]
                    b=a.clone()
                    b[:,cols]=alt[:125,cols]
                    assert torch.equal(changed[:125],b)
                    ref=net[21:]((fg(b)+net[20].pick(a)).relu())
                    torch.testing.assert_close(score[:125],ref,rtol=.0005,atol=.0012)
                    maxerr=max(maxerr,float((score[:125]-ref).abs().max()))
                pred[r,j,i]=score.argmax(-1).cpu().numpy().astype(np.uint8)
    return original.argmax(-1).cpu().numpy().astype(np.uint8), pred, maxerr


@torch.no_grad()
def evaluate(mode,split,archive,runs,folder,device):
    x,y,bank=images(archive,split,device)
    ids={k:torch.as_tensor(v,device=device,dtype=torch.long) for k,v in bank.items()}
    pred=np.empty((3,2,4,2,2,9,len(y)),np.uint8)
    normal=np.empty((3,2,4,len(y)),np.uint8)
    maxerr=np.zeros((3,2,4),float)
    start=time.monotonic()
    for r,seed in enumerate(SEEDS):
        n.SEED=seed
        cfg=design(seed)
        net=restore(install(seed,device),seed,'PAH').requires_grad_(False)
        prefix=state(net[:20])
        h=batch(net[:20],x)
        assert prefix==cfg['prefix']
        for j,g in enumerate('AB'):
            for k,key in enumerate(MASKS):
                tag=mode+g+key
                restore_one(net,seed,tag,runs)
                before=parts(net)
                assert before['prefix']==prefix
                idx=(r,j,k)
                normal[idx],pred[idx],maxerr[idx]=measure(net,h,y,ids,cfg['groups'],g)
                assert parts(net)==before
                print('R probe',split,seed,tag,'elapsed',round(time.monotonic()-start,1),flush=True)
        del net,h
    dst=folder/(split+'.npz')
    tmp=dst.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,y=y.cpu().numpy().astype(np.uint8),normal=normal,pred=pred,
                            maxerr=maxerr,seeds=SEEDS,masks=list(MASKS),roles=ROLES,kinds=KINDS,
                            F_same=bank['F_same'],F_cross=bank['F_cross'])
    tmp.replace(dst)
    return sha(dst)


def run(mode, archive, runs, out, device):
    setup=configuration(mode,runs,device)
    folder=out/mode
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'lock.json'
    if path.is_file():
        assert loadj(path)['setup']==setup
    else:
        dump(path,dict(setup=setup,locked_utc=now()))
    info=folder/'done.json'
    for split in ('validation','test'):
        if split=='test':
            assert loadj(path)['setup']==setup
            assert loadj(folder/'validation.json')['sha']==sha(folder/'validation.npz')
        hashpath=folder/(split+'.json')
        if hashpath.exists():
            v=loadj(hashpath)
            assert v['source']==sha(path) and v['sha']==sha(folder/(split+'.npz'))
        else:
            value=evaluate(mode,split,archive,runs,folder,device)
            dump(hashpath,dict(source=sha(path),sha=value,measured_utc=now()))
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    names=['lock.json','validation.json','validation.npz','test.json','test.npz']
    sig={k:sha(folder/k) for k in names}
    if info.exists():
        assert loadj(info)==sig
    else:
        dump(info,sig)
    tmp=out/f'sensitivity_{mode}.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k in [*names,'done.json']:
            z.write(folder/k,mode+'/'+k)
    package=tmp.with_suffix('.zip')
    tmp.replace(package)
    print('PACK',package.name,package.stat().st_size,sha(package),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=CORE/'cifar-10-binary.tar.gz')
    p.add_argument('--runs',type=Path,default=HERE/'runs')
    p.add_argument('--out',type=Path,default=HERE/'probes')
    p.add_argument('--modes',choices=['D','B','J'],nargs='+',default=['B'])
    p.add_argument('--device',choices=['cuda','mps','cpu'],default='cuda')
    a=p.parse_args()
    assert sha(a.data)==ARCHIVE
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for mode in a.modes:
        run(mode,a.data,a.runs,a.out,a.device)
    print('ALL SENSITIVITY RECORDS READY',flush=True)


if __name__=='__main__':
    main()
