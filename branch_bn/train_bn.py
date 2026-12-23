"""Evaluate a frozen branch with training-mode BN while training the downstream network."""
import argparse
import gc
import os
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
CORE = Path(os.environ.get("R20_CORE", HERE.parent)).resolve()
sys.path.insert(0, str(CORE / "src"))
from lib import (SEEDS, ROOT, boot, ck, columns, dataset, design, dump, loadj, n, now, np,
                 parent, parts, save, save_ck, sha, torch)
from steps import configure, start, one_epoch, train_mode
from train import diagnose, ORDER

def setup(engine):
    active = configure(engine, "D")
    train_mode(engine.net, "J")
    assert int(active.sum()) == 1610890
    assert all(not p.requires_grad for p in engine.net[:21].parameters())
    assert all(p.requires_grad for p in engine.net[21:].parameters())
    assert all(m.training for m in engine.net[20].modules() if isinstance(m, torch.nn.BatchNorm2d))
    return active

def smoke():
    torch.set_num_threads(2)
    engine = n.Engine(23, "A", 3, 19, "cpu")
    flags = setup(engine)
    before = parts(engine.net)
    engine.rate.fill_(1e-4)
    engine.step(torch.randn(8,3,32,32).contiguous(memory_format=torch.channels_last),torch.arange(8))
    after = parts(engine.net)
    assert before['prefix'] == after['prefix'] and before['Fp'] == after['Fp']
    assert before['Fb'] != after['Fb'] and before['Dp'] != after['Dp'] and before['Db'] != after['Db']
    assert not engine.v[~flags].any() and not engine.q[~flags].any()
    assert engine.net[20].branch[1].num_batches_tracked.item() == 1
    print("PASS D_BN: branch parameters and prefix fixed, both BN buffers updated, downstream learned.")

def check(p, key):
    d = loadj(p / f"{key}.json")
    assert all(sha(p / k) == v for k, v in d["hashes"].items())
    assert d["initial"]["Fp"] == d["final"]["Fp"]
    assert d["initial"]["Fb"] != d["final"]["Fb"]
    assert d["initial"]["Dp"] != d["final"]["Dp"]
    return d

def bundle(out, seed):
    p = out / str(seed)
    names = ["environment.json"]
    for key in ORDER:
        tag = "B" + key
        meta = check(p, tag)
        names += list(meta["hashes"]) + [f"{tag}.json"]
    tmp = out / f"bn_{seed}.tmp"
    dest = tmp.with_suffix('.zip')
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in names:
            z.write(p/name, f"{seed}/{name}")
    tmp.replace(dest)
    print("PACK", dest.name, dest.stat().st_size, sha(dest), flush=True)

def train(seed, out):
    env = boot(seed)
    cfg = design(seed)
    directory = out / str(seed)
    directory.mkdir(parents=True,exist_ok=True)
    ds = dataset(seed)
    src = {k:sha(HERE/k) for k in ("train_bn.py","PROTOCOL.md")}
    record = dict(environment=env,source=src,seed=seed,policy="D_BN",
                  branch_params=False,branch_train_bn=True,downstream_train=True)
    path = directory / "environment.json"
    if path.exists():
        prev = loadj(path)
        for key in ("device","torch","input_manifest","code"):
            assert env[key] == prev["environment"][key]
        assert prev["source"] == src
    else:
        dump(path,record)
    print("START D_BN", seed, env["device"], env["torch"], now(), flush=True)
    engine = n.Engine(seed,"A",3,19,"cuda")
    net = engine.net
    active = setup(engine)
    engine.capture(ds)
    address = net[20].gate.data_ptr()
    final_buffer = {}
    for side in ORDER:
        g,k = side
        key = "B" + side
        checkpoint = parent(seed,g)
        if (directory / f"{key}.json").exists():
            done = check(directory,key)
            assert done["parent"] == sha(checkpoint)
        else:
            tic = time.monotonic()
            c = ck(checkpoint)
            assert c["step"] == 3520 and c["arm"] == g
            mask = columns(cfg["groups"],g,k)
            original = start(engine,seed,c,mask,active)
            assert original["prefix"] == cfg["prefix"]
            with torch.no_grad():
                h = torch.cat([net[:20](x) for x in ds.vx.split(250)])
            curve = []
            for ep in range(10,21):
                rec = dict(order="",aug="",train_ce="",train_acc="")
                if ep > 10:
                    # BN flags for J. The optimizer and requires_grad flags still match D.
                    rec = one_epoch(engine,ds,"J",ep)
                    assert [rec["order"],rec["aug"]] == cfg['data'][ep-11]
                net.eval()
                current = parts(net)
                assert original["prefix"] == current["prefix"] and original["Fp"] == current["Fp"]
                assert int(engine.count) == 352*ep
                assert not engine.v[~active].any() and not engine.q[~active].any()
                assert address == net[20].gate.data_ptr()
                assert net[20].gate.flatten().nonzero().flatten().tolist() == mask
                for j,l in enumerate(net):
                    for m in l.modules():
                        if isinstance(m,torch.nn.BatchNorm2d):
                            assert m.num_batches_tracked.item() == 352*(100+(ep if j>=20 else 0))
                z,metrics = diagnose(net,h,ds.vy)
                curve.append(dict(seed=seed,tag=key,epoch=ep,**rec,**metrics))
            save(directory/f"{key}.csv",curve)
            save_ck(directory/f"{key}.pt",net,key,dict(seed=seed,step=7040,mode="D_BN"))
            np.savez_compressed(directory/f"{key}.npz",logits=z.detach().cpu().numpy())
            names = [f"{key}.{suffix}" for suffix in ("csv","pt","npz")]
            done = dict(seed=seed,tag=key,parent=sha(checkpoint),initial=original,final=current,
                        hashes={f:sha(directory/f) for f in names},seconds=time.monotonic()-tic)
            dump(directory/f"{key}.json",done)
            check(directory,key)
            print("DONE",seed,key,round(metrics["acc"],4),round(done["seconds"],1),now(),flush=True)
        prior = final_buffer.setdefault(g,done["final"]["Fb"])
        print("BN_EQUAL",seed,key,prior == done["final"]["Fb"],flush=True)
    bundle(out,seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    parser.add_argument("--out",type=Path,default=HERE/"runs")
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    assert ROOT == CORE
    for s in args.seeds:
        train(s,args.out)
        gc.collect()
        torch.cuda.empty_cache()
    print("ALL BN CONTROLS COMPLETE",flush=True)

if __name__ == "__main__":
    main()
