"""Construct the two first-stage gates per seed with no pretrained input from outside this run."""
import argparse
import torch
import numpy as np
from lib import (ROOT, IN, SRC, SEEDS, MASKS, batch, ck, columns, dump, gate, install,
                 loadj, manifest, n, parent, save, save_ck, sha, state)
from steps import configure, start, one_epoch
from train import diagnose
from donors import build_maps, check_maps

BASE = ROOT / "base"
LOG = ROOT / "parent_logs"


def split_pair(ms, seed):
    """Pair adjacent energies separately in the two block-19 shortcut strata."""
    rng = np.random.default_rng(seed)
    aa, bb = [], []
    for st in (np.arange(8, 24), np.r_[0:8, 24:32]):
        for pair in st[np.argsort(ms[st], kind="stable")].reshape(-1, 2):
            i, j = rng.permutation(pair)
            aa.append(int(i))
            bb.append(int(j))
    assert sorted(aa + bb) == list(range(32))
    return dict(A=sorted(aa), B=sorted(bb))


def plan(ids, epoch):
    order, aug = n.order_and_crops(ids, epoch)
    return [n.sha(order.tobytes()), n.sha(aug.tobytes())]


@torch.no_grad()
def groups_for(net, ds, seed):
    net.eval()
    ix = torch.from_numpy(ds.train[:2048]).to(ds.device)
    cal = ds.norm(ds.pad[ix, 4:36, 4:36])
    ms = batch(net[:20], cal).square().mean((0, 2, 3)).cpu().numpy()
    return split_pair(ms, seed), ms


def shared_files(raw):
    """Deterministic split and paired maps. No test image is read."""
    IN.mkdir(exist_ok=True)
    _, labels, train, val = raw
    y = labels[val]
    assert not np.intersect1d(train, val).size
    assert len(train) == 45000 and (np.bincount(y) == 500).all()
    samples = IN / "samples.npz"
    if samples.is_file():
        with np.load(samples) as data:
            np.testing.assert_array_equal(data["val_ids"], val)
            np.testing.assert_array_equal(data["labels"], y)
    else:
        write_npz(samples, val_ids=val, labels=y, train_calibration=train[:2048])
    bank = IN / "donors.npz"
    if bank.is_file():
        with np.load(bank) as data:
            check_maps(y, data)
    else:
        write_npz(bank, **build_maps(y))


def write_npz(path, **kwargs):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(path)


def load_base(seed):
    base = BASE / f"K3B19_{seed}_A"
    done = loadj(base / "done.json")
    assert all(sha(base / k) == v for k, v in done.items())
    model_file = base / "net100.pt"
    snap = ck(model_file)
    cfg = snap["cfg"]
    spec = loadj(ROOT / "warmup/pairing.json")[str(seed)]
    assert all(cfg[k] == v for k, v in dict(seed=seed, epochs=100, arm="A", block=19, k=3,
                                           schedule=spec["plan"]).items())
    if cfg["init"] != spec["init"]:
        print("Initial tensor hash differs from original runtime. Recording a fresh repeat.")
    for source, digest in cfg["source"].items():
        assert sha(ROOT / "warmup" / source) == digest, source
    return snap, sha(model_file)


@torch.no_grad()
def initial_scores(net, h, y, groups, g):
    net.eval()
    scores = {}
    for mask in MASKS:
        gate(net, columns(groups, g, mask))
        _, m = diagnose(net, h, y)
        scores[g + mask] = [m["hits"], m["ce"], m["rms"]]
    return scores


def create(seed, ds, device="cuda"):
    n.SEED = seed
    base, digest = load_base(seed)
    prefix_net = install(seed, device)
    prefix_net.load_state_dict(base["model"])
    groups, ms = groups_for(prefix_net, ds, seed)
    prefix = state(prefix_net[:20])
    with torch.no_grad():
        h = batch(prefix_net[:20], ds.vx)
    del prefix_net
    log = LOG / str(seed)
    signature = dict(base=digest, groups=groups, prefix=prefix, device=device,
                     torch=str(torch.__version__), numpy=np.__version__,
                     code={f: sha(SRC / f) for f in ("parents.py", "steps.py", "network.py", "train.py", "lib.py")})
    if device == "cuda":
        signature.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    engine = n.Engine(seed, "A", 3, 19, device)
    active = configure(engine, "J")
    assert int(active.sum()) == 1629450
    engine.capture(ds)
    scores = {}
    for g in "AB":
        path = parent(seed, g)
        done = log / (g + ".json")
        if done.exists():
            meta = loadj(done)
            assert meta["signature"] == signature and meta["sha"] == sha(path)
            assert meta["curve"] == sha(log / (g + ".csv"))
            engine.net.load_state_dict(ck(path)["model"])
            print("Verified parent", seed, g, flush=True)
        else:
            # The base stores weights only. Both forks reset Adam independently.
            before = start(engine, seed, base, groups[g], active)
            assert before["prefix"] == prefix and engine.count.item() == 0
            rows = []
            for ep in range(1, 11):
                rec = one_epoch(engine, ds, "J", ep)
                assert [rec["order"], rec["aug"]] == plan(ds.train, 100 + ep)
                assert state(engine.net[:20]) == prefix
                rows.append(dict(seed=seed, gate=g, epoch=ep, **rec))
                save(log / (g + ".csv"), rows)
                print(f"Parent {seed}/{g}: {ep}/10, train {rec['train_acc']:.2f}%", flush=True)
            assert engine.count.item() == 3520
            assert not engine.v[~active].any() and not engine.q[~active].any()
            save_ck(path, engine.net, g, dict(seed=seed, step=3520, mode="P",
                                             m=engine.v.cpu().clone(), v=engine.q.cpu().clone()))
            dump(done, dict(signature=signature, sha=sha(path), curve=sha(log / (g + ".csv")),
                            mean_square=ms.tolist()))
        scores.update(initial_scores(engine.net, h, ds.vy, groups, g))
    data = [plan(ds.train, ep) for ep in range(111, 121)]
    dump(IN / str(seed) / "design.json", dict(seed=seed, groups=groups, prefix=prefix,
                                            data=data, initial=scores))


def paths():
    return [IN / p for p in ["samples.npz", "donors.npz"]] + [
        IN / str(s) / f for s in SEEDS for f in ("A.pt", "B.pt", "design.json")]


def main(seeds):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    raw = n.load_data(n.fetch_and_check(ROOT))
    shared_files(raw)
    ds = n.Dataset(raw, "cuda")
    for seed in seeds:
        create(seed, ds)
    if all(p.exists() for p in paths()):
        dump(IN / "checks.json", manifest(IN, paths()))
        print("All six parent checkpoints and all input checks are ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    main(parser.parse_args().seeds)
