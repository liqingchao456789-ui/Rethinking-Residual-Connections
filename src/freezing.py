"""Independent six-policy hold/switch comparison. Reuses the original fork and optimizer logic."""
import sys
import torch
import numpy as np
from lib import (ROOT, SEEDS, batch, boot, ck, dataset, design, dump, gate, install,
                 loadj, n, parent, parts, save, save_ck, sha, state, stats)
from steps import configure, freeze_check, one_epoch, start
from freeze_records import ARMS, MODES, summarize
from probe import read_test

OUT = ROOT / "freeze"


def path(seed, m, a):
    if m == "N":
        return parent(seed, a[0])
    return OUT / str(seed) / "models" / f"{m}_{a}.pt"


def load(net, seed, m, a):
    snap = ck(path(seed, m, a))
    cfg = design(seed)
    net.load_state_dict(snap["model"])
    gate(net, cfg["groups"][a[1]])
    if m != "N":
        assert torch.equal(net[20].gate.cpu(), snap["gate"])
    assert state(net[:20]) == cfg["prefix"] == snap["prefix_sha256"]
    return net.eval()


@torch.no_grad()
def predict(net, features, y):
    net.eval()
    z = batch(net[20:], features)
    return stats(z, y)


def fit(seed, mode, ds, h, folder):
    cfg = design(seed)
    engine = n.Engine(seed, "A", 3, 19, "cuda")
    mask = configure(engine, mode)
    assert int(mask.sum()) == {"F": 18560, "D": 1610890, "J": 1629450}[mode]
    engine.capture(ds)
    for a in ARMS:
        file = path(seed, mode, a)
        done = file.with_suffix(".json")
        if done.exists():
            assert loadj(done)["model"] == sha(file)
            continue
        snap = ck(parent(seed, a[0]))
        before = start(engine, seed, snap, cfg["groups"][a[1]], mask)
        rows = []
        for ep in range(10, 21):
            info = dict(order="", aug="", train_ce="", train_acc="")
            if ep > 10:
                info = one_epoch(engine, ds, mode, ep)
                assert [info["order"], info["aug"]] == cfg["data"][ep-11]
            after = parts(engine.net)
            freeze_check(before, after, mode)
            assert int(engine.count) == ep * 352
            assert not engine.v[~mask].any() and not engine.q[~mask].any()
            rows.append(dict(seed=seed, mode=mode, arm=a, epoch=ep-10, **info,
                             **predict(engine.net, h, ds.vy), **after))
            save(folder / "curves" / f"{mode}_{a}.csv", rows)
        for key in ("Fp", "Fb", "Dp", "Db"):
            assert (before[key] != after[key]) == (mode == "J" or mode == key[0])
        save_ck(file, engine.net, a, dict(mode=mode, seed=seed, step=7040))
        dump(done, dict(model=sha(file), source=sha(parent(seed, a[0]))))
        print(seed, mode, a, "validation", rows[-1]["acc"], flush=True)


@torch.no_grad()
def calibrate(seed, ds, h, folder):
    net = install(seed).requires_grad_(False)
    images, _, order = ds.epoch(111)
    assert order == design(seed)["data"][0][0]
    records = []
    for source, target in (("N", "B"), ("F", "C")):
        for a in ARMS:
            load(net, seed, source, a)
            before = parts(net)
            bns = [m for m in net[21:].modules() if isinstance(m, torch.nn.BatchNorm2d)]
            assert len(bns) == 68
            def measure(step):
                values = predict(net, h, ds.vy)
                after = parts(net)
                assert all(after[k] == before[k] for k in ("prefix", "F", "Dp"))
                assert all(int(m.num_batches_tracked) == 38720 + step for m in bns)
                if step:
                    assert after["Db"] != before["Db"]
                records.append(dict(seed=seed, source=source, target=target, arm=a, batches=step, **values))
                for bn in bns:
                    bn.train()
                assert all(not m.training for layer in net[:21] for m in layer.modules())
            measure(0)
            for step, x in enumerate(images.split(128), 1):
                net(x)
                if step in (8, 32, 128, 352):
                    measure(step)
            assert step == 352
            save_ck(path(seed, target, a), net, a, dict(mode=target, seed=seed,
                    step=3520 if source == "N" else 7040, calibration_batches=352))
            print(seed, target, a, "validation", records[-1]["acc"], flush=True)
    save(folder / "bn.csv", records)


def train(seed):
    env = boot(seed)
    folder = OUT / str(seed)
    config = folder / "run.json"
    if config.exists():
        previous = loadj(config)
        for key in ("code", "input_manifest", "device", "torch", "numpy"):
            assert env[key] == previous[key]
    else:
        dump(config, env)
    if (folder / "done.json").exists():
        assert signature(seed) == loadj(folder / "done.json")
        return
    ds = dataset(seed)
    with torch.no_grad():
        net = load(install(seed), seed, "N", "AA")
        h = batch(net[:20], ds.vx)
        del net
    for mode in "FDJ":
        fit(seed, mode, ds, h, folder)
    calibrate(seed, ds, h, folder)
    dump(folder / "done.json", signature(seed))


def signature(seed):
    return {f"{mode}_{arm}": sha(path(seed, mode, arm)) for mode in MODES for arm in ARMS}


@torch.no_grad()
def evaluate(device="cuda"):
    lock = {str(s): signature(s) for s in SEEDS}
    assert all(lock[str(s)] == loadj(OUT / str(s) / "done.json") for s in SEEDS)
    frozen = OUT / "frozen.json"
    if frozen.exists():
        assert lock == loadj(frozen)
    else:
        dump(frozen, lock)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    records = {}
    for split, size in (("validation", 5000), ("test", 10000)):
        if split == "validation":
            ds = n.Dataset(n.load_data(n.fetch_and_check(ROOT)), device)
            x, y = ds.vx, ds.vy
            del ds
        else:
            x, y = read_test(n.fetch_and_check(ROOT), device)
        hit = np.empty((3, 6, 4, size), dtype=bool)
        for i, seed in enumerate(SEEDS):
            net = load(install(seed, device), seed, "N", "AA")
            h = batch(net[:20], x)
            for j, mode in enumerate(MODES):
                for k, arm in enumerate(ARMS):
                    load(net, seed, mode, arm)
                    z = batch(net[20:], h)
                    assert torch.isfinite(z).all()
                    hit[i, j, k] = (z.argmax(1) == y).cpu().numpy()
            print("Evaluated", split, seed, flush=True)
        records[split] = hit
    np.savez_compressed(OUT / "freeze.npz", **records)
    for r in summarize(records, OUT):
        print(r)


if __name__ == "__main__":
    if sys.argv[1] == "evaluate":
        evaluate(sys.argv[2] if len(sys.argv) > 2 else "cuda")
    else:
        train(int(sys.argv[1]))
