"""Check a completed preparation against its actual bases and the real CIFAR-10 split."""
import argparse
import sys
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lib import SEEDS, n, sha, state, ck, loadj, batch, install
from parents import groups_for, plan, initial_scores
from donors import build_maps


@torch.no_grad()
def audit(base_dir, inp, archive):
    torch.set_num_threads(4)
    data = n.load_data(archive)
    ds = n.Dataset(data, 'cpu')
    samples = np.load(inp / 'samples.npz', allow_pickle=False)
    np.testing.assert_array_equal(samples['val_ids'], data[3])
    np.testing.assert_array_equal(samples['labels'], ds.vy.numpy())
    banks = build_maps(ds.vy.numpy())
    with np.load(inp / 'donors.npz') as existing:
        for code, idx in banks.items():
            np.testing.assert_array_equal(idx, existing[code])
    checks = loadj(inp / 'checks.json')
    for seed in SEEDS:
        n.SEED = seed
        base = base_dir / f'K3B19_{seed}_A' / 'net100.pt'
        design = loadj(inp / str(seed) / 'design.json')
        net = install(seed, 'cpu')
        net.load_state_dict(ck(base)['model'])
        assert state(net[:20]) == design['prefix']
        groups, _ = groups_for(net, ds, seed)
        assert groups == design['groups']
        assert design['data'] == [plan(ds.train, e) for e in range(111, 121)]
        h = batch(net[:20], ds.vx)
        diffs = []
        for g in 'AB':
            rel = f'{seed}/{g}.pt'
            assert sha(inp / rel) == checks[rel]
            c = ck(inp / rel)
            net.load_state_dict(c['model'])
            assert c['step'] == 3520 and state(net[:20]) == c['prefix_sha256'] == design['prefix']
            assert c['gate'].flatten().nonzero().flatten().tolist() == groups[g]
            for k in ('m', 'v'):
                assert c[k].numel() == 1727962 and torch.isfinite(c[k]).all() and c[k].abs().sum() > 0
            assert (c['v'] >= 0).all()
            metrics = initial_scores(net, h, ds.vy, groups, g)
            for arm, vals in metrics.items():
                diff = np.abs(np.subtract(vals, design['initial'][arm]))
                assert diff[0] <= 2 and diff[1] < .002 and diff[2] < .0005, (seed, arm, diff)
                diffs.append(diff)
        print(f"PASS seed {seed}, 8 masks, 5000 images. Max |hits, CE, RMS| differences:",
              np.max(diffs, axis=0), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', type=Path, default=ROOT / 'base')
    ap.add_argument('--inputs', type=Path, default=ROOT / 'inputs')
    ap.add_argument('--archive', type=Path, default=ROOT / 'cifar-10-binary.tar.gz')
    a = ap.parse_args()
    audit(a.base, a.inputs, a.archive)
