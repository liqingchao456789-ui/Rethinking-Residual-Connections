"""Optional full-network check of measured branch-input replacements after a local run.

Send original recipient and donor images through the whole network together, replacing
activations with a pre-hook on the residual branch. No prefix cache or graph replay.
This check reads trusted checkpoints from this experiment only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / 'branch_bn'
ARCHIVE = 'c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_images(path, core, split):
    if split == 'validation':
        names = [f'data_batch_{i}.bin' for i in range(1, 6)]
        with np.load(core / 'inputs/samples.npz', allow_pickle=False) as ref:
            ids = ref['val_ids']
    else:
        names, ids = ['test_batch.bin'], np.arange(10_000)
    with tarfile.open(path, 'r|gz') as archive:
        items = {Path(m.name).name: np.frombuffer(archive.extractfile(m).read(), np.uint8)
                 for m in archive if Path(m.name).name in names}
    raw = np.concatenate([items[k].reshape(-1, 3073) for k in names])[ids]
    x = torch.tensor(raw[:, 1:].reshape(-1, 3, 32, 32), dtype=torch.float32) * (1 / 255)
    x -= torch.tensor([.4914, .4822, .4465])[None, :, None, None]
    x /= torch.tensor([.2470, .2435, .2616])[None, :, None, None]
    return x, raw[:, 0]


def replacement(columns, n):
    def hook(module, args):
        value, = args
        assert len(value) == 2 * n
        new = value.clone()
        new[:n, columns] = value[n:, columns]
        return (new,)
    return hook


def endpoint(network, seed, origin, mask, groups, device):
    tag = 'B' + origin + mask
    folder = B / 'runs' / str(seed)
    weights = folder / (tag + '.pt')
    assert sha(weights) == json.loads((folder / (tag + '.json')).read_bytes())['hashes'][tag + '.pt']
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model = network.model(seed, 'A')
    model.load_state_dict(state['model'], strict=True)
    other = 'B' if origin == 'A' else 'A'
    expected = {'H': groups[origin], 'Z': [], 'L': list(range(32)), 'S': groups[other]}[mask]
    gate = torch.zeros(1, 32, 1, 1)
    gate[:, expected] = 1
    assert torch.equal(gate, state['gate'])
    model[20].gate = gate
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def compare(model, images, data, groups, origin, rec, device):
    def forward(ids):
        x = images[ids].to(device, memory_format=torch.channels_last)
        return model(x).argmax(1).cpu().numpy()
    normal = forward(rec)
    checked = []
    for role in (origin, 'B' if origin == 'A' else 'A'):
        handle = model[20].branch.register_forward_pre_hook(replacement(groups[role], len(rec)))
        try:
            for kind in ('same', 'cross'):
                for donor in data['F_' + kind]:
                    pair = np.concatenate((rec, donor[rec]))
                    checked.append(forward(pair)[:len(rec)])
        finally:
            handle.remove()
    return normal, np.stack(checked).reshape(2, 2, 9, len(rec))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=Path, default=ROOT)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    args = parser.parse_args()
    path = args.data or args.core / 'cifar-10-binary.tar.gz'
    if not (B / 'probes/B/done.json').is_file():
        raise SystemExit('Requires a completed branch_bn run. Use reproduce.py verify to replay the published tables.')
    assert sha(path) == ARCHIVE
    sys.path.insert(0, str(args.core / 'src'))
    import network
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    count = np.zeros(2, dtype=np.int64)
    mismatches = np.zeros(2, dtype=np.int64)
    for split in ('validation', 'test'):
        images, labels = load_images(path, args.core, split)
        p = B / 'probes/B' / (split + '.npz')
        assert sha(p) == json.loads((p.parent / 'done.json').read_bytes())[p.name]
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        np.testing.assert_array_equal(data['y'], labels)
        assert list(data['roles']) == ['old', 'other'] and list(data['kinds']) == ['same', 'cross']
        rec = np.concatenate([np.flatnonzero(labels == c)[:5] for c in range(10)])
        assert (labels[data['F_same'][:, rec]] == labels[rec]).all()
        assert (labels[data['F_cross'][:, rec]] != labels[rec]).all()
        for i, seed in enumerate((23, 41, 67)):
            assert data['seeds'][i] == seed
            groups = json.loads((args.core / 'inputs' / str(seed) / 'design.json').read_bytes())['groups']
            for j, origin in enumerate('AB'):
                for k, mask in enumerate('HZLS'):
                    assert data['masks'][k] == mask
                    model = endpoint(network, seed, origin, mask, groups, args.device)
                    normal, measured = compare(model, images, data, groups, origin, rec, args.device)
                    baseline = data['normal'][i, j, k][rec]
                    expected = data['pred'][i, j, k][..., rec]
                    count += [normal.size, measured.size]
                    mismatches += [(normal != baseline).sum(), (measured != expected).sum()]
                    del model
            print(split, seed, 'cumulative counts', count.tolist(), 'class mismatches', mismatches.tolist(), flush=True)
    assert count.tolist() == [2400, 86400]
    print('Normal / intervention class mismatches', mismatches.tolist())
    if mismatches.any():
        print('Inspect prediction differences. Numerical precision and batch size can affect class ties.')
    else:
        print('PASS all full-network checks match cached branch intervention predictions.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Keep assertions enabled.')
    main()
