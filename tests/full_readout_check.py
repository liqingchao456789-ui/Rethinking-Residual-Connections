"""Optional independent check after rerunning the nine networks and extracting features.

Unlike the offline summary checks, this uses raw training and evaluation activations.
It fits augmented least-squares systems directly, without the main covariance solver.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def arrays(path, fields=None):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (fields or data.files)}


def independent_errors(train, sets, members):
    """Measure both directions. Index 0 always means keep A, predict B."""
    a = train.reshape(-1, 64).astype(np.float64)
    center = a.mean(axis=0)
    a -= center
    scale = np.sqrt(np.einsum("nc,nc->c", a, a) / len(a)).clip(1e-6)
    a /= scale
    results = [np.empty((2, 3, len(x))) for x in sets]
    z = [(x.reshape(-1, 64).astype(np.float64) - center) / scale for x in sets]
    other = sorted(set(range(32)).difference(members))
    assert len(other) == len(members) == 16
    for side, (keep, target) in enumerate(((members, other), (other, members))):
        for obs, result in zip(z, results):
            result[side, 0] = (obs[:, target] ** 2).reshape(obs.shape[0] // 4, -1).mean(axis=1)
        for include_branch in (0, 1):
            src = keep + (list(range(32, 64)) if include_branch else [])
            # For mean squared loss, add sqrt(n * lambda) times the identity.
            lhs = np.vstack((a[:, src], np.sqrt(len(a) * .001) * np.eye(len(src))))
            rhs = np.vstack((a[:, target], np.zeros((len(src), len(target)))))
            coef, _, rank, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
            del lhs, rhs
            assert rank == len(src)
            for obs, result in zip(z, results):
                diff = (obs[:, target] - obs[:, src] @ coef).reshape(obs.shape[0] // 4, -1)
                result[side, 1 + include_branch] = np.mean(diff ** 2, axis=1)
    return results


def select(err):
    err = err.astype(np.float64)
    ratios = err[:, 1:] / np.maximum(err[:, 0:1], 1e-6)
    return ratios[0] <= ratios[1]


def main(root):
    splits = ("validation", "test")
    compact = {s: arrays(root / "replayed" / "compact" / f"{s}.npz") for s in splits}
    total, maximum = 0, 0.
    flips = {s: np.zeros(2, dtype=np.int64) for s in splits}
    for i, seed in enumerate((23, 41, 67)):
        for j, arm in enumerate("IFG"):
            key = f"{seed}_{arm}"
            members = json.loads((root / "runs" / key / "config.json").read_bytes())["group_A"]
            train = arrays(root / "records" / f"{key}_train.npz", ["features"])["features"]
            assert train.shape == (45000, 2, 4, 64)
            raw = {s: arrays(root / "records" / f"{key}_{s}.npz") for s in splits}
            for s in splits:
                item, saved = raw[s], compact[s]
                assert saved["seeds"][i] == seed and saved["arms"][j] == arm
                np.testing.assert_array_equal(item["y"], saved["y"])
                hits = item["logits"].argmax(axis=2) == item["y"]
                np.testing.assert_array_equal(hits[0], saved["hit"][i, j])
                if arm == "G":
                    assert item["order"][1:3].tolist() == ["A", "B"]
                    np.testing.assert_array_equal(hits[1:], saved["actions"][i])
            for k in range(2):
                evaluation = [raw[s]["features"][:, k] for s in splits]
                errors = independent_errors(train[:, k], evaluation, members)
                for s, full in zip(splits, errors):
                    cached = compact[s]["recovery"][i, j, k]
                    np.testing.assert_allclose(cached, full, atol=2e-6, rtol=1e-6)
                    maximum = max(maximum, np.max(np.abs(full - cached)))
                    total += full.size
                    if arm == "G":
                        flips[s] += np.count_nonzero(select(full) != select(cached), axis=1)
            del train, raw, evaluation
            print(key, "cumulative elements", total, flush=True)
    assert total == 1_620_000
    for s in splits:
        print(s, "float64 vs stored decisions differing (skip, skip + branch)", flips[s].tolist())
    print("PASS independent readout fit", total, "maximum absolute error", maximum)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "routing")
    args = parser.parse_args()
    if not (args.root / "records" / "23_I_train.npz").is_file():
        raise SystemExit("This extra check needs a local rerun of python followups.py routing. "
                         "Use python reproduce.py verify for offline replay.")
    main(args.root)
