"""Separate N/B/F/C/D/J study. Compact each prediction to one correctness bit."""
import csv
from pathlib import Path
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (23, 41, 67)
ARMS = ("AA", "AB", "BB", "BA")
MODES = "NBFCDJ"


def write(file, rows):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def export_legacy(folder, output):
    """Read the original layered-freezing output, preserving split and model pairing."""
    records = {}
    for split in ["validation", "test"]:
        n = 5000 if split == "validation" else 10000
        correct = np.zeros((3, 6, 4, n), dtype=bool)
        for i, seed in enumerate(SEEDS):
            root = folder / "results" / str(seed)
            cal = np.load(root / "mechanism/val.npz")
            hold = np.load(folder / f"analysis/holdout/{seed}.npz")
            y = cal["labels"] if split == "validation" else hold["y"]
            assert len(y) == n and np.all(np.bincount(y) == n // 10)
            for j, mode in enumerate(MODES):
                for k, arm in enumerate(ARMS):
                    tag = mode + "_" + arm
                    if split == "test":
                        z = hold[tag]
                    elif mode == "N":
                        z = cal[tag + "_0"]
                    else:
                        z = np.load(root / "val" / (tag + ".npz"))["logits"]
                    assert z.shape == (n, 10) and np.isfinite(z).all()
                    correct[i, j, k] = z.argmax(axis=-1) == y
        records[split] = correct
    np.savez_compressed(output, **records)


def summarize(data, folder):
    detail, summary = [], []
    for split, n in (("validation", 5000), ("test", 10000)):
        hit = data[split]
        assert hit.shape == (3, 6, 4, n) and hit.dtype == np.bool_
        for j, mode in enumerate(MODES):
            acc = hit[:, j].mean(-1) * 100
            for i, seed in enumerate(SEEDS):
                detail.append(dict(split=split, seed=seed, policy=mode,
                                   **{arm: acc[i, k] for k, arm in enumerate(ARMS)}))
            keep = acc[:, [0, 2]].mean()
            switch = acc[:, [1, 3]].mean()
            summary.append(dict(split=split, policy=mode, keep=keep, switch=switch,
                                switch_minus_keep=switch - keep))
    write(folder / "by_seed.csv", detail)
    write(folder / "summary.csv", summary)
    return summary


def replay():
    ref = ROOT / "reference"
    with np.load(ref / "records/freeze.npz") as records:
        got = summarize(records, ROOT / "replayed/freeze")
    with (ref / "tables/freeze/test_original.csv").open(encoding="utf-8-sig") as f:
        original = {v["条件"]: v for v in csv.DictReader(f)}
    assert set(original) == set(MODES)
    for row in got:
        if row["split"] != "test":
            continue
        ref_row = original[row["policy"]]
        for name, field in [("keep", "保持均值"), ("switch", "换组均值"), ("switch_minus_keep", "平均差")]:
            assert abs(row[name] - float(ref_row[field])) < 1e-8
    print("PASS freezing | 72 conditions on each split | all 6 test means and paired differences")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-legacy", type=Path)
    a = ap.parse_args()
    if a.export_legacy:
        export_legacy(a.export_legacy, ROOT / "freeze.npz")
    else:
        replay()
