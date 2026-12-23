"""Export and independently replay the paper's paired image statistics on a CPU."""
import argparse
from pathlib import Path
import numpy as np
import analyze as analysis

SEEDS = [23, 41, 67]
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def export(folder, split, destination):
    """Use original raw inference files, never the published tables, for the records."""
    analysis.RES = Path(folder)
    raw, delta, y, *_ = analysis.stack_seeds(SEEDS, split)
    data = {"y": y.astype(np.uint8), "correct": (raw["acc"] > 0).astype(np.uint8)}
    for prefix, values in [("", raw), ("delta_", delta)]:
        if not values:
            continue
        for role in ("old", "other"):
            for kind in ("same", "cross"):
                key = role + "_" + kind
                normal = raw["acc"] if not prefix else raw["acc"][:, :, 1]
                count = (normal - values[key]) * 9 / 100
                np.testing.assert_allclose(count, np.rint(count), atol=1e-9)
                assert count.min() >= -1e-8 and count.max() <= 9 + 1e-8
                data[prefix + key] = np.rint(count).astype(np.uint8)
    # Only the overall image-wise means of these two CE measures enter the CIs.
    for name in ("ce", "old_ce_excess"):
        data[name] = raw[name].mean(axis=(0, 1))
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / (split + ".npz"), **data)


def unpack(file, split):
    with np.load(file, allow_pickle=False) as src:
        n = 5000 if split == "validation" else 10000
        y = src["y"]
        assert len(y) == n and np.all(np.bincount(y) == n // 10)
        hits = src["correct"]
        assert hits.shape == (3, 2, 2, 4, n) and hits.max() <= 1
        raw = {"acc": hits.astype(float) * 100}
        delta = {}
        for prefix, values in [("", raw), ("delta_", delta)]:
            if prefix and split != "validation":
                continue
            normal = raw["acc"] if not prefix else raw["acc"][:, :, 1]
            for role in ("old", "other"):
                for kind in ("same", "cross"):
                    key = role + "_" + kind
                    count = src[prefix + key]
                    assert count.shape == normal.shape and count.max() <= 9
                    values[key] = normal - count.astype(float) / 9 * 100
                values[role + "_excess"] = values[role + "_cross"] - values[role + "_same"]
            values["specific_excess"] = values["old_excess"] - values["other_excess"]
        for name in ("ce", "old_ce_excess"):
            raw[name] = src[name][None, None]
            assert raw[name].shape == (1, 1, 2, 4, n)
    return raw, delta, y


def replay(split, output):
    raw, delta, y = unpack(REF / "records" / (split + ".npz"), split)
    rows = analysis.estimates(raw, delta, y, SEEDS)
    def index(row):
        return row["policy"], row["term"], row["metric"]
    expected = {index(row): row for row in analysis.read(REF / "tables" / split / "intervals.csv")}
    assert set(expected) == set(map(index, rows)) and len(rows) == len(expected)
    for row in rows:
        ref = expected[index(row)]
        for stat in ("mean", "lo", "hi"):
            np.testing.assert_allclose(row[stat], float(ref[stat]), rtol=0, atol=1e-8, err_msg=str(index(row)))
    # Check every seed/direction too. Pooled CE fields do not carry seed-specific values.
    by_model = {k: v for k, v in raw.items() if v.shape[0] == 3}
    endpoints, contrasts = analysis.condition_rows(by_model, SEEDS)
    for group, records, key in [("endpoints", endpoints, "mask"), ("effects", contrasts, "effect")]:
        def row_id(r):
            return tuple(r[k] for k in ("seed", "origin", "policy", key))
        prev = {row_id(r): r for r in analysis.read(REF / "tables" / split / (group + ".csv"))}
        assert len(records) == len(prev)
        for r in records:
            target = prev[row_id(r)]
            assert all(abs(r[k] - float(target[k])) < 1e-8 for k in by_model), row_id(r)
    analysis.write(output / split / "intervals.csv", rows)
    analysis.write(output / split / "endpoints.csv", endpoints)
    analysis.write(output / split / "effects.csv", contrasts)
    values = {index(row): row for row in rows}
    print(f"PASS {split} | {len(y)} images | {len(rows)} paired estimates and 95% intervals")
    print("mask     D (%)     J (%)     J-D (pp)     Q (pp)")
    for k in analysis.K:
        acc = [values[m, k, "acc"]["mean"] for m in ("D", "J", "J-D")]
        q = values["J-D", k, "old_excess"]["mean"]
        print(f"{k:<6} {acc[0]:8.3f}  {acc[1]:8.3f}     {acc[2]:+7.3f}     {q:+7.3f}")
    z = values["J-D", "remove_off", "old_excess"]
    print("Q(Z) - Q(H) = {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] pp".format(**z), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, help="Path to completed 3-seed results/ to compress")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    for split in ("validation", "test"):
        if args.export:
            export(args.export, split, args.output or ROOT / "records")
        else:
            replay(split, args.output or ROOT / "replayed")
