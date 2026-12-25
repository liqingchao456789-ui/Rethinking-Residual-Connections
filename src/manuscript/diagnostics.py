"""Recompute the manuscript's post-hoc comparisons from paired, frozen predictions.

These checks neither fit a selector on test labels nor modify model predictions.
Percentages are averaged before rounding. A difference of percentages is in pp.
"""
import io
from statistics import mean

import numpy as np

from .records import SEEDS, avg, data, fmt, keyed, raw, test_rows


def compact(experiment, name):
    path = f"{experiment}/reference/compact/{name}.npz"
    with np.load(io.BytesIO(raw(path)), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def match(value, row):
    np.testing.assert_allclose(value, avg(row), atol=1e-7, rtol=0)
    return float(value)


def percent(flags):
    return 100.0 * float(np.mean(flags))


def frozen_selection():
    """Separate attenuation, readout refitting, and batch-normalization controls."""
    hard = compact("selection", "test")
    refit = compact("selection", "test_paired")
    bn = compact("selection", "test_bn")
    np.testing.assert_array_equal(hard["y"], refit["y"])
    np.testing.assert_array_equal(hard["y"], bn["y"])
    # refit rows are (BASE, L from parent A, L from parent B) within each seed.
    pairs = [1, 2, 4, 5, 7, 8]
    np.testing.assert_array_equal(hard["hit"], refit["hit"][pairs])
    np.testing.assert_array_equal(hard["order"], refit["keys"])
    results = keyed(test_rows("test_paired", "selection"), "level family metric")
    summary = keyed(test_rows("test_summary", "selection"), "level metric")
    calibration = keyed(test_rows("test_calibration", "selection"), "metric")
    values = {}
    for j, level in enumerate(("hard", "mild")):
        # SB suppresses B on the shortcut, i.e. it keeps A. SA keeps B.
        a, b = (hard["hit"][:, list(hard["order"]).index(level + suffix)]
                for suffix in ("_SB", "_SA"))
        fixed = np.where(refit["fix"][pairs, j, None], a, b)
        gate = np.where(refit["gate"][pairs, j], a, b)
        for key, hit in (("fixed", fixed), ("gate", gate), ("full", hard["hit"][:, 0])):
            values[level + "_" + key + "_pct"] = match(percent(hit), results[level, "L", key])
        values[level + "_gain_pp"] = match(
            percent(gate) - percent(fixed), results[level, "L", "gate_fixed"])
        if level == "mild":
            original = np.where(hard["gate"], a, b)
            original_fixed = np.where(hard["fixed"][:, None], a, b)
            values["mild_transfer_gain_pp"] = match(
                percent(original) - percent(original_fixed), summary[level, "gate_fixed"])

    # Both upper bounds use the true label. Neither is a deployable policy.
    shared_a, shared_b, own_a, own_b, full = bn["hit"].transpose(1, 0, 2)
    scores = {
        "pooled_fixed": np.where(bn["fix"][:, None], shared_a, shared_b),
        "pooled_gate": np.where(bn["gate"], shared_a, shared_b),
        "pooled_oracle": shared_a | shared_b,
        "separate_oracle": own_a | own_b,
        "full": full,
    }
    for name, hit in scores.items():
        values["bn_" + name + "_pct"] = match(percent(hit), calibration[name])
    values["bn_gain_pp"] = match(
        percent(scores["pooled_gate"]) - percent(scores["pooled_fixed"]), calibration["gate_fixed"])
    return values


def routing_thresholds():
    """Count the images where switching routes can change correctness, seed by seed."""
    d = compact("routing", "test")
    np.testing.assert_array_equal(d["seeds"], SEEDS)
    np.testing.assert_array_equal(d["arms"], list("IFG"))
    identity, fixed, gate = d["hit"].transpose(1, 0, 2)
    a, b = d["actions"][:, :2].transpose(1, 0, 2)
    np.testing.assert_array_equal(gate, np.where(d["choice"], a, b))
    # Quadrant means, gated network, skip-only regression. Each candidate omits
    # the other group. Compare its squared prediction error with its own baseline.
    err = d["recovery"][:, 2, 0].astype(np.float64)
    relative = err[:, :, 1] / np.maximum(err[:, :, 0], 1e-6)
    reconstructed = np.where(relative[:, 0] <= relative[:, 1], a, b)
    disagreement = a ^ b
    both = a & b
    rows = []
    for j, seed in enumerate(SEEDS):
        different = disagreement[j]
        count = int(different.sum())
        if not count:
            raise ValueError(f"seed {seed}: conditional accuracy is undefined")
        n_both = int(both[j].sum())
        hits = int((different & gate[j]).sum())
        rule_hits = int((different & reconstructed[j]).sum())
        needed = int(identity[j].sum()) - n_both
        np.testing.assert_equal(hits + n_both, gate[j].sum())
        np.testing.assert_equal(rule_hits + n_both, reconstructed[j].sum())
        rows.append(dict(seed=seed, n=int(a.shape[1]), both_correct=n_both,
                         only_one_correct=count, gate_hits=hits, reconstruction_hits=rule_hits,
                         extra_over_reconstruction=hits - rule_hits, required_hits=needed,
                         gap_to_identity=needed - hits, gate_conditional_pct=100 * hits / count,
                         reconstruction_conditional_pct=100 * rule_hits / count,
                         required_conditional_pct=100 * needed / count))
    # The shuffled-gate expectation is per model, preserving its observed A/B counts.
    p = d["choice"].mean(1)
    shuffle = 100 * np.mean(p * a.mean(1) + (1 - p) * b.mean(1))
    routes = keyed(test_rows("routes", "routing"), "metric")
    policy = keyed(test_rows("reconstruction_policy", "routing"), "scale policy metric")
    net_pp = percent(gate) - percent(reconstructed)
    match(-net_pp, policy["quadrant", "skip", "minus_learned"])
    # Split the paired difference on the original test-set denominator. On an
    # image where A and B agree in correctness, switching routes cannot help.
    delta = gate.astype(np.int16) - identity.astype(np.int16)
    different_pp = percent(delta * disagreement)
    same_pp = percent(delta * ~disagreement)
    np.testing.assert_allclose(different_pp + same_pp, percent(gate) - percent(identity),
                               rtol=0, atol=1e-10)
    values = dict(
        gate_minus_identity_different_correctness_pp=different_pp,
        gate_minus_identity_same_correctness_pp=same_pp,
        by_seed=rows, disagreement_pct=match(percent(disagreement), routes["disagreement"]),
        gate_conditional_pct=mean(row["gate_conditional_pct"] for row in rows),
        reconstruction_conditional_pct=mean(row["reconstruction_conditional_pct"] for row in rows),
        gate_pct=match(percent(gate), routes["G"]), fixed_pct=match(percent(fixed), routes["F"]),
        identity_pct=match(percent(identity), routes["I"]), shuffle_pct=match(shuffle, routes["shuffle"]),
        gate_minus_shuffle_pp=match(percent(gate) - shuffle, routes["G_minus_shuffle"]),
        gate_minus_identity_pp=match(percent(gate) - percent(identity), routes["G_minus_I"]),
        gate_minus_reconstruction_pp=net_pp,
    )
    return values


def example():
    """Enumerate the four equiprobable inputs of the unscaled and rescaled toy blocks."""
    cases = []
    for a in (1, 3):
        for label in (-1, 1):
            b = a + 0.1 * label
            x = np.array([a, b])
            kept = np.array([1.0, 0.0]) * x
            branch = np.array([0.0, -a])
            full = np.maximum(x + branch, 0)
            off = np.maximum(kept + branch, 0)
            relearned = np.maximum(kept + np.array([0.0, b - a]), 0)
            scale = np.linalg.norm(x) / np.linalg.norm(kept)
            matched = np.maximum(scale * kept + branch, 0)
            np.testing.assert_allclose(relearned, full)
            np.testing.assert_allclose(off, [a, 0])
            np.testing.assert_allclose(matched, [np.linalg.norm(x), 0])
            cases.append(dict(a=a, label=label, b=b, full_second=float(full[1]),
                              masked_second=float(off[1]), relearned_second=float(relearned[1]),
                              matched_first=float(matched[0])))
    np.testing.assert_array_equal([t["full_second"] > 0 for t in cases], [False, True] * 2)
    np.testing.assert_allclose([t["masked_second"] for t in cases], 0)
    np.testing.assert_allclose([t["relearned_second"] for t in cases], [0, 0.1] * 2)
    if len({t["matched_first"] for t in cases}) != len(cases):
        raise ValueError("Matched first outputs must be distinct for this example")
    target = np.array([t["b"] for t in cases])
    mse = float(np.mean((target - [t["a"] for t in cases]) ** 2))
    return dict(cases=cases, mse=mse, variance=float(target.var()), r2=1 - mse / float(target.var()))


def compute():
    z = [r for r in data("validation/geometry") if r["mask"] == "Z"]
    if len(z) != 6:
        raise ValueError("Expected two Z models per seed")
    direct = mean(100 * (1 - float(r["error_squared"]) / float(r["target_squared"])) for r in z)
    scaled = mean(100 * float(r["cosine"]) ** 2 for r in z)
    frozen = frozen_selection()
    routing = routing_thresholds()
    toy = example()
    print(f"Validation error reduction: {direct:.2f}% unscaled, {scaled:.2f}% with one scalar per model")
    print("Frozen L / oracle (%)  shared BN", fmt(frozen["bn_pooled_oracle_pct"]),
          "| separate BN", fmt(frozen["bn_separate_oracle_pct"]))
    print("Seed | one correct | gate (%) | needed (%) | net shortfall | extra vs reconstruction")
    for row in routing["by_seed"]:
        print(row["seed"], row["only_one_correct"], fmt(row["gate_conditional_pct"]),
              fmt(row["required_conditional_pct"]), row["gap_to_identity"],
              row["extra_over_reconstruction"], sep=" | ")
    print("Gate (pp) vs shuffle", fmt(routing["gate_minus_shuffle_pp"], signed=True),
          "| vs reconstruction", fmt(routing["gate_minus_reconstruction_pp"], signed=True),
          "| vs identity", fmt(routing["gate_minus_identity_pp"], signed=True))
    print("Two-channel example: R²", fmt(toy["r2"], 3), "| 4 distinct matched outputs")
    return dict(validation=dict(direct_reduction_pct=direct, scaled_reduction_pct=scaled),
                frozen_selection=frozen, routing=routing, two_channel_example=toy)
