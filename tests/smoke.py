"""CPU test of both optimizers, gate semantics and freezing, using synthetic images only."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from warmup import network as base
from lib import MASKS, columns, cpustate, n, parts, state
from steps import configure, freeze_check, start, train_mode
from parents import split_pair
from donors import build_maps
from test_design import maps


def step(engine, x, y, lr=1e-4):
    count = int(engine.count)
    engine.rate.fill_(lr)
    engine.step(x, y)
    assert int(engine.count) == count + 1 and torch.isfinite(engine.w).all()


def run():
    torch.set_num_threads(2)
    torch.manual_seed(700)
    x = torch.randn(4, 3, 32, 32).contiguous(memory_format=torch.channels_last)
    y = torch.tensor([0, 3, 8, 1])
    seed = 23
    warm = base.Engine(seed, "A", 3, 19, "cpu")
    stage = n.Engine(seed, "A", 3, 19, "cpu")
    assert state(warm.net) == state(stage.net)
    assert [base.lr_for(k) for k in (1, 50, 51, 75, 76, 100)] == [.001, .001, .0001, .0001, .00001, .00001]
    assert n.lr_for(1) == n.lr_for(20) == 1e-4
    old = state(warm.net[:20], "params")
    step(warm, x, y)
    assert state(warm.net[:20], "params") != old
    first = {"model": cpustate(warm.net)}
    del warm
    active = configure(stage, "J")
    groups = split_pair(np.linspace(0, 1, 32), seed)
    for origin in "AB":
        before = start(stage, seed, first, groups[origin], active)
        assert int(stage.count) == 0 and not stage.v.any() and not stage.q.any()
        train_mode(stage.net, "J")
        step(stage, x, y)
        freeze_check(before, parts(stage.net), "J")
        # A synthetic one-batch optimizer is intentionally advanced to the fork step.
        parent = dict(model=cpustate(stage.net), prefix_sha256=before["prefix"],
                      m=stage.v.clone(), v=stage.q.clone(), step=3520)
        for policy in "FDJ":
            e = n.Engine(seed, "A", 3, 19, "cpu")
            trainable = configure(e, policy)
            assert int(trainable.sum()) == {"F":18560, "D":1610890, "J":1629450}[policy]
            for mask, channels in zip(MASKS, (16, 0, 32, 16)):
                cols = columns(groups, origin, mask)
                assert len(cols) == channels
                prev = start(e, seed, parent, cols, trainable)
                assert not e.v[~trainable].any() and not e.q[~trainable].any()
                assert int(e.count) == 3520
                e.net.eval()
                with torch.no_grad():
                    h = e.net[:20](x)
                    b = e.net[20]
                    expected = torch.zeros_like(h)
                    expected[:, cols] = h[:, cols]
                    torch.testing.assert_close(b(h), (expected + b.branch(h)).relu())
                train_mode(e.net, policy)
                step(e, x, y)
                end = parts(e.net)
                freeze_check(prev, end, policy)
                assert (end["Dp"] != prev["Dp"]) == (policy in "DJ")
                assert (end["Db"] != prev["Db"]) == (policy in "DJ")
                assert (end["Fp"] != prev["Fp"]) == (policy in "FJ")
                assert (end["Fb"] != prev["Fb"]) == (policy in "FJ")
    assert set(build_maps(np.repeat(np.arange(10), 500))) == {
        "skip_cross", "skip_same", "F_cross", "F_same"}
    assert maps(np.repeat(np.arange(10), 1000))
    print("PASS CPU | full-network Adam, two independent forks, 24 mask/update conditions, donor maps.")
    print("Synthetic batches check the code path only. No experimental score was generated.")


if __name__ == "__main__":
    run()
