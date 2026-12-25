"""Draw Fig. 1–5 in paper order. Numerical charts read release records at runtime."""

import csv
import io
from statistics import mean

import numpy as np

from .draw import (
    arrow,
    axis,
    black,
    blue,
    circ,
    end,
    errbar,
    gray,
    junction,
    label,
    light,
    make_ramp,
    marker,
    mathtext,
    orange,
    path,
    plus,
    rect,
    start,
    stroke,
    text,
    unit,
    wh,
)
from .records import avg, data, fmt, keyed, num, raw, seeds, test_rows


def fig1():
    """Algebraic example from Section 1.1.2, independent of the training runs."""
    start(1, 100)
    for j, (x, k, s) in enumerate([(1.4, "a", "恒等跳连"), (158, "b", "关闭跳连")]):
        label(x, 8, k, s, 145)
        px = x + 21
        py = 52
        xsum = x + 117
        text(x + 5, py, "x", 12.1, f="TI")
        stroke(x + 12, py, px, py, black, 0.92)
        if not j:
            path([(px, py), (px, 29), (xsum, 29), (xsum, py - 6.5)], blue, 1.08, 4.3)
            text((px + xsum) / 2, 21.4, "x", 11.3, f="TI")
        else:
            path([(px, py), (px, 29), (x + 56, 29)], gray, 0.87, tip=False)
            path([(x + 81, 29), (xsum, 29), (xsum, py - 6.5)], "#888888", 0.83, 3.6, (3, 1.8), False)
            stroke(x + 56, 29, x + 77, 19.2, gray, 0.94)
            for z in (x + 56, x + 81):
                circ(z, 29, 1.62, wh, gray, 0.76)
        path([(px, py), (px, 67), (x + 47, 67)])
        junction(px, py)
        rect(x + 47, 58, 44, 18, wh, black, 0.8)
        mathtext(x + 69, 67, [("F", "TI"), ("(", "T"), ("x", "TI"), (")", "T")], 11.5)
        path([(x + 91, 67), (xsum, 67), (xsum, py + 6.5)])
        plus(xsum, py)
        arrow(xsum + 6.5, py, x + 139, py)
        text(x + 145, py, "z", 12.2, f="TI")
        rhs = (
            [("z", "TI"), (" = ", "T")]
            + ([("x", "TI"), (" + ", "T")] if j == 0 else [])
            + [("F", "TI"), ("(", "T"), ("x", "TI"), (")", "T")]
        )
        mathtext(x + 73, 91, rhs, 11.1)
    label(315, 8, "c", "负向修正", 145)
    a = 323
    b = 454
    v = a + 0.2 * (b - a)
    stroke(a, 24, a, 78, gray, 0.57)
    stroke(b, 29, b, 52, "#999999", 0.55, (2.2, 2))
    stroke(v, 52, v, 75, "#999999", 0.55, (2.2, 2))
    arrow(a, 29, b, 29, blue, 1.43, 5.4)
    arrow(b, 52, v, 52, orange, 1.45, 5.4)
    arrow(a, 75, v, 75, black, 1.24, 5.1)
    mathtext((a + b) / 2, 21, [("x", "TI"), (" = 1", "T")], 10.65)
    mathtext((v + b) / 2, 43, [("F", "TI"), ("(", "T"), ("x", "TI"), (") = −0.8", "T")], 10.55)
    mathtext((a + b) / 2, 91, [("z", "TI"), (" = 0.2", "T")], 11.1)
    end()


def fig2():
    """Literature comparison, Zhang et al. [5], arXiv v5 HTML, Tables 1 and 4(a)."""
    source = list(csv.DictReader(io.StringIO(raw("reference/paper/mae.csv").decode("utf-8"))))
    # Table numbering refers to the linked arXiv v5 HTML version.
    provenance = {"b": ("1", "ImageNet-1K"), "c": ("4(a)", "ImageNet-100")}
    for row in source:
        if (row["source_table"], row["dataset"]) != provenance[row["panel"]]:
            raise ValueError("Figure 2: source table or dataset does not match the panel")
    deltas = [
        (v["label"], float(v["value"]))
        for v in source
        if v["panel"] == "b" and v["quantity"] == "delta_pp"
    ]
    scores = [
        (v["label"], float(v["value"]))
        for v in source
        if v["panel"] == "c" and v["quantity"] == "accuracy_percent"
    ]
    assert len(deltas) == 3 and len(scores) == 2
    start(2, 120)
    label(1.4, 8, "a", "编码器与解码器", 139)
    unit(3, 26, 56, 20, "浅层表示")
    unit(3, 80, 56, 20, "末层表示")
    unit(87, 80, 46, 20, "解码器")
    path([(59, 36), (110, 36), (110, 80)], blue, 1.1, 4.6)
    text(95, 27, "长连接", 8.7)
    arrow(31, 46, 31, 80, black, 0.91)
    text(38, 62, "跳连逐层衰减", 8.6, "l")
    arrow(59, 90, 87, 90, black, 0.88)
    label(146, 8, "b")
    text(164, 8, "ImageNet-1K", 9.65, "l")
    fx = axis(199, 288, 92, -10, 40, [-10, 0, 20, 40], top=22, ref=0, zero=True)
    for y, (txt, val) in zip((33, 55, 77), deltas, strict=True):
        text(193, y, txt, 8.85, "r")
        a, b = fx(0), fx(val)
        rect(min(a, b), y - 4.4, abs(a - b), 8.8, blue if val > 0 else orange)
        text(max(a, b) + 4.4, y, fmt(val, 1, True), 8.65, "l")
    text(244, 113, "准确率变化（百分点）", 8.7)
    label(322, 8, "c")
    text(340, 8, "ImageNet-100", 9.65, "l")
    fx = axis(356, 447, 92, 0, 100, [0, 50, 100], top=22, ref=0, zero=True)
    for y, (lab, val), col in zip((39, 70), scores, (blue, "#858585"), strict=True):
        text(349, y, lab, 8.85, "r")
        rect(fx(0), y - 5.6, fx(val) - fx(0), 11.2, col)
        text(fx(val) + 3.9, y, fmt(val, 1), 8.7, "l")
    text(400, 113, "线性探测准确率（%）", 8.7)
    end()


seed_marker = ["o", "s", "^"]
seed_line = [(), (4, 2.3), (1.45, 1.45)]
seed_fill = [True, False, False]
seed_col = [black, "#484848", "#424242"]


def plotpair(x, y, title, k, rows, lim, tk):
    label(x, y, k, title, 142.0, 9.4)
    left = x + 20.5
    right = x + 132
    top = y + 33
    bottom = y + 97
    sy = lambda v: bottom - v / lim * (bottom - top)
    xx = [left + 21, right - 21]
    for tick in tk:
        yp = sy(tick)
        if tick > 0:
            stroke(left, yp, right, yp, light, 0.41)
        text(left - 4.7, yp, str(tick), 8.1, "r")
        stroke(left - 2, yp, left, yp, black, 0.59)
    stroke(left, top, left, bottom, black, 0.6)
    stroke(left, bottom, right, bottom, black, 0.6)
    for pt, lab in zip(xx, ("另一组关闭", "另一组接通")):
        stroke(pt, bottom, pt, bottom + 2.35, black, 0.59)
        text(pt, bottom + 9.2, lab, 8.4)
    for j in range(3):
        shift = ([-4.3, 0, 4.3] if k == "c" else [0, 2.0, -2.0])[j]
        sx = xx[0] + shift
        ex = xx[1] + shift
        ya, yb = (sy(seeds(row)[j]) for row in rows)
        assert ya < yb
        stroke(sx, ya, ex, yb, seed_col[j], 0.91, seed_line[j])
        for u, v in ((sx, ya), (ex, yb)):
            marker(u, v, seed_marker[j], seed_col[j], 2.06, seed_fill[j], 0.9)
    return [avg(t) for t in rows]


def fig3():
    """Freezing and the main experiment are distinct runs, shown in separate panels."""
    start(3, 269)
    fr = keyed(test_rows("freeze/summary"), "policy")
    bn = keyed(test_rows("test_bn", "branch_bn"), "comparison condition")
    se = keyed(
        [r for r in test_rows("test_sensitivity", "branch_bn") if r["role"] == "old"],
        "comparison condition",
    )
    swaps = data("splice/branch_swap")
    label(1.25, 8, "a", "跳连掩码", 151)
    x1 = 80.7
    x2 = 131.7
    for x, t in [(24, "条件"), (x1, "原组"), (x2, "另一组")]:
        text(x, 28, t, 8.9)
    stroke(3, 36, 155, 36, "#929292", 0.53)
    for k, (code, lab) in enumerate(zip("HZLS", ("保持", "移除", "新增", "切换"))):
        yy = 46 + 17.6 * k
        text(9, yy, code, 9, "l")
        text(23, yy, lab, 8.85, "l")
        for x, open_ in [(x1, code in "HL"), (x2, code in "LS")]:
            marker(x, yy, "s", black, 3.55, open_, 0.8)
    stroke(3, 109, 155, 109, "#929292", 0.53)
    for x, solid, lab in [(35, True, "直通"), (96, False, "关闭")]:
        marker(x, 121.4, "s", black, 3.0, solid, 0.8)
        text(x + 8.6, 121.4, lab, 8.5, "l")
    label(174, 8, "b", "换组后的分层冻结对照", 280)
    fx = axis(266, 427, 107, 0, 100, [0, 25, 50, 75, 100], top=20, ref=0, zero=True)
    for j, (k, t) in enumerate(
        zip(
            "NBFCDJ",
            [
                "不更新",
                "仅校准后续 BN",
                "仅训练分支",
                "训练分支后校准 BN",
                "仅训练后续层",
                "联合训练",
            ],
        )
    ):
        y = 26 + 14.45 * j
        v = float(fr[k]["switch"])
        text(260, y, t, 8.67, "r")
        marker(fx(v), y, "o", blue, 2.62, True, 0.65)
        text(456.3, y, fmt(v), 8.6, "r")
    text(345, 128.1, "测试准确率（%）", 8.7)
    base = 153
    for x, no, j in zip((22, 115, 208), [23, 41, 67], range(3)):
        stroke(x, 171, x + 21, 171, seed_col[j], 0.91, seed_line[j])
        marker(x + 10.5, 171, seed_marker[j], seed_col[j], 2.06, seed_fill[j], 0.9)
        text(x + 27, 171, f"种子 {no}", 8.45, "l")
    r1 = plotpair(
        1.25,
        base,
        "额外增益（百分点）",
        "c",
        [bn["J-minus-D", k] for k in ("off", "on")],
        3,
        [0, 1, 2, 3],
    )
    r2 = plotpair(
        150,
        base,
        "敏感度增量（百分点）",
        "d",
        [se["J-minus-D", k] for k in ("off", "on")],
        18,
        [0, 6, 12, 18],
    )
    assert [fmt(k) for k in r1 + r2] == ["2.53", "0.75", "14.14", "3.57"]
    label(302, base, "e", "分支互换与 BN 校准", 160, 9.4)
    for x, style, lab in ((333, 0, "校准前"), (400, 1, "校准后")):
        rect(x, 167.8, 10, 6.4, blue if style else wh, blue if style else black, 0.72)
        text(x + 14.4, 171, lab, 8.45, "l")
    fx = axis(346, 437, 238, 0, 12, [0, 5, 10], top=183, ref=0, zero=True)
    for j, (src, tgt) in enumerate([("H", "Z"), ("Z", "H")]):
        yy = 195.9 + j * 28.2
        text(309.5, yy, src, 8.8)
        arrow(316, yy, 328, yy, black, 0.82, 3.85)
        text(335.5, yy, tgt, 8.8)
        for i, step in enumerate(["0", "352"]):
            sub = [
                float(r["cost"])
                for r in swaps
                if r["target"] == tgt and r["donor"] == src and r["step"] == step
            ]
            assert len(sub) == 6
            val = mean(sub)
            y = yy + (-5.1 if i == 0 else 5.1)
            rect(
                fx(0),
                y - 3.55,
                fx(val) - fx(0),
                7.1,
                wh if not i else blue,
                black if not i else blue,
                0.67,
            )
            text(fx(val) + 3.7, y, fmt(val), 8.15, "l")
    text(391.5, 259.5, "验证准确率降幅（百分点）", 8.45)
    end()


def fig4():
    """Frozen-input selectors and matched training. Error bars use image resampling."""
    start(4, 275)
    label(1.25, 8, "a", "输入门控残差块", 215)
    # Full x goes to the gate, shortcut normalization, and residual branch.
    x0 = 24.5
    ym = 67.0
    yt = 33
    yb = 108
    text(6, ym, "x", 12.2, f="TI")
    stroke(13, ym, x0, ym, black, 0.88)
    path([(x0, ym), (x0, yt), (58, yt)], blue, 1.01)
    unit(58, yt - 9, 77, 18, "全局均值池化", blue)
    arrow(135, yt, 158, yt, blue, 1.01)
    unit(158, yt - 9, 77, 18, "线性投影与 BN", blue)
    arrow(235, yt, 255, yt, blue, 1.01)
    unit(255, yt - 9, 59, 18, "选 A 或 B", blue)
    arrow(284.5, yt + 9, 284.5, ym - 9, blue, 1.01)
    arrow(x0, ym, 58, ym, black, 0.9)
    rect(58, ym - 9, 77, 18, wh, black, 0.82)
    stroke(96.5, ym - 9, 96.5, ym + 9, black, 0.6)
    text(77.25, ym, "A 组", 8.85)
    text(115.75, ym, "B 组", 8.85)
    arrow(135, ym, 255, ym, black, 0.9)
    unit(255, ym - 9, 59, 18, "通道掩码")
    arrow(314, ym, 335, ym, black, 0.9)
    unit(335, ym - 9, 55, 18, "范数匹配")
    path([(168, ym), (168, 88.5), (362.5, 88.5), (362.5, ym + 9)], gray, 0.72, 3.75, (3.1, 1.8))
    junction(168, ym)
    rect(224, 82.7, 83, 11.5, wh)
    text(265.5, 88.5, "原输入的二范数", 8.55)
    path([(x0, ym), (x0, yb), (58, yb)], black, 0.92)
    junction(x0, ym)
    rect(58, yb - 9, 77, 18, wh, black, 0.8)
    mathtext(96.5, yb, [("F", "TI"), ("(", "T"), ("x", "TI"), (")", "T")], 11.3)
    path([(135, yb), (405, yb), (405, ym + 6.5)])
    arrow(390, ym, 398.5, ym)
    plus(405, ym)
    arrow(411.5, ym, 422.3, ym)
    text(438, ym, "ReLU", 9.45)
    label(1.25, 138, "b", "冻结模型的选组对照", 198)
    label(219, 138, "c", "从头训练后的门控对照", 238)
    fr = keyed(test_rows("test_calibration", "selection"), "metric")
    r = keyed(test_rows("routes", "routing"), "metric")
    left = axis(59, 172, 242, 72, 94, [75, 80, 85, 90], top=151)
    for j, (lab, k) in enumerate(
        [
            ("固定一组", "pooled_fixed"),
            ("按输入选组", "pooled_gate"),
            ("逐图上界", "pooled_oracle"),
            ("全部直通", "full"),
        ]
    ):
        yy = 162 + j * 22
        text(53.2, yy, lab, 8.8, "r")
        row = fr[k]
        val = errbar(left, yy, row, blue if j == 1 else black, "o", 1.54, True)
        text(202, yy, fmt(val), 8.65, "r")
    text(115, 264, "测试准确率（%）", 8.9)
    right = axis(304, 425, 242, -1, 1, [-1, -0.5, 0, 0.5, 1], top=151, ref=0)
    for j, (lab, metric) in enumerate(
        [
            ("恒等跳连", "I"),
            ("固定半通道", "F"),
            ("固定选组", "forced"),
            ("全局置换", "shuffle"),
            ("类内置换", "class_shuffle"),
        ]
    ):
        yy = (160, 177.9, 199.6, 216.8, 234)[j]
        if j in (0, 2):
            center = 169 if j == 0 else 216.8
            text(219, center, "模型间" if j == 0 else "模型内", 8.15, "l")
            stroke(248, yy - 6, 248, yy + (23.9 if j == 0 else 40.5), gray, 0.57)
        text(298.5, yy, lab, 8.65, "r")
        row = r["G_minus_" + metric]
        v = errbar(right, yy, row, black if j < 2 else blue, "s" if j < 2 else "o", 2.34, j >= 2)
        text(457.5, yy, fmt(v, 2, True), 8.65, "r")
    stroke(219, 188.9, 458, 188.9, "#b2b2b2", 0.49, (2.25, 2))
    text(364, 264, "测试准确率差（百分点）", 8.9)
    end()


def measured():
    """Recover each 32-channel correlation matrix from test moments in A/B order."""
    dc = keyed(test_rows("contrasts", "decorrelation"), "arm comparison metric")
    f = io.BytesIO(raw("decorrelation/reference/compact/test.npz"))
    with np.load(f, allow_pickle=False) as z:
        assert (
            z["seeds"].tolist() == [23, 41, 67]
            and "".join(z["arms"]) == "GI"
            and "".join(z["rules"]) == "CXW"
        )
        groups = z["group_A"]
        mu = z["mean"][:, 0]
        sec = z["second"][:, 0]
        for i, arm in enumerate("GI"):
            for j, t in enumerate("CXW"):
                np.testing.assert_allclose(
                    z["hit"][:, i, j].mean(-1) * 100,
                    seeds(dc[arm, t, "accuracy"]),
                    rtol=0,
                    atol=1.0e-7,
                )
    mat = np.zeros((3, 3, 32, 32))
    uu, vv = np.triu_indices(32, 1)
    other = (uu < 16) != (vv < 16)
    assert len(uu) == 496 and int(other.sum()) == 256
    for i in range(3):
        ix = np.r_[groups[i], np.setdiff1d(np.arange(32), groups[i])]
        for j, t in enumerate("CXW"):
            cov = sec[i, j] - np.outer(mu[i, j], mu[i, j])
            std = cov.diagonal().clip(1e-14) ** 0.5
            rho = np.abs(cov / np.outer(std, std))[np.ix_(ix, ix)]
            assert (
                rho.shape == (32, 32) and np.allclose(np.diag(rho), 1.0) and np.allclose(rho, rho.T)
            )
            for which, mask in (
                ("cross_r2", other),
                ("within_r2", ~other),
                ("overall_r2", np.ones(len(uu), dtype=bool)),
            ):
                assert abs(np.mean(rho[uu[mask], vv[mask]] ** 2) - seeds(dc["G", t, which])[i]) < 1e-6
            mat[i, j] = rho
    print("Checked 9 correlation matrices, 3 x 3 x 496 distinct pairs")
    return dc, mat


def fig5():
    """Three seeds by three continuations, with a shared [0,1] scale and omitted diagonal."""
    dc, mat = measured()
    start(5, 285)
    label(1.25, 8, "a", "门控模型的通道相关矩阵", 235)
    size = 64
    step = 68
    xx0 = 30
    yy0 = 33
    for i, seed in enumerate((23, 41, 67)):
        y = yy0 + i * step
        text(10.8, y + size / 2 - 5.6, "种子", 8.05)
        text(10.8, y + size / 2 + 5.8, str(seed), 8.8)
        for j, rule in enumerate(["普通续训", "跨组约束", "组内约束"]):
            x = xx0 + j * step
            u = size / 32
            if i == 0:
                text(x + size / 2, 24, rule, 8.8)
            for r in range(32):
                for c in range(32):
                    col = make_ramp(mat[i, j, r, c]) if r != c else wh
                    rect(x + c * u, y + r * u, u + 0.02, u + 0.02, col)
            rect(x, y, size, size, None, "#909090", 0.32)
            stroke(x + size / 2, y, x + size / 2, y + size, gray, 0.42)
            stroke(x, y + size / 2, x + size, y + size / 2, gray, 0.42)
            if not j:
                for t, k in ((0.25, "A"), (0.75, "B")):
                    text(x - 5.2, y + t * size, k, 8.0)
            if i == 2:
                for t, k in ((0.25, "A"), (0.75, "B")):
                    text(x + t * size, y + size + 6.6, k, 8.0)
    l, r, y = 39, 221, 249
    for k in range(220):
        rect(l + k * (r - l) / 220, y, (r - l) / 220 + 0.04, 6.4, make_ramp(k / 219))
    rect(l, y, r - l, 6.4, None, "#929292", 0.32)
    for k in (0, 0.25, 0.5, 0.75, 1):
        x = l + (r - l) * k
        stroke(x, y + 6.4, x, y + 8.7, black, 0.52)
        text(x, y + 14.1, num(k), 8.1)
    text((l + r) / 2, 276, "通道相关系数的绝对值", 8.65)
    label(246.5, 8, "b", "全部通道对的平均平方相关", 214)
    fx = axis(298, 417, 71, 0, 0.12, [0, 0.04, 0.08, 0.12], top=19, ref=0, zero=True, ticksize=8.05)
    for j, (k, lab, col) in enumerate(
        zip("CXW", ["普通续训", "跨组约束", "组内约束"], ["#7B7B7B", blue, orange])
    ):
        y = 26.9 + 16.8 * j
        text(292, y, lab, 8.5, "r")
        v = avg(dc["G", k, "overall_r2"])
        rect(fx(0), y - 3.9, fx(v) - fx(0), 7.8, col)
        text(456.6, y, fmt(v, 3), 8.45, "r")
    label(246.5, 98, "c", "重新分组前后的重建决定系数降幅", 215, 9.36)
    for j, (x, t) in enumerate([(311.2, "原分组"), (382.4, "重新分组")]):
        marker(x, 115, "o" if j == 0 else "s", black, 2.2, j == 0)
        text(x + 7.2, 115, t, 8.35, "l")
    fx = axis(
        298, 455, 166, 0, 0.5, [0, 0.1, 0.2, 0.3, 0.4, 0.5], top=124, grid=False, ref=0, zero=True
    )
    for j, (key, lab, col) in enumerate(zip("XW", ["跨组约束", "组内约束"], [blue, orange])):
        y = 134 + j * 20.3
        text(292, y, lab, 8.5, "r")
        a, b = [-avg(dc["G", key + "-minus-C", q]) for q in ("ridge_r2", "resplit_ridge_r2")]
        stroke(fx(a), y, fx(b), y, col, 1.1)
        for val, solid, sh in [(a, True, "o"), (b, False, "s")]:
            marker(fx(val), y, sh, col, 2.44, solid)
            side = 1 if val == max(a, b) else -1
            text(fx(val) + side * 5.25, y, fmt(val, 3), 8.25, "l" if side > 0 else "r")
    label(246.5, 194, "d", "相对普通续训的测试准确率差（百分点）", 215, 9.25)
    fx = axis(310, 425.7, 267, -0.42, 0.22, [-0.4, -0.2, 0, 0.2], top=204, ref=0, ticksize=8.1)
    for j, (arm, kind, tag) in enumerate(
        [
            ("G", "X", "门控　跨组"),
            ("G", "W", "门控　组内"),
            ("I", "X", "恒等　跨组"),
            ("I", "W", "恒等　组内"),
        ]
    ):
        col, sh = (blue, "o") if kind == "X" else (orange, "s")
        y = (211.4, 225.8, 245.1, 259.5)[j]
        text(302, y, tag, 8.45, "r")
        s = dc[arm, kind + "-minus-C", "accuracy"]
        assert float(s["lo"]) < 0 < float(s["hi"])
        v = errbar(fx, y, s, col, sh, 2.17, kind == "X")
        text(457.5, y, fmt(v, 2, True), 8.5, "r")
    stroke(250, 235.4, 458, 235.4, "#b1b1b1", 0.49, (2.25, 2))
    end()
