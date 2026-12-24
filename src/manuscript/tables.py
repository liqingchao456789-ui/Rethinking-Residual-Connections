"""Tables 1–2. Derive every numerical cell from full-precision per-run records."""

import csv
from statistics import mean

from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfgen.canvas import Canvas

from .records import SEEDS, data, fmt, keyed

TITLES = (
    "表 1　不同直通条件下的测试准确率与原组干扰敏感度",
    "表 2　CIFAR-10 上三种跳连方式的分类准确率与泛化差距",
)
NOTES = (
    (
        "注　D 仅训练后续层，J 联合训练分支与后续层。准确率以百分比计，其余指标以百分点计。"
        "差值按未舍入值计算。95% 区间来自按类别分层的 2,000 次配对自助抽样，仅反映固定模型下的图像抽样波动。"
    ),
    (
        "注　各项为三个随机种子的均值。取第 100 轮权重，评估时关闭数据增强。"
        "泛化差距为训练准确率减去测试准确率，按未舍入值计算。"
    ),
)
WIDTHS = ((62, 74, 74, 52, 72, 72, 55), (85, 83, 83, 83, 127))


def table_one():
    # Exclude the published pooled summaries and J-D rows. Require both directions
    # for each seed and give all three seeds the same weight.
    rows = keyed(data("test/endpoints"), "seed origin policy mask")
    table = [
        ["直通条件", "准确率（D）", "准确率（J）", "增益 G", "敏感度（D）", "敏感度（J）", "增量 Q"]
    ]
    for code, name in zip("HZLS", ("保持", "移除", "新增", "切换"), strict=True):
        values = {}
        for policy in ("D", "J"):
            per_seed = []
            for seed in SEEDS:
                pair = [rows[str(seed), direction, policy, code] for direction in ("A", "B")]
                for obs in pair:
                    # R = the additional loss under a different-class donor.
                    assert (
                        abs(
                            float(obs["old_cross"])
                            - float(obs["old_same"])
                            - float(obs["old_excess"])
                        )
                        < 1e-7
                    )
                per_seed.append([mean(float(obs[m]) for obs in pair) for m in ("acc", "old_excess")])
            values[policy] = [mean(v) for v in zip(*per_seed, strict=True)]
        acc_d, r_d = values["D"]
        acc_j, r_j = values["J"]
        table.append(
            [
                f"{code} {name}",
                fmt(acc_d),
                fmt(acc_j),
                fmt(acc_j - acc_d, 2, True),
                fmt(r_d),
                fmt(r_j),
                fmt(r_j - r_d, 2, True),
            ]
        )
    return table


def table_two():
    rows = keyed(data("accuracy", "routing"), "split seed arm")
    table = [["跳连方式", "训练集（%）", "验证集（%）", "测试集（%）", "泛化差距（百分点）"]]
    for arm, name in zip("IFG", ("恒等跳连", "固定半通道", "输入门控"), strict=True):
        scores = []
        for split, n in (("train", 45000), ("validation", 5000), ("test", 10000)):
            selected = [rows[split, str(seed), arm] for seed in SEEDS]
            assert all(int(r["n"]) == n for r in selected)
            scores.append(mean(float(r["acc"]) for r in selected))
        train, _, test = scores
        table.append([name, *[fmt(x) for x in scores], fmt(train - test)])
    return table


def table_pdf(file, index, rows):
    """Render the editable data as an additional printable three-rule PDF."""
    widths = WIDTHS[index]
    w = sum(widths)
    # Wrap notes at sentence boundaries fixed by the manuscript typesetting.
    split = ("差值按未舍入值计算。", "泛化差距为")[index]
    head, tail = NOTES[index].split(split, 1)
    notes = [head, split + tail]
    row_h = 20
    border_bottom = 39
    top = border_bottom + len(rows) * row_h
    canvas = Canvas(str(file), pagesize=(w + 4, top + 24), invariant=1, pageCompression=1)
    canvas.setAuthor("")
    canvas.setTitle("Table " + str(index + 1))
    canvas.translate(2, 0)
    canvas.setFont("C", 10.5)
    canvas.drawCentredString(w / 2, top + 8, TITLES[index])
    for y, thickness in [(top, 1.125), (top - row_h, 0.5), (border_bottom, 1.125)]:
        canvas.setLineWidth(thickness)
        canvas.line(0, y, w, y)
    for i, row in enumerate(rows):
        left = 0
        y = top - i * row_h - 13.5
        for j, (value, width) in enumerate(zip(row, widths, strict=True)):
            family = "CB" if i == 0 else ("C" if j == 0 else "T")
            size = 10.5
            canvas.setFont(family, size)
            assert pm.stringWidth(value, family, size) < width - 2, value
            if j == 0:
                canvas.drawString(left + 5, y, value)
            elif i == 0:
                canvas.drawCentredString(left + width / 2, y, value)
            else:
                colwidth = max(pm.stringWidth(r[j], family, size) for r in rows[1:])
                canvas.drawRightString(left + (width + colwidth) / 2, y, value)
            left += width
    for line, note in enumerate(notes):
        size = min(9.5, (w - 6) / pm.stringWidth(note, "C", 1))
        assert size >= 8.1
        canvas.setFont("C", size)
        canvas.drawString(2, 24 - 13 * line, note)
    canvas.showPage()
    canvas.save()


def export(folder):
    result = {}
    for i, table in enumerate((table_one(), table_two())):
        name = f"Table_{i + 1}"
        with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(table)
        table_pdf(folder / (name + ".pdf"), i, table)
        # Compare what was written to disk, including signs, headers and row labels.
        with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            result[name] = list(csv.reader(f))
        assert result[name] == table
    return result
