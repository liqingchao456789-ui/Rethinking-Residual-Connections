"""Read the released records relative to this file, never relative to a training run."""

import csv
import hashlib
import io
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = {
    rel: h
    for h, rel in (
        line.split("  ", 1) for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    )
}
USED = {}
SEEDS = (23, 41, 67)


def raw(k):
    b = (ROOT / k).read_bytes()
    sha = hashlib.sha256(b).hexdigest()
    if sha != MANIFEST.get(k):
        raise ValueError(f"Reference file does not match SHA256SUMS: {k}")
    USED[k] = sha
    return b


def data(k, category=""):
    path = (category + "/" if category else "") + "reference/tables/" + k + ".csv"
    return list(csv.DictReader(io.StringIO(raw(path).decode("utf-8-sig"))))


def keyed(rs, fields):
    names = fields.split()
    d = {tuple(t[f] for f in names) if len(names) > 1 else t[names[0]]: t for t in rs}
    assert len(d) == len(rs)
    return d


def seeds(row):
    return [float(row["seed" + str(i)]) for i in SEEDS]


def avg(row):
    m = float(row["mean"])
    assert abs(m - mean(seeds(row))) < 1e-7
    return m


def fmt(v, d=2, signed=False):
    """Round once at display precision after removing sub-nanounit float noise."""
    dval = Decimal(str(round(float(v), 9))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return ("+" if signed and dval > 0 else "") + format(dval, f".{d}f").replace("-", "−")


def test_rows(k, section=""):
    return [p for p in data(k, section) if p["split"] == "test"]


def num(n):
    return (f"{n:g}").replace("-", "−")
