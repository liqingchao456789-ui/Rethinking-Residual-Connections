"""One entry point for the ResNet-110 block-20 experiments. See docs/REPRODUCE.md."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
SEEDS = [23, 41, 67]
CIFAR = ROOT / "cifar-10-binary.tar.gz"
CIFAR_SHA = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
INPUT = ROOT / "inputs"
RESULTS = ROOT / "results"


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def call(script, *args, reference=False):
    env = os.environ.copy()
    env.pop("RRC_REFERENCE", None)
    if reference:
        env["RRC_REFERENCE"] = "1"
    command = [sys.executable, "-Bu", str(ROOT / script), *map(str, args)]
    print("+", script, *args, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def check():
    paths = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in paths:
        digest, rel = line.split("  ", 1)
        if sha(ROOT / rel) != digest:
            raise SystemExit(f"File changed: {rel}")
    print(f"PASS SHA-256 | {len(paths)} versioned files")


def file_ok(file, expected):
    if not file.is_file() or sha(file) != expected:
        raise SystemExit(f"Missing or inconsistent file: {file}")


def dataset(archive=None):
    if archive:
        archive = archive.expanduser().resolve()
        file_ok(archive, CIFAR_SHA)
        if not CIFAR.exists():
            shutil.copyfile(archive, CIFAR)
    if not CIFAR.exists():
        from cifar import fetch_and_check
        try:
            fetch_and_check(ROOT)
        except Exception as first_error:
            # Some networks or caches reject byte ranges. Check one bounded whole-file response.
            import urllib.request
            url = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
            print("Range request failed. Trying the official whole archive once.", type(first_error).__name__)
            try:
                with tempfile.TemporaryDirectory(prefix=".cifar-download-", dir=ROOT) as temp:
                    candidate = Path(temp) / CIFAR.name
                    with urllib.request.urlopen(url, timeout=65) as stream, candidate.open("wb") as dest:
                        for _ in range(164):
                            data = stream.read(1024 * 1024)
                            if not data:
                                break
                            dest.write(data)
                    if candidate.stat().st_size != 170052171 or sha(candidate) != CIFAR_SHA:
                        raise ValueError("The response is not the official CIFAR-10 binary archive.")
                    candidate.replace(CIFAR)
            except Exception as exc:
                raise SystemExit("CIFAR download failed. See docs/REPRODUCE.md and run data --archive FILE.") from exc
    file_ok(CIFAR, CIFAR_SHA)
    print("PASS CIFAR-10 binary archive, SHA-256 verified.", flush=True)


def check_inputs(folder):
    files = read(folder / "checks.json")
    required = {"donors.npz", "samples.npz"} | {
        f"{s}/{k}" for s in SEEDS for k in ("A.pt", "B.pt", "design.json")}
    if set(files) != required:
        raise SystemExit("Incomplete parent set. Run prepare for all three seeds.")
    for path, digest in files.items():
        file_ok(folder / path, digest)
    print("PASS 6 parent checkpoints, 3 designs, split and donor bank.")


def reuse(folder):
    """Optional offline shortcut for an existing run, never called by default."""
    folder = folder.expanduser().resolve()
    check_inputs(folder)
    if INPUT.exists() or RESULTS.exists():
        raise SystemExit("Use a clean checkout for reuse. Existing inputs/results were left untouched.")
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        dest = Path(work) / "inputs"
        for rel in [*read(folder / "checks.json"), "checks.json"]:
            dst = dest / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(folder / rel, dst)
        check_inputs(dest)
        dest.rename(INPUT)


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("This stage needs CUDA. See verify and smoke for CPU checks.")
    name = torch.cuda.get_device_name()
    size = torch.cuda.get_device_properties(0).total_memory / 2**30
    if not (("A100" in name and 38 < size < 42) or ("L4" in name and 21 < size < 25)):
        raise SystemExit(f"Original protocol requires A100 40 GB or L4 24 GB. Detected {name}, {size:.1f} GiB.")
    print("CUDA", name, torch.__version__, flush=True)


def prepare(seeds):
    if (INPUT / "checks.json").exists():
        check_inputs(INPUT)
        print("Reusing already verified parents. Use a new checkout for a fresh run.")
        return
    if RESULTS.exists():
        raise SystemExit("Incomplete training inputs alongside existing results. Use a clean checkout.")
    for s in seeds:
        call("warmup/train.py", "--arms", "A", "--kernels", "3", "--block", 19,
             "--seeds", s, "--data", CIFAR, "--out", ROOT / "base", "--device", "cuda")
        call("src/parents.py", s)
    if (INPUT / "checks.json").exists():
        check_inputs(INPUT)


def decide_seeds():
    from decide import decide
    folder = RESULTS / "23/validation"
    choice = decide(folder)
    if choice != read(folder / "decision.json"):
        raise SystemExit("Pilot decision does not match validation results.")
    return SEEDS if choice["expand"] else [23]


def analysis(seeds):
    for split in ("validation", "test"):
        call("src/analyze.py", split, *seeds)
    call("src/curves.py", *seeds)
    call("src/paper_tables.py")
    if all((RESULTS / str(s) / "splice/complete.json").exists() for s in seeds):
        call("src/splice_stats.py", *seeds)
    else:
        print("Core tables ready. Run swap and analyze to include the branch exchange.")


def do_swap(seeds, device):
    import torch
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    for s in seeds:
        call("src/swap.py", s, "--archive", CIFAR, "--device", device)


def freezing():
    for seed in SEEDS:
        call("src/freezing.py", seed)
    call("src/freezing.py", "evaluate")


def main():
    if not __debug__:
        raise SystemExit("Run without -O. This study uses assertions to check data and models.")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="job", required=True)
    for cmd, doc in [
        ("check", "verify source and reference file hashes with Python alone"),
        ("paper", "rebuild the five paper figures and two tables on CPU from published data"),
        ("verify", "replay the main study and all follow-ups on CPU"),
        ("smoke", "run CPU model and optimizer tests on synthetic batches"),
        ("freeze", "separate N/B/F/C/D/J controls on the prepared parents"),
        ("pilot", "train and validate 16 conditions at seed 23, given prepared parents"),
        ("expand", "apply the validation rule, run the two additional seeds if triggered"),
        ("test", "lock trained checkpoints, then evaluate the official test split"),
        ("audit", "independent CPU checks of all trained conditions and probe predictions"),
        ("analyze", "recompute tables from a completed results/ directory"),
        ("reuse", "import an existing six-parent inputs/ directory into a clean checkout"),
        ("data", "download or import and check the official CIFAR-10 binary archive"),
        ("prepare", "train 100-epoch bases and two 10-epoch parents per seed"),
        ("swap", "exchange branches and recalibrate downstream BN on train images"),
        ("figures", "draw the 14 research figures from tables"),
        ("all", "full study from random initialization, including all triggered repeat seeds"),
    ]:
        p = sub.add_parser(cmd, help=doc)
        if cmd in ("data", "prepare", "all", "swap", "audit", "freeze"):
            p.add_argument("--archive", type=Path, help="local cifar-10-binary.tar.gz")
        if cmd == "prepare":
            p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
        if cmd == "reuse":
            p.add_argument("inputs", type=Path)
        if cmd in ("swap", "all"):
            p.add_argument("--device", choices=("cuda", "mps", "cpu", "auto"), default="auto",
                           help="evaluation only (swap and follow-ups), training uses CUDA")
        if cmd == "paper":
            p.add_argument("--docx", type=Path, help="strictly compare all RGB pixels and table cells with a local Word file")
            p.add_argument("--out", type=Path, default=ROOT / "paper", help="output directory (default: paper/)")
            p.add_argument("--portable", action="store_true", help="use the bundled open font subset even on macOS")
        if cmd == "figures":
            p.add_argument("--reference", action="store_true", help="use the published tables")
        if cmd == "all":
            p.add_argument("--with-freeze", action="store_true", help="also run the separate six-policy study")
            p.add_argument("--with-followups", action="store_true", help="also run frozen selection, BN controls, matched training and decorrelation")
            p.add_argument("--no-plots", action="store_true", help="postpone CJK figure rendering")
    args = ap.parse_args()
    job = args.job
    if job == "check":
        return check()
    if job == "paper":
        try:
            from manuscript.build import build
        except ImportError as exc:
            raise SystemExit(f"{exc}. Run: python -m pip install -r requirements-paper.txt") from exc
        return build(args.out, args.docx, args.portable)
    if job == "verify":
        check()
        call("src/test_analysis.py")
        call("src/freeze_records.py")
        call("src/records.py")
        call("followups.py", "verify")
        from manuscript.diagnostics import compute
        compute()
        return
    if job == "smoke":
        call("tests/smoke.py")
        return call("followups.py", "smoke")
    if job == "figures":
        return call("src/figures.py", reference=args.reference)
    if job == "reuse":
        return reuse(args.inputs)
    if job in ("all", "prepare", "pilot", "expand", "test", "freeze"):
        gpu()
    if job in ("all", "prepare", "data", "pilot", "expand", "test", "swap", "audit", "freeze"):
        dataset(getattr(args, "archive", None))
    if job == "data":
        return
    if job in ("all", "prepare"):
        prepare(getattr(args, "seeds", SEEDS))
        if job == "prepare":
            return
    check_inputs(INPUT)
    if job == "freeze":
        return freezing()
    if job in ("all", "pilot"):
        call("src/run.py", 23, "D", "J", "validation")
        print("Seeds selected by validation:", decide_seeds())
        if job == "pilot":
            return
    seeds = decide_seeds()
    if job in ("all", "expand"):
        if len(seeds) > 1:
            call("src/run.py", "41,67", "D", "J", "validation")
        else:
            print("Precommitted expansion rule not triggered. Reporting only seed 23.")
    if job in ("all", "test"):
        call("src/probe.py", "lock")
        call("src/run.py", ",".join(map(str, seeds)), "test")
    if job in ("all", "swap"):
        do_swap(seeds, args.device)
    if job in ("audit", "all"):
        for seed in seeds:
            call("src/validate_train.py", seed)
            for split in ("validation", "test"):
                call("src/validate_probe.py", seed, split, "--archive", CIFAR)
    if job in ("analyze", "all"):
        analysis(seeds)
    if job == "all" and args.with_freeze:
        freezing()
    if job == "all" and args.with_followups:
        call("followups.py", "all", "--device", args.device)
    if job == "all" and not args.no_plots:
        call("src/figures.py")
        if args.with_followups:
            call("followups.py", "figures")


if __name__ == "__main__":
    main()
