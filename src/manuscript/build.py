"""One CPU-only run, with optional strict comparison against the submitted Word file."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from . import diagnostics, draw, figures, tables
from .compare import validate
from .records import USED


def build(destination: Path, docx: Path | None, portable: bool):
    destination = destination.expanduser().resolve()
    if docx:
        docx = docx.expanduser().resolve()
        if not docx.is_file():
            raise SystemExit(f"Word file not found: {docx}")
    destination.mkdir(parents=True, exist_ok=True)
    # Keep the last complete export intact if computation or DOCX comparison fails.
    with TemporaryDirectory(dir=destination, prefix=".render-") as staging:
        folder = Path(staging)
        USED.clear()
        mode = draw.configure(folder, portable)
        print(f"Paper figures and tables | CPU | {mode} fonts")
        try:
            for render in (figures.fig1, figures.fig2, figures.fig3, figures.fig4, figures.fig5):
                render()
            cells = tables.export(folder)
            details = diagnostics.compute()
            stats = validate(folder, draw.LABELS, draw.GRAPHICS, cells, docx)
        except (BadZipFile, ParseError, ValueError, KeyError) as exc:
            raise SystemExit(f"Paper check failed: {exc}") from exc
        audit = {
            "fonts": mode,
            "compared_docx": bool(docx),
            "inputs": dict(sorted(USED.items())),
            "results": stats,
            "diagnostics": details,
        }
        (folder / "checks.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for entry in sorted(folder.iterdir()):
            entry.replace(destination / entry.name)
    print(f"Saved 5 figures (PDF/PNG), 2 tables (PDF/CSV) and checks.json in {destination}")
