"""Compare published fingerprints or a local Word file. No Word installation needed."""

import hashlib
import io
import json
import posixpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .records import raw

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(rows):
    return sha(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def image_stats(encoded):
    with Image.open(io.BytesIO(encoded)) as img:
        return {
            "size": list(img.size),
            "rgb_sha256": sha(img.convert("RGB").tobytes()),
            "png_sha256": sha(encoded),
        }


def read_docx(file):
    """Read inline images by their OOXML relationships. Skip the cover grading grid."""
    with ZipFile(file) as z:
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        targets = {
            n.get("Id"): n.get("Target")
            for n in rels
            if n.get("TargetMode") != "External" and n.get("Type", "").endswith("/image")
        }
        body = ET.fromstring(z.read("word/document.xml")).find("w:body", NS)
        photos = body.findall(".//wp:inline//a:blip", NS)
        if len(photos) != 5:
            raise ValueError(f"Expected five inline figures in the submitted DOCX, got {len(photos)}")
        images = {}
        for i, node in enumerate(photos, 1):
            rid = node.get("{" + NS["r"] + "}embed")
            part = posixpath.normpath(posixpath.join("word", targets[rid])).lstrip("/")
            images[f"Figure_{i}"] = image_stats(z.read(part))
        tables = {}
        for table in body.findall("w:tbl", NS):
            cells = [
                [
                    "".join(t.text or "" for t in cell.findall(".//w:t", NS))
                    for cell in row.findall("w:tc", NS)
                ]
                for row in table.findall("w:tr", NS)
            ]
            if cells and len(cells[0]) in (7, 5):
                name = "Table_1" if len(cells[0]) == 7 else "Table_2"
                if name in tables:
                    raise ValueError(f"Ambiguous Word table: {name}")
                tables[name] = cells
        if set(tables) != {"Table_1", "Table_2"}:
            raise ValueError("Could not identify both manuscript tables (7 and 5 columns).")
    return images, tables


def validate(folder, labels, graphics, tables, docx):
    """Unconditionally check labels, sizes, and CSV cells. --docx also requires exact RGB."""
    expected = json.loads(raw("reference/paper/checks.json"))
    images, cells = read_docx(docx) if docx else ({}, {})
    if set(expected) != set(labels) | set(tables):
        raise ValueError("Unexpected set of manuscript outputs")
    report = {}
    for name, texts in labels.items():
        got = image_stats((folder / f"{name}.png").read_bytes())
        got["labels_sha256"] = fingerprint(texts)
        got["graphics_sha256"] = graphics[name]
        ref = expected[name]
        for key in ("size", "labels_sha256", "graphics_sha256"):
            if got[key] != ref[key]:
                raise ValueError(f"{name}: {key} differs from the manuscript reference")
        same = got["rgb_sha256"] == ref["rgb_sha256"]
        got["reference_rgb_match"] = same
        got["reference_bytes_match"] = got["png_sha256"] == ref["png_sha256"]
        result = "exact RGB" if same else "RGB differs (check fonts and renderer)"
        if docx:
            source = images[name]
            if source["size"] != got["size"] or source["rgb_sha256"] != got["rgb_sha256"]:
                raise ValueError(
                    f"{name}: pixels differ from DOCX. Check fonts, rasterizer and image compression."
                )
            got["docx_rgb_match"] = True
            got["docx_bytes_match"] = source["png_sha256"] == got["png_sha256"]
            result += (
                ", DOCX identical bytes" if got["docx_bytes_match"] else ", DOCX identical pixels"
            )
        print(f"{name}: {len(texts)} labels and vector graphics OK, {result}")
        report[name] = got
    for name, values in tables.items():
        got = {"cells": sum(map(len, values)), "cells_sha256": fingerprint(values)}
        if got != expected[name]:
            raise ValueError(f"{name}: CSV contents differ from reference")
        if docx:
            if values != cells[name]:
                raise ValueError(f"{name}: table cells differ from DOCX")
            got["docx_cells_match"] = True
        print(f"{name}: {got['cells']} cells OK" + (" including DOCX" if docx else ""))
        report[name] = got
    return report
