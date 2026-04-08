"""CSV and JSON load/save helpers.

Authors:
    Verkan Technologies
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def detect_format(path: Path) -> str:
    """Return "csv" or "json" from ``path``'s suffix, or raise if unknown."""
    suf = path.suffix.lower()
    if suf == ".csv":
        return "csv"
    if suf == ".json":
        return "json"
    raise ValueError(
        f"Cannot infer format from suffix {path.suffix!r}; use --input-format / --output-format."
    )


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV with a header row; return column names and one dict per row."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header row: {path}")
        fieldnames = list(reader.fieldnames)
        rows = [dict(row) for row in reader]
    return fieldnames, rows


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` to ``path`` as UTF-8 CSV with the given ``fieldnames`` (creating parents if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in fieldnames}
            writer.writerow(out)


def load_json(path: Path) -> list[dict[str, Any]]:
    """Parse JSON from ``path``: root must be a list of objects or a single object (wrapped as a one-element list)."""
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if isinstance(data, list):
        if not data:
            return []
        if not all(isinstance(x, dict) for x in data):
            raise ValueError("JSON array must contain only objects.")
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError("JSON root must be an array of objects or a single object.")


def save_json(path: Path, rows: list[dict[str, Any]], *, indent: int = 2) -> None:
    """Write ``rows`` as UTF-8 JSON (pretty-printed with ``indent``), creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8"
    )


def normalize_label(raw: str, labels: list[str]) -> str:
    """Strip surrounding whitespace and quotes, then return the canonical label for a case-insensitive match."""
    cleaned = raw.strip().strip('"').strip("'")
    canonical = {lab.lower(): lab for lab in labels}
    return canonical.get(cleaned.lower(), cleaned)


def row_to_text(row: dict[str, Any], keys: list[str]) -> str:
    """Join each ``keys`` entry as ``name: value`` lines for classification."""
    lines: list[str] = []
    for k in keys:
        v = row.get(k, "")
        if v is None:
            s = ""
        else:
            s = str(v)
        lines.append(f"{k}: {s}")
    return "\n".join(lines)


def parse_labels(s: str) -> list[str]:
    """Split ``s`` on commas, strip each piece, and drop empty strings."""
    parts = [p.strip() for p in s.split(",")]
    return [p for p in parts if p]


def resolve_format(path: Path, fmt: str) -> str:
    """If ``fmt`` is "auto", infer csv/json from ``path``; otherwise return ``fmt`` unchanged."""
    if fmt == "auto":
        return detect_format(path)
    return fmt
