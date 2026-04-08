"""Tests for CSV/JSON I/O."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ollama_classifier.io import (
    detect_format,
    load_csv,
    load_json,
    row_to_text,
    save_csv,
    save_json,
)


def test_detect_format(tmp_path: Path) -> None:
    assert detect_format(tmp_path / "a.csv") == "csv"
    assert detect_format(tmp_path / "x.JSON") == "json"
    with pytest.raises(ValueError):
        detect_format(tmp_path / "foo.txt")


def test_csv_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    fieldnames = ["text", "id"]
    rows = [{"text": "hello", "id": "1"}, {"text": "world", "id": "2"}]
    save_csv(p, fieldnames, rows)
    f2, r2 = load_csv(p)
    assert f2 == fieldnames
    assert r2 == rows


def test_json_array_and_object(tmp_path: Path) -> None:
    p1 = tmp_path / "a.json"
    p1.write_text('[{"text": "a", "n": 1}]', encoding="utf-8")
    assert load_json(p1) == [{"text": "a", "n": 1}]

    p2 = tmp_path / "b.json"
    p2.write_text('{"text": "solo"}', encoding="utf-8")
    assert load_json(p2) == [{"text": "solo"}]


def test_row_to_text() -> None:
    assert row_to_text({"a": 1, "b": "x"}, ["a", "b"]) == "a: 1\nb: x"
    assert row_to_text({"a": None}, ["a"]) == "a: "


def test_save_json(tmp_path: Path) -> None:
    p = tmp_path / "out.json"
    save_json(p, [{"x": 1}])
    assert json.loads(p.read_text(encoding="utf-8")) == [{"x": 1}]
