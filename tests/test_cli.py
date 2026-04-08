"""Tests for CLI (mocked classifier / Ollama)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from ollama_classifier.cli import main


@patch("ollama_classifier.cli.OllamaClassifier")
def test_cli_csv_to_csv(mock_clf_cls: MagicMock, tmp_path: Path) -> None:
    inp = tmp_path / "in.csv"
    inp.write_text("text,id\nhello,1\nbye,2\n", encoding="utf-8")
    out = tmp_path / "out.csv"

    instance = MagicMock()
    instance.classify_batch.return_value = ["pos", "neg"]
    mock_clf_cls.return_value = instance

    code = main(
        [
            "--input",
            str(inp),
            "--output",
            str(out),
            "--labels",
            "pos,neg",
            "--quiet",
        ]
    )
    assert code == 0
    assert out.is_file()
    body = out.read_text(encoding="utf-8")
    assert "predicted_label" in body
    assert "pos" in body and "neg" in body


@patch("ollama_classifier.cli.OllamaClassifier")
def test_cli_json_whole_row_without_text_key(mock_clf_cls: MagicMock, tmp_path: Path) -> None:
    inp = tmp_path / "in.json"
    inp.write_text('[{"wrong": 1}]', encoding="utf-8")
    out = tmp_path / "out.json"
    instance = MagicMock()
    instance.classify_batch.return_value = ["a"]
    mock_clf_cls.return_value = instance
    code = main(["--input", str(inp), "--output", str(out), "--labels", "a,b", "--quiet"])
    assert code == 0
    instance.classify_batch.assert_called_once()
    texts_arg = instance.classify_batch.call_args[0][0]
    assert texts_arg == ["wrong: 1"]


@patch("ollama_classifier.cli.OllamaClassifier")
def test_cli_csv_multi_column_no_text_column(mock_clf_cls: MagicMock, tmp_path: Path) -> None:
    inp = tmp_path / "in.csv"
    inp.write_text("country,price\nUS,3.5\nUK,4.0\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    instance = MagicMock()
    instance.classify_batch.return_value = ["high", "high"]
    mock_clf_cls.return_value = instance
    code = main(
        [
            "--input",
            str(inp),
            "--output",
            str(out),
            "--labels",
            "high,low",
            "--quiet",
        ]
    )
    assert code == 0
    texts_arg = instance.classify_batch.call_args[0][0]
    assert texts_arg == ["country: US\nprice: 3.5", "country: UK\nprice: 4.0"]
