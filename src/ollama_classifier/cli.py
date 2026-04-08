"""Command-line interface for ollama-classifier.

Authors:
    Verkan Technologies
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ollama_classifier.classifier import OllamaClassifier
from ollama_classifier.io import (
    load_csv,
    load_json,
    row_to_text,
    save_csv,
    save_json,
    parse_labels,
    resolve_format,
)


def build_parser() -> argparse.ArgumentParser:
    """Configure and return the ``ollama-classify`` argument parser (paths, formats, model, labels, I/O keys)."""
    parser = argparse.ArgumentParser(
        prog="ollama-classify",
        description="Classify text in CSV or JSON files using a local Ollama model.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Input file (.csv or .json).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output file (.csv or .json).",
    )
    parser.add_argument(
        "--input-format",
        choices=("auto", "csv", "json"),
        default="auto",
        help="Input format (default: infer from --input extension).",
    )
    parser.add_argument(
        "--output-format",
        choices=("auto", "csv", "json"),
        default="auto",
        help="Output format (default: infer from --output extension).",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="gpt-oss",
        help="Ollama model name (default: gpt-oss).",
    )
    parser.add_argument(
        "--labels",
        "-l",
        required=True,
        help='Comma-separated allowed labels, e.g. "spam,ham" or "positive,negative,neutral".',
    )
    parser.add_argument(
        "--text-column",
        default=None,
        metavar="NAME",
        help=(
            "CSV column to classify alone. If omitted, each row is formatted as "
            "'column: value' lines from all columns."
        ),
    )
    parser.add_argument(
        "--text-key",
        default=None,
        metavar="KEY",
        help=(
            "JSON field to classify alone. If omitted, each object is formatted as "
            "'key: value' lines from all fields."
        ),
    )
    parser.add_argument(
        "--prediction-column",
        default="predicted_label",
        help="CSV column name for predictions (default: predicted_label).",
    )
    parser.add_argument(
        "--prediction-key",
        default="predicted_label",
        help="JSON field for predictions (default: predicted_label).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama API base URL (default: env OLLAMA_HOST or http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0).",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress on stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run classification: load CSV or JSON, call Ollama, write predictions; return 0 on success or 2 on usage errors."""
    args = build_parser().parse_args(argv)
    labels = parse_labels(args.labels)
    if not labels:
        print("error: --labels must list at least one label", file=sys.stderr)
        return 2

    in_fmt = resolve_format(args.input, args.input_format)
    out_fmt = resolve_format(args.output, args.output_format)

    if not args.input.is_file():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2

    clf = OllamaClassifier(
        args.model,
        labels,
        host=args.host,
        temperature=args.temperature,
    )

    if in_fmt == "csv":
        fieldnames, rows = load_csv(args.input)
        if args.text_column is not None:
            if args.text_column not in fieldnames:
                print(
                    f"error: CSV missing column {args.text_column!r}; columns: {fieldnames}",
                    file=sys.stderr,
                )
                return 2
            texts = [str(row.get(args.text_column, "") or "") for row in rows]
        else:
            texts = [row_to_text(row, fieldnames) for row in rows]
    else:
        rows = load_json(args.input)
        texts = []
        if args.text_key is not None:
            for row in rows:
                if args.text_key not in row:
                    print(
                        f"error: JSON object missing key {args.text_key!r}: {row!r}",
                        file=sys.stderr,
                    )
                    return 2
                texts.append(str(row[args.text_key]))
        else:
            for row in rows:
                keys = list(row.keys())
                texts.append(row_to_text(row, keys))

    def progress(done: int, total: int) -> None:
        """Print a one-line ``classified done/total`` status to stderr (no-op if ``--quiet``)."""
        if not args.quiet:
            print(f"\rclassified {done}/{total}", file=sys.stderr, end="", flush=True)

    preds = clf.classify_batch(texts, progress=progress if not args.quiet else None)
    if not args.quiet:
        print(file=sys.stderr)

    if out_fmt == "csv":
        if in_fmt == "csv":
            out_fieldnames = list(fieldnames)
        else:
            keys: set[str] = set()
            for row in rows:
                keys.update(row.keys())
            out_fieldnames = sorted(keys)
            if args.text_key is not None and args.text_key not in out_fieldnames:
                out_fieldnames.insert(0, args.text_key)
        if args.prediction_column not in out_fieldnames:
            out_fieldnames.append(args.prediction_column)
        for i, row in enumerate(rows):
            row[args.prediction_column] = preds[i]
        save_csv(args.output, out_fieldnames, rows)
    else:
        for i, row in enumerate(rows):
            row[args.prediction_key] = preds[i]
        save_json(args.output, rows)

    return 0
