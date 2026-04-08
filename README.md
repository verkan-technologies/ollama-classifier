# ollama-classifier

**Classify text with local LLMs** using [Ollama](https://ollama.com/). Feed **CSV** or **JSON** files, get the same format back with an added prediction column or field—no cloud APIs required.

|             |                                                                           |
| ----------- | ------------------------------------------------------------------------- |
| **License** | [MIT](LICENSE)                                                            |
| **Python**  | 3.10+                                                                     |
| **Runtime** | [Ollama](https://github.com/ollama/ollama) with at least one pulled model |

---

## Table of contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick start](#quick-start)
- [CLI reference](#cli-reference)
- [File formats](#file-formats)
- [Examples](#examples)
- [Python API](#python-api)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## Features

- **Local inference** via the official [`ollama`](https://pypi.org/project/ollama/) Python client.
- **CSV and JSON** input and output (including mixed paths, e.g. JSON in → CSV out).
- **Configurable** text column/key, prediction column/key, model, temperature, and Ollama host.
- **CLI** entry point `ollama-classify` and **`python -m ollama_classifier`**.
- **Packaged** as a standard setuptools project (`pyproject.toml`), ready for PyPI or private indexes.

---

## Prerequisites

1. **Install [Ollama](https://ollama.com/download)** and start the service (default: `http://127.0.0.1:11434`).
2. **Pull a model** used for classification (the default CLI model name is `llama3`):

   ```bash
   ollama pull llama3
   ```

   Use any tag you prefer (`llama3:8b`, `mistral`, etc.) and pass it with `--model` / `-m`.

3. **Python 3.10 or newer**.

---

## Installation

### From a clone (editable, recommended for development)

```bash
git clone https://github.com/verkantechnologies/ollama-classifier.git
cd ollama-classifier
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

With test and build tools:

```bash
pip install -e ".[dev]"
# or
pip install -r requirements-dev.txt && pip install -e .
```

### From PyPI (when published)

```bash
pip install ollama-classifier
```

---

## Quick start

From the repository root, with Ollama running and `llama3` (or your chosen model) available:

```bash
ollama-classify \
  --input examples/sample.csv \
  --output out.csv \
  --labels "positive,negative,neutral"
```

Inspect the result:

```bash
column -t -s, out.csv | head
```

JSON example:

```bash
ollama-classify \
  -i examples/sample.json \
  -o classified.json \
  -l "positive,negative,neutral" \
  -q
```

Help:

```bash
ollama-classify --help
python -m ollama_classifier --help
```

---

## CLI reference

| Option                | Short | Description                                                         |
| --------------------- | ----- | ------------------------------------------------------------------- |
| `--input`             | `-i`  | Input file path (`.csv` or `.json`). **Required.**                  |
| `--output`            | `-o`  | Output file path. **Required.**                                     |
| `--labels`            | `-l`  | Comma-separated **allowed labels** (e.g. `spam,ham`). **Required.** |
| `--model`             | `-m`  | Ollama model name (default: `llama3`).                              |
| `--input-format`      |       | `auto` (default), `csv`, or `json`.                                 |
| `--output-format`     |       | `auto` (default), `csv`, or `json`.                                 |
| `--text-column`       |       | CSV column with text to classify (default: `text`).                 |
| `--text-key`          |       | JSON field with text (default: `text`).                             |
| `--prediction-column` |       | CSV column name for predictions (default: `predicted_label`).       |
| `--prediction-key`    |       | JSON field for predictions (default: `predicted_label`).            |
| `--host`              |       | Ollama API base URL (overrides default / `OLLAMA_HOST`).            |
| `--temperature`       |       | Sampling temperature (default: `0.0`).                              |
| `--quiet`             | `-q`  | Suppress progress on stderr.                                        |

**Exit codes:** `0` success, `2` usage or validation error (e.g. missing file, empty labels, wrong columns).

---

## File formats

### CSV

- **Header row required.** The default text column is `text`; override with `--text-column`.
- Output **reuses input columns** and appends `--prediction-column` (default `predicted_label`).

### JSON

- Root must be a **JSON array of objects** or a **single object** (treated as a one-element list).
- Each object must contain the text field (default key `text`; override with `--text-key`).
- Output is a **pretty-printed** JSON array with the same objects plus `--prediction-key`.

---

## Examples

### 1. Sentiment on bundled CSV

Input [`examples/sample.csv`](examples/sample.csv) has `text` and `id`. Classify into three sentiments:

```bash
ollama-classify -i examples/sample.csv -o sentiment.csv \
  -l "positive,negative,neutral" -m llama3
```

### 2. JSON array with custom keys

If your field is `body` instead of `text`:

```bash
ollama-classify -i data.json -o out.json \
  -l "urgent,normal,low" \
  --text-key body \
  --prediction-key priority
```

### 3. JSON → CSV export

Force formats when extensions are ambiguous or you use custom paths:

```bash
ollama-classify -i records.json -o sheet.csv \
  --input-format json --output-format csv \
  -l "yes,no,maybe"
```

### 4. Remote or custom Ollama host

```bash
export OLLAMA_HOST=http://192.168.1.50:11434
ollama-classify -i in.csv -o out.csv -l "a,b,c"
# or per run:
ollama-classify --host http://127.0.0.1:11434 -i in.csv -o out.csv -l "a,b"
```

### 5. Quieter runs (e.g. scripts)

```bash
ollama-classify -i big.csv -o big_out.csv -l "class1,class2" -q
```

---

## Python API

Use the same logic from code (Ollama must still be reachable):

```python
from ollama_classifier import OllamaClassifier

clf = OllamaClassifier(
    "llama3",
    ["positive", "negative", "neutral"],
    host=None,          # default client / OLLAMA_HOST
    temperature=0.0,
)
label = clf.classify("This product exceeded my expectations.")
labels = clf.classify_batch(["great", "awful", "it's fine"])
```

For file I/O helpers (`load_csv`, `save_json`, etc.), import from `ollama_classifier.io`.

---

## Development

| Command        | Purpose                                     |
| -------------- | ------------------------------------------- |
| `make install` | Editable install: `pip install -e .`        |
| `make dev`     | Install with dev extras (`pytest`, `build`) |
| `make test`    | Run `pytest` on `tests/`                    |
| `make build`   | Build sdist and wheel into `dist/`          |
| `make clean`   | Remove build artifacts and caches           |
| `make help`    | Print Makefile targets                      |

Run tests manually:

```bash
python -m pytest tests/ -v
```

---

## Troubleshooting

| Symptom                            | What to check                                                                                              |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Connection refused / client errors | Ollama is running (`ollama list`), firewall, and `--host` / `OLLAMA_HOST`.                                 |
| Model not found                    | `ollama pull <model>` and match `--model` to the tag you pulled.                                           |
| CSV “missing column”               | Header includes `--text-column` (default `text`).                                                          |
| JSON “missing key”                 | Every object has `--text-key` (default `text`).                                                            |
| Odd or inconsistent labels         | Lower `--temperature`; ensure `--labels` match what you want verbatim (normalization is case-insensitive). |

---

## Contributing

Issues and pull requests are welcome. When contributing:

1. Fork the repository and create a branch for your change.
2. Add or update tests for behavior you change (`make test`).
3. Keep the CLI and documented file formats backward compatible when possible.

Please respect the [MIT License](LICENSE) and existing code style.

---

## License

Copyright (c) Verkan Technologies. Released under the [MIT License](LICENSE).
