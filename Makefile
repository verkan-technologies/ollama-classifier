.PHONY: install dev test build clean lint help

help:
	@echo "install  - pip install -e ."
	@echo "dev      - pip install -e .[dev]"
	@echo "test     - pytest"
	@echo "build    - python -m build"
	@echo "clean    - remove build artifacts"

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

test:
	python -m pytest tests/ -v

build:
	python -m build

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
