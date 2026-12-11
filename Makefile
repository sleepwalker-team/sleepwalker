# `make check` is the bar for every change. CI runs the same command.
PYTHON ?= python
CONFIGS = configs/examples/sleep_edfx_multiclass.yml configs/examples/sleep_edfx_tutorial.yml

.PHONY: check lint types configs test docs

check: lint types configs test

lint:
	$(PYTHON) -m ruff check
	$(PYTHON) tools/house_rules.py

types:
	$(PYTHON) -m pyright --pythonpath "$$(command -v $(PYTHON))"

configs:
	$(PYTHON) -m sleepwalker.cli.main check $(CONFIGS)

test:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -m pytest -q --disable-warnings

docs:
	zensical build --clean
