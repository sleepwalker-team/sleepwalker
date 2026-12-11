# `make check` is the bar for every change. CI runs the same command.
PYTHON ?= python
CONFIGS = configs/examples/sleep_edfx_multiclass.yml configs/examples/sleep_edfx_tutorial.yml configs/examples/encoder_classifier_sleep_edfx.yml

.PHONY: check lint types configs test docs

check: lint types configs test

lint:
	$(PYTHON) -m ruff check
	$(PYTHON) tools/house_rules.py

types:
	$(PYTHON) -m pyright --pythonpath "$$(command -v $(PYTHON))"

configs:
	$(PYTHON) -m sleepwalker.cli.main check $(CONFIGS)

# No GPU, two threads, low priority: safe to run next to other jobs.
test:
	CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 $(PYTHON) -m pytest -q --disable-warnings

docs:
	zensical build --clean
