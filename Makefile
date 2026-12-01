# One-command reproducibility. Run `make help` to see targets.
# Uses a plain Python venv + pip (no conda).
.PHONY: help setup reproduce test lint clean

VENV := .venv
ifeq ($(OS),Windows_NT)
    PY := .venv/Scripts/python.exe
else
    PY := .venv/bin/python
endif
	

help:
	@echo "make setup      - create .venv and install requirements"
	@echo "make reproduce  - train + evaluate, writing results/ (THE grading command)"
	@echo "make test       - run smoke tests"
	@echo "make lint       - byte-compile check (stdlib only)"
	@echo "make clean      - remove generated results"

setup:
	$(if $(filter Windows_NT,$(OS)),python,python3) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

# The single command a grader runs. Must recreate your reported results.
reproduce:
	$(PY) -m src.train --config config.yaml

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m py_compile $(wildcard src/*.py tests/*.py)

clean:
	rm -f results/*.png results/*.json results/*.pt results/*
