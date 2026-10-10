PYTHON ?= $(shell command -v python3.11 || command -v python3.12 || command -v python3.13 || echo python3)
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: setup test lint fmt validate data train-asr train-llm eval demo drift promote

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -U pip
	$(BIN)/pip install -q -e '.[dev]'

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests
	$(BIN)/mypy
	$(BIN)/lint-imports

fmt:
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

validate:
	$(BIN)/codemix validate-config configs/baseline.yaml
	$(BIN)/codemix validate-config configs/improved.yaml
	$(BIN)/codemix validate-config configs/stub.yaml
	$(BIN)/codemix validate-scenario collections

# Placeholders, implemented by later tasks in plan.md §11.
data:      ; @echo "not implemented yet (Task 3)"; exit 1
train-asr: ; @echo "not implemented yet (Task 10)"; exit 1
train-llm: ; @echo "not implemented yet (Task 11)"; exit 1
eval:      ; @echo "not implemented yet (Tasks 3, 6, 9, 11, 14)"; exit 1
demo:      ; @echo "not implemented yet (Task 12)"; exit 1
drift:     ; @echo "not implemented yet (Task 17)"; exit 1
promote:   ; @echo "not implemented yet (Task 16)"; exit 1
