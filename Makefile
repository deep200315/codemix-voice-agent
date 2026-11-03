PYTHON ?= $(shell command -v python3.11 || command -v python3.12 || command -v python3.13 || echo python3)
VENV   := .venv
BIN    := $(VENV)/bin

.PHONY: setup test lint fmt validate eval-asr dashboard data data-mucs train-asr train-llm eval demo drift promote

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -q -U pip
	$(BIN)/pip install -q -e '.[dev,asr,asr-mlx]'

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
	$(BIN)/codemix validate-scenario delivery

# Placeholders, implemented by later tasks in plan.md §11.
data: data-mucs

data-mucs:
	mkdir -p data/raw/mucs
	cd data/raw/mucs && curl -fL -C - --retry 5 -o Hindi-English_test.tar.gz \
		https://www.openslr.org/resources/104/Hindi-English_test.tar.gz && tar -xzf Hindi-English_test.tar.gz
	$(BIN)/codemix prep-mucs data/raw/mucs/test
ASR_TRAIN ?= data/manifests/mucs_hi-en_train.jsonl
train-asr:
	$(BIN)/codemix train-asr --config configs/train/asr_lora_whisper_small.yaml --train $(ASR_TRAIN) \
		$(if $(MAX_STEPS),--max-steps $(MAX_STEPS) --output-dir models/asr_smoke) $(if $(RESUME),--resume)
train-llm: ; @echo "not implemented yet (Task 11)"; exit 1
eval:      ; @echo "full eval not implemented yet (Tasks 6, 9, 11, 14); use eval-asr"; exit 1

MANIFEST ?= data/manifests/mucs_hi-en_test.jsonl
CONFIG   ?= configs/baseline.yaml
eval-asr:
	$(BIN)/codemix eval-asr $(MANIFEST) --config $(CONFIG) $(if $(LIMIT),--limit $(LIMIT)) $(if $(RESUME),--resume)

RUN ?= asr_baseline_mucs_hi-en_test
dashboard:
	$(BIN)/codemix dashboard results/live/$(RUN).jsonl
demo:      ; @echo "not implemented yet (Task 12)"; exit 1
# Weekly drift job (cron). Build the reference once: codemix build-reference <eval or traffic JSONL>.
DRIFT_REF ?= data/drift/reference.json
TRAFFIC   ?= data/traffic/server/turns.jsonl
drift:
	$(BIN)/codemix drift --reference $(DRIFT_REF) --window $(TRAFFIC) \
		--review-queue data/review/queue.jsonl --fail-on-alert

# Gate a registered candidate against production (plan.md §8.3) and, if it passes, advance it
# one stage (candidate -> shadow -> production). DRY_RUN=1 only prints the decision.
#   make promote MODEL=llm-collections [VERSION=3] [TO=production] [TOLERANCES=path.yaml]
VERSION ?= candidate
promote:
	$(if $(MODEL),,$(error MODEL is required, e.g. make promote MODEL=llm-collections))
	$(BIN)/codemix promote --candidate models:/$(MODEL)/$(VERSION) \
		$(if $(TOLERANCES),--tolerances $(TOLERANCES)) $(if $(TO),--to $(TO)) $(if $(DRY_RUN),,--apply)
