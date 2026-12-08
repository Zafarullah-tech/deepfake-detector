.PHONY: setup preprocess train evaluate app test lint format clean help

PYTHON ?= python
CONFIG ?= configs/default.yaml
MODEL  ?= efficientnet_b0

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install dependencies and git hooks
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install facenet-pytorch --no-deps
	pre-commit install

preprocess:  ## Extract frames + face crops, build metadata and splits
	$(PYTHON) scripts/preprocess.py --config $(CONFIG)

train:  ## Train the CNN (override: make train MODEL=xception)
	$(PYTHON) scripts/train_cnn.py --config $(CONFIG) --set model.name=$(MODEL)

evaluate:  ## Evaluate best checkpoint on the test split
	$(PYTHON) scripts/evaluate.py --config $(CONFIG)

app:  ## Launch the Streamlit web app
	streamlit run app/main.py

test:  ## Run the test suite with coverage
	$(PYTHON) -m pytest tests/ -v --cov=src --cov-report=term-missing

lint:  ## Static checks (ruff + black --check)
	ruff check src app scripts tests
	black --check src app scripts tests

format:  ## Auto-format the code base
	ruff check --fix src app scripts tests
	black src app scripts tests

clean:  ## Remove caches and build artifacts
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
