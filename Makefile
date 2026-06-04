# =============================================================================
# Store Intelligence Hackathon - Makefile
# =============================================================================
# AI PROMPT USED:
# Generate an enterprise-grade Makefile for a FastAPI + SQLite + OpenCV retail
# store intelligence hackathon solution. It must include local setup, dependency
# install, API run, pipeline run, smoke test, pytest, coverage, lint, format,
# typecheck, Docker build/up/down/logs, Docker pipeline/smoke/tests/dashboard,
# cleanup, and readiness commands. Commands must be explicit, safe, and useful
# for local and Docker acceptance testing.
# =============================================================================

SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

PYTHON ?= python
PIP ?= pip
UVICORN ?= uvicorn
PYTEST ?= pytest
RUFF ?= ruff
MYPY ?= mypy
DOCKER ?= docker
DOCKER_COMPOSE ?= docker compose

API_HOST ?= 0.0.0.0
API_PORT ?= 8000
API_BASE_URL ?= http://localhost:8000
STORE_ID ?= STORE_BLR_002
FRAME_SKIP ?= 5
MAX_FRAMES_PER_VIDEO ?=
EVENTS_PATH ?= data/output/events.jsonl
SMOKE_REPORT ?= data/output/smoke_test_report.json

.PHONY: help
help: ## Show available commands
	@echo "Store Intelligence Hackathon Commands"
	@echo "====================================="
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make <target>\n\nTargets:\n"} /^[a-zA-Z0-9_.-]+:.*##/ {printf "  \033[36m%-28s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo "\nExamples:"
	@echo "  make setup"
	@echo "  make run-api"
	@echo "  make run-pipeline"
	@echo "  make smoke"
	@echo "  make test"
	@echo "  make docker-up"

# -----------------------------------------------------------------------------
# Local environment
# -----------------------------------------------------------------------------

.PHONY: venv
venv: ## Create local virtual environment in .venv
	$(PYTHON) -m venv .venv
	@echo "Virtual environment created at .venv"
	@echo "Activate with: source .venv/bin/activate"

.PHONY: install
install: ## Install runtime and dev dependencies from requirements.txt
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -r requirements.txt

.PHONY: setup
setup: install dirs ## Install dependencies and create runtime directories
	@if [ ! -f .env ]; then cp .env.example .env; echo "Created .env from .env.example"; else echo ".env already exists"; fi
	@echo "Setup complete. Run: make run-api"

.PHONY: dirs
dirs: ## Create runtime directories
	mkdir -p data/output data/output/layouts logs

.PHONY: inventory
inventory: ## Print dataset inventory using app settings
	$(PYTHON) - <<'PY'
from app.config import settings
import json
print(json.dumps(settings.dataset_inventory(), indent=2, ensure_ascii=False))
PY

# -----------------------------------------------------------------------------
# API and pipeline
# -----------------------------------------------------------------------------

.PHONY: run-api
run-api: dirs ## Run FastAPI API locally with reload
	$(UVICORN) app.main:app --host $(API_HOST) --port $(API_PORT) --reload

.PHONY: run-api-prod
run-api-prod: dirs ## Run FastAPI API locally without reload
	$(UVICORN) app.main:app --host $(API_HOST) --port $(API_PORT)

.PHONY: run-pipeline
run-pipeline: dirs ## Run detection pipeline locally
	@if [ -n "$(MAX_FRAMES_PER_VIDEO)" ]; then \
		bash pipeline/run.sh --frame-skip $(FRAME_SKIP) --max-frames-per-video $(MAX_FRAMES_PER_VIDEO); \
	else \
		bash pipeline/run.sh --frame-skip $(FRAME_SKIP); \
	fi

.PHONY: run-pipeline-fast
run-pipeline-fast: dirs ## Run detection pipeline with quick frame cap for smoke/debug
	bash pipeline/run.sh --frame-skip $(FRAME_SKIP) --max-frames-per-video 300

.PHONY: run-pipeline-synthetic
run-pipeline-synthetic: dirs ## Run detection pipeline with explicit synthetic fallback
	bash pipeline/run.sh --frame-skip $(FRAME_SKIP) --synthetic-fallback

.PHONY: ingest-generated
ingest-generated: ## Ingest generated data/output/events_payload.json into local API
	curl -X POST $(API_BASE_URL)/events/ingest \
		-H "Content-Type: application/json" \
		--data-binary @data/output/events_payload.json
	@echo

.PHONY: verify-api
verify-api: ## Call core API endpoints for selected STORE_ID
	@echo "Health:"
	@curl -fsS $(API_BASE_URL)/health | $(PYTHON) -m json.tool
	@echo "\nMetrics:"
	@curl -fsS $(API_BASE_URL)/stores/$(STORE_ID)/metrics | $(PYTHON) -m json.tool
	@echo "\nFunnel:"
	@curl -fsS $(API_BASE_URL)/stores/$(STORE_ID)/funnel | $(PYTHON) -m json.tool
	@echo "\nHeatmap:"
	@curl -fsS $(API_BASE_URL)/stores/$(STORE_ID)/heatmap | $(PYTHON) -m json.tool
	@echo "\nAnomalies:"
	@curl -fsS $(API_BASE_URL)/stores/$(STORE_ID)/anomalies | $(PYTHON) -m json.tool

.PHONY: dashboard
dashboard: ## Run terminal dashboard locally
	$(PYTHON) -m dashboard.terminal_dashboard --api-base-url $(API_BASE_URL) --store-id $(STORE_ID) --refresh-seconds 5

.PHONY: dashboard-once
dashboard-once: ## Render terminal dashboard once and exit
	$(PYTHON) -m dashboard.terminal_dashboard --api-base-url $(API_BASE_URL) --store-id $(STORE_ID) --once

# -----------------------------------------------------------------------------
# Smoke and tests
# -----------------------------------------------------------------------------

.PHONY: smoke
smoke: dirs ## Run smoke test against local API
	$(PYTHON) -m scripts.smoke_test \
		--api-base-url $(API_BASE_URL) \
		--store-id $(STORE_ID) \
		--events-path $(EVENTS_PATH) \
		--json-report $(SMOKE_REPORT)

.PHONY: smoke-minimal
smoke-minimal: dirs ## Run smoke test with built-in minimal payload if generated events are absent
	$(PYTHON) -m scripts.smoke_test \
		--api-base-url $(API_BASE_URL) \
		--store-id $(STORE_ID) \
		--events-path missing-events.jsonl \
		--no-validate-events-file \
		--json-report $(SMOKE_REPORT)

.PHONY: test
test: ## Run full pytest suite
	$(PYTEST) -q

.PHONY: test-fast
test-fast: ## Run pytest and stop at first failure
	$(PYTEST) -q --maxfail=1

.PHONY: test-cov
test-cov: ## Run pytest with coverage report
	$(PYTEST) --cov=app --cov=pipeline --cov=dashboard --cov=scripts --cov-report=term-missing --cov-report=html:data/output/coverage_html

.PHONY: lint
lint: ## Run Ruff lint checks
	$(RUFF) check .

.PHONY: lint-fix
lint-fix: ## Run Ruff lint checks with autofix
	$(RUFF) check . --fix

.PHONY: format
format: ## Format code using Ruff formatter
	$(RUFF) format .

.PHONY: typecheck
typecheck: ## Run mypy type checks
	$(MYPY) app pipeline dashboard scripts

.PHONY: quality
quality: lint typecheck test ## Run lint, typecheck, and tests

# -----------------------------------------------------------------------------
# Docker
# -----------------------------------------------------------------------------

.PHONY: docker-build
docker-build: ## Build Docker image
	$(DOCKER_COMPOSE) build

.PHONY: docker-up
docker-up: ## Start API with Docker Compose
	$(DOCKER_COMPOSE) up --build

.PHONY: docker-up-detached
docker-up-detached: ## Start API with Docker Compose in background
	$(DOCKER_COMPOSE) up --build -d

.PHONY: docker-down
docker-down: ## Stop Docker Compose services
	$(DOCKER_COMPOSE) down

.PHONY: docker-logs
docker-logs: ## Follow API logs
	$(DOCKER_COMPOSE) logs -f store-intelligence-api

.PHONY: docker-health
docker-health: ## Check Docker API health endpoint
	curl -fsS $(API_BASE_URL)/health | $(PYTHON) -m json.tool

.PHONY: docker-pipeline
docker-pipeline: ## Run detection pipeline Docker profile
	$(DOCKER_COMPOSE) --profile pipeline run --rm detection-pipeline

.PHONY: docker-smoke
docker-smoke: ## Run smoke test Docker profile
	$(DOCKER_COMPOSE) --profile smoke run --rm smoke-test

.PHONY: docker-dashboard
docker-dashboard: ## Run terminal dashboard Docker profile
	$(DOCKER_COMPOSE) --profile dashboard run --rm terminal-dashboard

.PHONY: docker-test
docker-test: ## Run pytest Docker profile
	$(DOCKER_COMPOSE) --profile test run --rm test-runner

.PHONY: docker-shell
docker-shell: ## Open shell inside API image
	$(DOCKER_COMPOSE) run --rm store-intelligence-api sh

.PHONY: docker-clean
docker-clean: ## Stop services and remove local containers for this project
	$(DOCKER_COMPOSE) down --remove-orphans

# -----------------------------------------------------------------------------
# Validation/readiness
# -----------------------------------------------------------------------------

.PHONY: validate-jsonl
validate-jsonl: ## Validate generated JSONL events
	$(PYTHON) - <<'PY'
from pipeline.emit import validate_jsonl_file
from pathlib import Path
path = Path("$(EVENTS_PATH)")
valid_count, errors = validate_jsonl_file(path)
print({"path": str(path), "valid_count": valid_count, "error_count": len(errors), "errors": errors[:10]})
raise SystemExit(0 if valid_count > 0 and not errors else 1)
PY

.PHONY: readiness
readiness: inventory validate-jsonl ## Run local readiness checks that do not require API server
	@echo "Readiness checks completed."

.PHONY: full-local-demo
full-local-demo: run-pipeline ## Run pipeline only; then start API separately and ingest output
	@echo "Pipeline complete. Start API with: make run-api"
	@echo "Then ingest with: make ingest-generated"
	@echo "Then verify with: make verify-api"

# -----------------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------------

.PHONY: clean
clean: ## Remove Python caches and test caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage .coverage.*

.PHONY: clean-output
clean-output: ## Remove generated output artifacts but keep folders
	rm -rf data/output/*
	mkdir -p data/output data/output/layouts

.PHONY: clean-db
clean-db: ## Remove local SQLite database files
	rm -f data/*.db data/*.sqlite data/*.sqlite3 data/*.db-* data/*.sqlite-* data/*.sqlite3-*

.PHONY: clean-all
clean-all: clean clean-output clean-db ## Clean caches, outputs, and local DB
	@echo "Clean complete."
