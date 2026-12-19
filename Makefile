# Common development tasks. Run `make help` to list them.
.DEFAULT_GOAL := help
.PHONY: help install doctor test coverage lint typecheck format serve benchmark golden hooks docs

UV := uv
PKG := parkinsons_Motor
RUFF_VERSION := 0.17.6
PYRIGHT_VERSION := 1.1.414
DOCS_ADDR ?= 127.0.0.1:8000
PYTEST_ARGS ?=

help:  ## List available targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-10s %s\n", $$1, $$2}'

install:  ## Fetch LFS data and install the environment with dev tools
	git lfs pull
	cd $(PKG) && $(UV) sync --extra dev

doctor:  ## Check the local setup without changing it (Python, packages, LFS data)
	@# uv run would create an empty .venv (and may download Python) when there is none.
	@test -d $(PKG)/.venv || { echo "No $(PKG)/.venv yet: run 'python scripts/check_setup.py', or 'make install'."; exit 1; }
	$(UV) run --no-sync --no-python-downloads --project $(PKG) python scripts/check_setup.py

test:  ## Run the test suite (use PYTEST_ARGS="..." to pass extra pytest arguments)
	cd $(PKG) && $(UV) run pytest$(if $(PYTEST_ARGS), $(PYTEST_ARGS))

coverage:  ## Run the tests with a coverage report
	cd $(PKG) && $(UV) run pytest --cov --cov-report=term-missing:skip-covered

lint:  ## Check linting and formatting (same as CI)
	$(UV)x ruff@$(RUFF_VERSION) check .
	$(UV)x ruff@$(RUFF_VERSION) format --check .

typecheck:  ## Type-check the core packages with pyright (same as CI)
	cd $(PKG) && $(UV) sync --extra dev && $(UV)x pyright@$(PYRIGHT_VERSION)

format:  ## Apply ruff fixes and formatting
	$(UV)x ruff@$(RUFF_VERSION) check --fix .
	$(UV)x ruff@$(RUFF_VERSION) format .

serve:  ## Run the environment server on http://localhost:8000
	$(UV) run --project $(PKG) server

benchmark:  ## Regenerate the scripted-baseline benchmark report in outputs/benchmark/
	$(UV) run --project $(PKG) python -m parkinsons_Motor.evaluation.eval_suite

golden:  ## Regenerate golden scores (only for intentional changes to results)
	cd $(PKG) && $(UV) run python -m parkinsons_Motor.tests.golden

hooks:  ## Install the pre-commit hooks
	$(UV)x pre-commit install

docs:  ## Preview the documentation site on http://localhost:8000 (use DOCS_ADDR=host:port to override)
	NO_MKDOCS_2_WARNING=1 uvx --with mkdocs-material==9.7.6 mkdocs serve --dev-addr $(DOCS_ADDR)
