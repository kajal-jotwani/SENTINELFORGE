.DEFAULT_GOAL := help
.PHONY: help install dev lint typecheck test eval check clean openapi web

PY := uv run
SRC := packages services tests

help:
	@echo "install    install dependencies (Python 3.12 via uv)"
	@echo "dev        run the API with reload"
	@echo "lint       ruff check + format check"
	@echo "typecheck  mypy --strict"
	@echo "test       pytest"
	@echo "eval       retrieval evaluation"
	@echo "check      lint + typecheck + test + eval"

install:
	uv sync

dev:
	@if [ -f services/api/main.py ]; then \
		$(PY) uvicorn services.api.main:app --reload --port 8000; \
	else \
		echo "services/api/main.py does not exist yet (issue #25)"; exit 1; \
	fi

lint:
	$(PY) ruff check $(SRC)
	$(PY) ruff format --check $(SRC)

typecheck:
	$(PY) mypy $(SRC)

test:
	$(PY) pytest -q

eval:
	@if [ -f eval/questions.yaml ]; then \
		$(PY) python -m eval.runner; \
	else \
		echo "eval: no question set yet (issue #30) — skipping"; \
	fi

check: lint typecheck test eval

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

openapi:
	@$(PY) python -c "import json, pathlib; from services.api.main import create_app; \
	pathlib.Path('apps/web/openapi.json').write_text(json.dumps(create_app().openapi(), indent=2) + '\n')"
	@echo "wrote apps/web/openapi.json"

web:
	cd apps/web && npm ci && npm run build
