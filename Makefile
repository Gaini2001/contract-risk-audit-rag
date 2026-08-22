.PHONY: help setup install data parse chunk embed index gold api ui dev eval eval-smoke ablation test lint fmt clean

help:
	@echo "Legal Contract RAG — Grounded RAG for Contract Review"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  setup          Install dependencies and download models"
	@echo "  install        Install in development mode"
	@echo ""
	@echo "Data Pipeline (Offline):"
	@echo "  data           Fetch and parse CUAD dataset"
	@echo "  parse          Parse and clean contracts (01_parse.py)"
	@echo "  chunk          Create parent/child chunks (02_chunk.py)"
	@echo "  embed          Embed chunks and build Chroma (03_embed_index.py)"
	@echo "  gold           Build evaluation gold set (04_build_gold.py)"
	@echo "  index          Run all indexing stages (parse → chunk → embed → gold)"
	@echo ""
	@echo "Services:"
	@echo "  api            Start FastAPI server on :8000"
	@echo "  ui             Start Streamlit UI on :8501"
	@echo "  dev            Start both FastAPI and Streamlit"
	@echo ""
	@echo "Evaluation:"
	@echo "  eval           Run full evaluation suite (05_run_eval.py)"
	@echo "  eval-smoke     Run smoke test on 60 queries (fail if ≤-3% on composite score)"
	@echo "  ablation       Run ablation experiments (06_ablation.py)"
	@echo ""
	@echo "Quality:"
	@echo "  test           Run pytest suite with coverage"
	@echo "  lint           Run ruff lint checks"
	@echo "  fmt            Format code with ruff"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean          Remove cache, logs, and temporary files"
	@echo "  docker         Build and run with Docker Compose"

setup: install
	@echo "✓ Setting up Legal Contract RAG..."
	@mkdir -p data/raw/CUAD_v1 data/processed data/eval data/index data/cache data/traces
	@python -m nltk.downloader punkt stopwords 2>/dev/null || true
	@echo "✓ Setup complete. Next: make data"

install:
	@echo "Installing dependencies..."
	pip install -e ".[dev]"
	@echo "✓ Dependencies installed"

data:
	@echo "Fetching CUAD dataset..."
	python scripts/00_fetch_data.py
	@echo "✓ Dataset fetched"

parse:
	@echo "Parsing and cleaning contracts..."
	python scripts/01_parse.py
	@echo "✓ Contracts parsed"

chunk:
	@echo "Creating chunks..."
	python scripts/02_chunk.py
	@echo "✓ Chunks created"

embed:
	@echo "Embedding chunks and indexing..."
	python scripts/03_embed_index.py
	@echo "✓ Index built"

gold:
	@echo "Building evaluation gold set..."
	python scripts/04_build_gold.py
	@echo "✓ Gold set built"

index: parse chunk embed gold
	@echo "✓ Full indexing pipeline complete"

api:
	@echo "Starting FastAPI server on http://localhost:8000"
	uvicorn legal_rag.api.main:app --reload --host 0.0.0.0 --port 8000

ui:
	@echo "Starting Streamlit UI on http://localhost:8501"
	streamlit run ui/app.py --server.port 8501

dev:
	@echo "Starting FastAPI (:8000) and Streamlit (:8501)..."
	@echo "Press Ctrl+C to stop both services"
	@( uvicorn legal_rag.api.main:app --reload --host 0.0.0.0 --port 8000 & \
	   sleep 2 && streamlit run ui/app.py --server.port 8501 & \
	   wait )

eval:
	@echo "Running full evaluation suite..."
	python scripts/05_run_eval.py
	@echo "✓ Evaluation complete. See reports/"

eval-smoke:
	@echo "Running smoke test (60 queries)..."
	python scripts/05_run_eval.py --smoke --fail-if-delta-below -3
	@echo "✓ Smoke test passed"

ablation:
	@echo "Running ablation experiments..."
	python scripts/06_ablation.py
	@echo "✓ Ablation complete. See reports/"

test:
	@echo "Running test suite..."
	pytest tests/ -v --cov=legal_rag --cov-report=html
	@echo "✓ Tests passed. Coverage report: htmlcov/index.html"

lint:
	@echo "Linting with ruff..."
	ruff check legal_rag ui scripts tests
	@echo "✓ No lint issues"

fmt:
	@echo "Formatting with ruff..."
	ruff format legal_rag ui scripts tests
	@echo "✓ Code formatted"

clean:
	@echo "Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf htmlcov .coverage
	rm -rf data/cache/*.db
	@echo "✓ Cleanup complete"

docker:
	docker compose up --build

.DEFAULT_GOAL := help
