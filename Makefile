.PHONY: help install test lint format typecheck clean kernel notebook pipeline

# Default target
help:
	@echo "Demand Forecasting - Available commands:"
	@echo "  make install       - Create venv and install all dependencies"
	@echo "  make test          - Run tests with coverage"
	@echo "  make lint          - Run ruff linter"
	@echo "  make format        - Format code with ruff"
	@echo "  make typecheck     - Run mypy type checking"
	@echo "  make kernel        - Register Jupyter kernel"
	@echo "  make notebook      - Start Jupyter Lab"
	@echo "  make pipeline      - Run full forecasting pipeline"
	@echo "  make clean         - Remove generated files and cache"

# Installation
install:
	uv sync --all-extras

# Testing
test:
	uv run pytest

test-unit:
	uv run pytest tests/ -k "not integration"

# Linting and formatting
lint:
	uv run ruff check .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

# Type checking
typecheck:
	uv run mypy src/

# Jupyter
kernel:
	uv run python -m ipykernel install --user --name=demand-forecast --display-name="Demand Forecast"

notebook:
	uv run jupyter lab

# Pipeline
pipeline:
	uv run python run_pipeline.py

# Clean
clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .coverage htmlcov
	rm -rf src/demand_forecast.egg-info dist build
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Development setup (run once)
dev-setup: install kernel
	@echo "Development environment ready!"
	@echo "Run 'make notebook' to start Jupyter Lab"