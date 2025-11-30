.PHONY: help install test lint format clean docker-build docker-up docker-down

# Default target
help:
	@echo "Available commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make lint          - Run linting"
	@echo "  make format        - Format code"
	@echo "  make clean         - Clean temporary files"
	@echo "  make docker-build  - Build Docker images"
	@echo "  make docker-up     - Start Docker containers"
	@echo "  make docker-down   - Stop Docker containers"
	@echo "  make notebook      - Start Jupyter notebook"
	@echo "  make airflow       - Start Airflow"

# Install dependencies
install:
	pip install -r requirements.txt

# Run tests
test:
	pytest tests/ -v --cov=src --cov-report=html

# Run linting
lint:
	flake8 src tests
	mypy src
	pylint src

# Format code
format:
	black src tests
	isort src tests

# Clean temporary files
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf htmlcov/
	rm -rf .coverage

# Docker commands
docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

# Development tools
notebook:
	jupyter notebook notebooks/

airflow:
	airflow db init
	airflow webserver --port 8080 &
	airflow scheduler

# Database migrations
db-init:
	python src/utils/init_db.py

# Train models
train:
	python src/models/train.py

# Run API server
api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
