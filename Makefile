# Tiandao 系统 — 开发工作流

PYTHON = python
PYTEST = $(PYTHON) -m pytest
VERIFY = $(PYTHON) scripts/verify_integration.py
COMPILE = $(PYTHON) -m py_compile

.PHONY: all test verify lint clean install dev help docs

help:
	@echo "Tiandao 开发命令:"
	@echo "  make install   安装依赖"
	@echo "  make test      运行测试 (44 tests)"
	@echo "  make verify    系统集成验证"
	@echo "  make lint      代码检查"
	@echo "  make fix       自动修复代码风格"
	@echo "  make docs      生成 Sphinx API 文档"
	@echo "  make clean     清理缓存"
	@echo "  make all       test + verify + lint"
	@echo "  make dev       安装开发依赖"

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	$(PYTEST) tests/ -v --tb=short

test-cov:
	$(PYTEST) tests/ --cov=src --cov-report=term --cov-report=html

verify:
	$(VERIFY)

verify-all:
	$(VERIFY)
	$(PYTHON) scripts/check_orphan_classes.py --layer 4
	$(PYTHON) scripts/check_duplicate_signatures.py
	$(PYTHON) scripts/detect_lazy_imports.py

docs:
	cd docs && $(PYTHON) -m sphinx -b html . _build/html

lint:
	$(PYTHON) -m flake8 src --max-line-length=120 --ignore=E501,W503,E203 || true
	$(PYTHON) -m pylint src --rcfile=pyproject.toml || true

fix:
	$(PYTHON) -m black src/ --line-length=120 || true
	$(PYTHON) -m isort src/ --profile black --line-length=120 || true

clean:
	-rm -rf __pycache__ .pytest_cache .coverage htmlcov dist build *.egg-info
	-find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
	-find . -type f -name "*.pyc" -delete 2>/dev/null
	-rm -rf docs/_build

all: test verify lint
