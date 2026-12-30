PY ?= python3
export PYTHONPATH := src

.PHONY: install dev test demo clean

install:
	$(PY) -m pip install -r requirements.txt

dev:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest tests/ -q

demo:
	$(PY) -m audioae demo --epochs 40

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
