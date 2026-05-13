.PHONY: install data train test notebook clean

install:
	pip install -e ".[dev]"

data:
	python scripts/generate_data.py

train:
	python scripts/train.py

predict:
	python scripts/predict.py --input data/new_applicants.csv --output data/scores.csv

test:
	pytest tests/ -v

notebook:
	jupytext --to notebook notebooks/analysis.py
	jupyter lab notebooks/analysis.ipynb

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf .pytest_cache htmlcov .coverage
	rm -f notebooks/analysis.ipynb
