PY ?= .venv/Scripts/python
.PHONY: setup data seed build run test eval loadtest

setup:
	python -m venv .venv && $(PY) -m pip install -r requirements.txt && cd frontend && npm install

data:
	$(PY) data/synthetic/generate.py

seed: data
	cd backend && ../$(PY) -m app.seed --summarize

build:
	cd frontend && npm run build

run:
	cd backend && ../$(PY) -m uvicorn app.main:app --port 8000

test:
	cd backend && ../$(PY) -m pytest -q
	cd frontend && npm run lint && npm test && npm run build

eval:
	$(PY) eval/run_eval.py --provider extractive

loadtest:
	$(PY) -m locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 60s
