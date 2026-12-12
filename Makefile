PY ?= python

.PHONY: install data reproduce smoke experiment train report check test lint api docker
install:      ## dependencies + package (editable)
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .
data:         ## download SECOM + AI4I from UCI, verify SHA-256
	$(PY) -m linerisk.data
reproduce:    ## every README number from raw data: experiment, models, load test, MLflow export, tables (~7 min on a quiet 2-core laptop, longer under load)
	$(PY) -m linerisk.reproduce
smoke:        ## small real-data training run (what CI runs)
	$(PY) -m linerisk.reproduce --smoke smoke_out
experiment:
	$(PY) -m linerisk.experiment
train:
	$(PY) -m linerisk.train
report:       ## rewrite generated README / ERROR_ANALYSIS sections from results/*.json
	$(PY) -m linerisk.report
check:        ## fail if generated sections are stale
	$(PY) -m linerisk.report --check
lint:
	ruff check linerisk integrations tests loadtest && ruff format --check linerisk integrations tests loadtest && mypy linerisk integrations
test:
	$(PY) -m pytest --cov --cov-report=term
api:
	uvicorn linerisk.api:app --reload --port 8000
docker:
	docker build -t linerisk . && docker run --rm -p 8000:8000 linerisk
