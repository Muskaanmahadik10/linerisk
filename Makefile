PY ?= python

.PHONY: install data experiment train report test api docker all
install:      ## dependencies + package (editable)
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .
data:         ## download SECOM + AI4I from UCI, verify SHA-256
	$(PY) -m linerisk.data
experiment:   ## CV comparison, calibration, threshold, test, SHAP, drift; MLflow + reports/results.json (slow)
	$(PY) -m linerisk.experiment
train:        ## refit the selected recipes and save serving bundles to models/
	$(PY) -m linerisk.train
report:       ## write results tables into README.md and reports/results.md
	$(PY) -m linerisk.report
test:
	$(PY) -m pytest --cov --cov-report=term
api:
	uvicorn linerisk.api:app --reload --port 8000
docker:
	docker build -t linerisk . && docker run --rm -p 8000:8000 linerisk
all: data experiment report train test
