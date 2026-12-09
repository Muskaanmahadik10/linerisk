# Serving image: downloads the UCI data (checksum-verified), refits the two models from the recipe recorded in
# results/<dataset>.json, checks they reproduce the experiment's test predictions, and serves them with FastAPI. The experiment itself (CV, MLflow, figures) is not run here.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md ./
COPY linerisk ./linerisk
COPY results/secom.json results/ai4i.json results/secom_test_predictions.csv results/ai4i_test_predictions.csv ./results/
RUN python -m linerisk.data && python -m linerisk.train
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
CMD ["uvicorn", "linerisk.api:app", "--host", "0.0.0.0", "--port", "8000"]
