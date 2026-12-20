# Image légère du monitoring Random Forest (dashboard + drift check).
# Construire depuis la racine : docker build -f monitoring/Dockerfile -t web-attack-monitoring:v1-freeze .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Le dashboard et le drift check n'ont besoin que de numpy.
RUN pip install --no-cache-dir numpy==2.2.4

COPY monitoring/drift_check.py monitoring/dashboard.py monitoring/feedback_eval.py ./monitoring/
COPY reports/final_eval_test_v1_predictions.csv ./reports/

RUN mkdir -p /app/monitoring/logs \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/', timeout=2)"

CMD ["python", "-m", "monitoring.dashboard", "--serve", "--host", "0.0.0.0", "--port", "8501", \
     "--log", "/app/monitoring/logs/predictions.jsonl", \
     "--reference", "/app/reports/final_eval_test_v1_predictions.csv", \
     "--reference-column", "random_forest_proba"]
