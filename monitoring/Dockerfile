# Image légère du monitoring Random Forest :
#   - dashboard HTML autonome (port 8501)
#   - drift_check.py (PSI/KS + webhook)
#   - exporter.py (métriques Prometheus dérive/feedback, port 9101)
#   - alert_receiver.py (récepteur webhook Alertmanager, port 5005)
#   - feedback_eval.py (métriques à partir des labels terrain)
# Construire depuis la racine : docker build -f monitoring/Dockerfile -t web-attack-monitoring:v1-freeze .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Ces scripts n'ont besoin que de numpy (pas de scikit-learn).
RUN pip install --no-cache-dir numpy==2.2.4

COPY monitoring/drift_check.py monitoring/dashboard.py monitoring/feedback_eval.py \
     monitoring/exporter.py monitoring/alert_receiver.py ./monitoring/
COPY reports/final_eval_test_v1_predictions.csv ./reports/

RUN mkdir -p /app/monitoring/logs \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501 9101 5005

CMD ["python", "-m", "monitoring.dashboard", "--serve", "--host", "0.0.0.0", "--port", "8501", \
     "--log", "/app/monitoring/logs/predictions.jsonl", \
     "--reference", "/app/reports/final_eval_test_v1_predictions.csv", \
     "--reference-column", "random_forest_proba"]
