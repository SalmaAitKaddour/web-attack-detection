# Image de l'API de détection d'attaques web (Random Forest gelé v1-freeze).
#
# Construire depuis la racine du dépôt :
#   docker build -f serving/Dockerfile -t web-attack-api:v1-freeze .
#
# Le modèle gelé models/random_forest.joblib (SHA-256 BD3D56D3...196D17, non
# versionné dans Git) doit être présent dans le contexte de build : son
# empreinte et son chargement sont vérifiés pendant le build.
# Python 3.11 + scikit-learn 1.6.1 = environnement du gel.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/random_forest.joblib

WORKDIR /app

# Dépendances strictement nécessaires à l'API (pas torch/transformers).
COPY serving/requirements.txt ./serving/requirements.txt
RUN pip install --no-cache-dir -r serving/requirements.txt

# Code nécessaire à l'inférence : src.features, src.preprocessing, serving.app.
COPY src/__init__.py ./src/__init__.py
COPY src/features ./src/features
COPY src/preprocessing ./src/preprocessing
COPY serving/__init__.py ./serving/__init__.py
COPY serving/app ./serving/app

# Modèle gelé : vérifié (SHA-256, format, seuil) au moment du build.
COPY models/random_forest.joblib ./models/random_forest.joblib
RUN python -c "from pathlib import Path; from serving.app.main import load_frozen_model; m = load_frozen_model(Path('/app/models/random_forest.joblib')); print('Modele gele verifie :', m.sha256, '| seuil :', m.threshold)"

# Journalisation : dossier accessible à l'utilisateur non-root (volume Docker).
RUN mkdir -p /app/monitoring/logs \
    && touch /app/monitoring/logs/.keep \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "serving.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
