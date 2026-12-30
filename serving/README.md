# API de détection d'attaques web (FastAPI)

Recharge le Random Forest gelé `v1-freeze` (39 features handcrafted, seuil 0,5921)
sans réentraînement. Le prétraitement est identique à l'entraînement :
`normalize_request` puis `extract_features`.

## Prérequis

- Python 3.11 + scikit-learn 1.6.1 (environnement du gel : le pickle ne se charge
  pas avec scikit-learn 1.10) ;
- l'artefact gelé `random_forest.joblib` (SHA-256
  `BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17`), qui n'est
  pas versionné dans Git.

## Lancer

```bash
MODEL_PATH=/chemin/vers/random_forest.joblib \
  uvicorn serving.app.main:app --host 0.0.0.0 --port 8000
```

Par défaut, `MODEL_PATH` vaut `models/random_forest.joblib`. Si le fichier est
absent ou n'a pas l'empreinte du gel, l'API refuse de démarrer.

## Endpoints

- `GET /health` : état du service, empreinte du modèle, seuil, nombre de features ;
- `POST /predict` : probabilité d'injection et label.

### Deux formes de requête

1. Requête brute (recommandé : l'API normalise elle-même) :

```json
{"method": "GET", "url": "/rest/products/search?q=1' or 1=1--", "body": ""}
```

2. Requête déjà normalisée (`method + url + body`, minuscules) :

```json
{"text": "get /rest/products/search?q=1' or 1=1--"}
```

Ne pas mélanger les deux formes (réponse 422).

### Réponse de `/predict`

```json
{"label": 1, "score": 0.932908, "threshold": 0.5920564865853702}
```

`label = 1` si `score >= threshold` (injection), sinon `0`.

## Tests

```bash
MODEL_PATH=/chemin/vers/random_forest.joblib pytest tests/test_api.py
```

Sans modèle gelé accessible, les tests dépendant du modèle sont ignorés (`skip`).

## Docker

### Prérequis

- le fichier `models/random_forest.joblib` doit être le modèle gelé (SHA-256
  `BD3D56D3…196D17`). Il est ignoré par Git mais inclus dans l'image ; son
  empreinte et son chargement sont vérifiés pendant le build (le build échoue
  si le mauvais modèle est présent) ;
- un accès au démon Docker (utilisateur dans le groupe `docker`).

### Construire et lancer

Depuis la racine du dépôt :

```bash
docker build -f serving/Dockerfile -t web-attack-api:v1-freeze .
docker run --rm -p 8000:8000 web-attack-api:v1-freeze
curl http://127.0.0.1:8000/health
```

L'image :

- part de `python:3.11-slim` + `serving/requirements.txt` (dépendances de l'API
  uniquement, pas `torch` ni `transformers`) ;
- ne copie que le code utile à l'inférence (`src/features`,
  `src/preprocessing`, `serving/app`) et le modèle gelé ;
- tourne avec un utilisateur non-root (`appuser`) ;
- expose le port 8000 et déclare un `HEALTHCHECK` sur `/health`.

Le `HEALTHCHECK` peut être testé par `docker inspect --format '{{.State.Health.Status}}' <conteneur>`.

Pour utiliser un autre emplacement du modèle gelé sans reconstruire :

```bash
docker run --rm -p 8000:8000 \
  -v /chemin/vers/le/modele:/frozen:ro \
  -e MODEL_PATH=/frozen/random_forest.joblib \
  web-attack-api:v1-freeze
```

## Journalisation des prédictions (monitoring)

Chaque appel `POST /predict` ajoute une ligne JSONL (timestamp, `request_id`,
`model_sha256`, seuil, label, score, latence, mode d'entrée, méthode, longueur
et empreinte SHA-256 du texte normalisé ; le texte brut n'est pas stocké) dans
`monitoring/logs/predictions.jsonl` par défaut.

- `PREDICTION_LOG_PATH=/chemin/predictions.jsonl` pour changer de fichier ;
- `PREDICTION_LOG_PATH=""` pour désactiver la journalisation ;
- en Docker, monter un volume pour conserver les logs :

```bash
docker run --rm -p 8000:8000 \
  -v "$(pwd)/monitoring/logs:/app/monitoring/logs" \
  web-attack-api:v1-freeze
```

Une erreur d'écriture du journal ne fait jamais échouer `/predict` (simple
avertissement dans les logs applicatifs).

## Rapport de monitoring / dérive

```bash
python -m monitoring.drift_check \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/report.json
```

Le script calcule le taux d'alertes, la distribution des scores et des
latences, puis PSI et KS par rapport à la référence. Codes retour : `0` OK ou
avertissement, `1` alerte dérive, `2` aucune donnée exploitable.

## Batch, feedback et sécurité

- `POST /predict/batch` : `{"items": [<PredictRequest>, ...]}` (1 à 256 éléments).
  Réponse : `{"n": ..., "results": [PredictResponse, ...]}`. Chaque élément est
  journalisé avec `batch_index`.
- `POST /feedback` : `{"request_id": "...", "true_label": 0|1}` associe un label
  terrain à une prédiction déjà journalisée (fichier `FEEDBACK_LOG_PATH`,
  défaut `monitoring/logs/feedback.jsonl`, `""` pour désactiver).
- `GET /health` expose aussi `model_source` (`file` ou `mlflow`) et
  `model_version` (version MLflow si chargée depuis le registry).
- `GET /metrics` expose les métriques Prometheus de l'API (requêtes HTTP,
  durée, prédictions par label, distribution des scores, latence de prédiction,
  feedback, informations du modèle gelé). Le package `prometheus-client` est
  inclus dans `serving/requirements.txt`.

### Variables d'environnement

| Variable | Effet |
|---|---|
| `MODEL_PATH` | Chemin du `random_forest.joblib` gelé (défaut `models/random_forest.joblib`) |
| `MODEL_SOURCE` | `file` (défaut) ou `mlflow` : tente le Model Registry puis bascule sur le fichier |
| `MLFLOW_TRACKING_URI` | URI de tracking MLflow (défaut : configuration MLflow locale) |
| `MLFLOW_MODEL_NAME` / `MLFLOW_MODEL_ALIAS` | Défauts `web-attack-random-forest` / `v1-freeze` |
| `PREDICTION_LOG_PATH` | Journal JSONL des prédictions (`""` désactive) |
| `FEEDBACK_LOG_PATH` | Journal JSONL des labels terrain (`""` désactive) |
| `API_KEY` | Si défini, exige l'en-tête `X-API-Key` sur `/predict`, `/predict/batch`, `/feedback` |
| `RATE_LIMIT_PER_MINUTE` | Limite en mémoire par IP sur les endpoints de prédiction/feedback |
| `CORS_ORIGINS` | Origines autorisées séparées par des virgules |

Le chargement depuis MLflow (`MODEL_SOURCE=mlflow`) nécessite le paquet
`mlflow` (non inclus dans l'image API minimale) et vérifie le tag de version
`model_sha256` par rapport au gel `v1-freeze` avant de charger le modèle.
En cas d'échec, l'API tente le fichier `MODEL_PATH` (fallback).

## Stack Docker complète (API + monitoring)

Depuis la racine du dépôt :

```bash
docker compose up --build
# API        : http://127.0.0.1:8000/
# Dashboard  : http://127.0.0.1:8501/
# Prometheus : http://127.0.0.1:9090/
# Grafana    : http://127.0.0.1:3000/   (admin / admin par défaut)
# Alertmanager : http://127.0.0.1:9093/
```

Services :
- `api` : image `serving/Dockerfile`, volume nommé `monitoring_logs` pour
  persister `predictions.jsonl` et `feedback.jsonl` ;
- `monitoring` : dashboard HTML (thème clair) régénéré à chaque requête ;
- `drift-check` : vérification périodique PSI/KS (intervalle
  `CHECK_INTERVAL_SECONDS`, défaut 900 s) et POST vers `WEBHOOK_URL` si le
  statut est `alert` ;
- `exporter` : métriques Prometheus de dérive et de feedback (`:9101/metrics`) ;
- `prometheus`, `alertmanager`, `alert-receiver` : collecte, règles d'alerte,
  routage et journalisation des alertes dans `monitoring/logs/alerts.jsonl` ;
- `loki`, `promtail`, `grafana` : collecte des logs JSONL, stockage et
  visualisation (datasources et dashboard `web-attack-rf-v1` provisionnés).

Voir `monitoring/README.md` pour le détail de la stack d'observabilité.
