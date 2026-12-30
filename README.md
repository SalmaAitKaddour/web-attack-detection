# Web Attack Detection — Random Forest MLOps

Détection d'attaques web (injections SQL) à partir de requêtes HTTP.
Ce dépôt présente le volet **Random Forest** du projet *Machine Learning for Web Attack Detection*
(Groupe 2, Master AI & Cybersecurity, USMS) : préparation des données, entraînement,
gel du modèle, API FastAPI, Docker, MLflow, DVC et monitoring.

> **Règle du gel `v1-freeze`** : plus aucun modèle, seuil ni prétraitement n'est modifié.
> Le jeu `test_v1` est évalué **une seule fois**, après le gel. Détails et empreintes :
> [`reports/model_freeze.md`](reports/model_freeze.md).

## 1. Modèle gelé (Random Forest)

| Élément | Valeur |
|---|---|
| Modèle | `RandomForestClassifier` (500 arbres, `class_weight="balanced"`, seed 42) |
| Features | 39 features handcrafted (`src/features/handcrafted.py`) |
| Prétraitement | `normalize_request` (`src/preprocessing/normalize.py`) |
| Artefact | `models/random_forest.joblib` (suivi par DVC, non versionné Git) |
| SHA-256 artefact | `BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17` |
| Seuil gelé | `0.5920564865853702` (optimisé sur la validation CSIC) |
| Enregistrement MLflow | `web-attack-random-forest`, version 1, alias `v1-freeze` |

### Données

| Fichier | Rôle | Lignes | SHA-256 |
|---|---|---:|---|
| `data/processed/train.csv` | entraînement CSIC | 10 676 | `C7F2…A479E7` |
| `data/processed/val.csv` | validation CSIC (choix du seuil) | 2 669 | `CE4E…E6EB5B7` |
| `data/juiceshop_lab/test_v1.csv` | test final Juice Shop, évalué une fois | 6 850 | `E3D6…E6450EC3B9` |

Le dataset brut `data/raw/csic2010/csic_database.csv` n'est pas versionné ; il est
nécessaire pour rejouer `build_csic` depuis zéro (voir `data/README.md`).

### Résultats

Validation CSIC (seuil 0,5921) : precision **0,9787**, recall **0,9946**, F1 **0,9866**.
Test final Juice Shop `test_v1` (6 850 requêtes, évalué une seule fois) :

| Precision | Recall | F1 | Accuracy | Faux positifs | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 0,3730 | 1,0000 | 0,5433 | 0,8206 | 20,1 % | 0,9872 |

Ce fort taux de faux positifs sur Juice Shop illustre l'écart de domaine CSIC →
Juice Shop et justifie le monitoring (dérive, seuil, labels terrain). Détails :
`reports/final_eval_test_v1.json`, `reports/rf_val_metrics.json`,
`reports/rf_feature_importances.csv`.

## 2. Architecture du dépôt

```text
web-attack-detection/
├── src/
│   ├── preprocessing/     normalize.py, build_csic.py (garde-fou anti-écrasement du gel)
│   ├── features/          handcrafted.py (39 features)
│   ├── models/            random_forest.py (entraînement + garde-fous gel)
│   ├── evaluation/        metrics.py, final_eval.py
│   └── tracking/          mlflow_logging.py, model_registry.py
├── models/                random_forest.joblib (DVC) + .dvc
├── serving/               API FastAPI, Dockerfile, requirements.txt, README.md
├── monitoring/            logs JSONL, drift_check, dashboard, feedback_eval, exporter Prometheus,
│                          alert_receiver + configs Prometheus/Grafana/Loki/Promtail/Alertmanager
├── tests/                 pytest (API, observabilité, monitoring, gel, features/interface)
├── reports/               métriques, figures, rapport de gel
├── dvc.yaml, params.yaml  pipeline DVC candidat v2 (sans toucher au gel)
├── docker-compose.yml     API + monitoring + Prometheus/Grafana/Loki/Alertmanager
└── .github/workflows/     CI GitHub Actions (tests + vérification du gel)
```

## 3. Installation et tests

Environnement cible du gel : **Python 3.11 + scikit-learn 1.6.1** (le pickle gelé
ne se charge pas avec scikit-learn 1.10 / Python 3.14).

```bash
# API + tests uniquement (léger, sans torch/transformers)
pip install -r requirements-test.txt

# Suite complète de tests (les tests dépendant du modèle gelé sont ignorés
# s'il est absent ; lien DVC : dvc pull)
pytest -q
```

Pour l'entraînement complet / notebooks (DistilBERT inclus) :
`pip install -r requirements.txt` (plus lourd).

## 4. API FastAPI

```bash
MODEL_PATH=models/random_forest.joblib \
  uvicorn serving.app.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
|---|---|
| `GET /health` | État, SHA-256 du modèle, seuil, source/version (`MODEL_SOURCE`) |
| `POST /predict` | Une requête brute (`method`/`url`/`body`) ou normalisée (`text`) |
| `POST /predict/batch` | 1 à 256 requêtes, mêmes formats |
| `POST /feedback` | Label terrain `{request_id, true_label}` pour évaluer en production |
| `GET /metrics` | Métriques Prometheus de l'API (requêtes HTTP, prédictions, latences, scores, feedback, infos modèle) |

Sécurité optionnelle par variables d'environnement : `API_KEY` (en-tête
`X-API-Key`), `RATE_LIMIT_PER_MINUTE` (par IP), `CORS_ORIGINS` (liste séparée
par des virgules). Chargement optionnel depuis MLflow avec repli fichier :
`MODEL_SOURCE=mlflow` (nécessite `mlflow` installé, `MLFLOW_TRACKING_URI`,
`MLFLOW_MODEL_NAME`, `MLFLOW_MODEL_ALIAS`). Détails : [`serving/README.md`](serving/README.md).

## 5. Docker

```bash
# API seule
docker build -f serving/Dockerfile -t web-attack-api:v1-freeze .
docker run --rm -p 8000:8000 web-attack-api:v1-freeze

# Stack complète : API, dashboard, drift-check et observabilité
docker compose up --build
```

| Service | URL locale | Rôle |
|---|---|---|
| `api` | http://127.0.0.1:8000/ | FastAPI (`/health`, `/predict`, `/predict/batch`, `/feedback`, `/metrics`) |
| `monitoring` | http://127.0.0.1:8501/ | Dashboard HTML autonome (thème clair) |
| `exporter` | http://127.0.0.1:9101/metrics | Métriques Prometheus de dérive PSI/KS et de feedback terrain |
| `prometheus` | http://127.0.0.1:9090/ | Collecte des métriques et évaluation des règles d'alerte |
| `alertmanager` | http://127.0.0.1:9093/ | Routage des alertes Prometheus vers `alert-receiver` |
| `grafana` | http://127.0.0.1:3000/ | Dashboards provisionnés (Prometheus + Loki), `admin` / `admin` |
| `loki` | http://127.0.0.1:3100/ | Stockage des logs JSONL (prédictions et feedback) |
| `promtail` | — | Collecte des logs JSONL du volume `monitoring_logs` vers Loki |
| `drift-check` | — | Vérification périodique PSI/KS (+ webhook externe optionnel) |

Le volume nommé `monitoring_logs` persiste `predictions.jsonl`,
`feedback.jsonl` et `alerts.jsonl` entre les redémarrages. Les volumes
`prometheus_data`, `alertmanager_data`, `loki_data` et `grafana_data`
conservent l'état des services d'observabilité. Pour changer le mot de passe
Grafana : `GRAFANA_ADMIN_PASSWORD=... docker compose up -d`.

## 6. Monitoring et observabilité

Chaque appel `/predict` est journalisé en JSONL (sans texte brut : longueur +
SHA-256 uniquement) dans `monitoring/logs/predictions.jsonl`. L'API expose aussi
`/metrics` (Prometheus) et un exportateur (`monitoring/exporter.py`) expose les
métriques de dérive et de feedback terrain.

```text
API FastAPI ──/metrics──┐
exporter ────/metrics───┴──► Prometheus ──► Grafana
                                 │
                                 ├──► Alertmanager ──► alert-receiver (alerts.jsonl)
                                 │                    (ou webhook Slack/Discord/n8n)
logs JSONL ──► Promtail ──► Loki ──► Grafana (logs)
```

```bash
# Synthèse + dérive PSI/KS vs référence ; code retour 1 si alerte
python -m monitoring.drift_check \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/report.json \
  --webhook-url "$WEBHOOK_URL"   # optionnel, appelé seulement en alerte

# Exportateur Prometheus (port 9101) ou affichage unique
python -m monitoring.exporter --port 9101 \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba
python -m monitoring.exporter --once

# Dashboard HTML autonome (thème clair, CSS/SVG intégrés)
python -m monitoring.dashboard \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/dashboard.html

# Serveur local avec régénération à chaque requête
python -m monitoring.dashboard --serve --port 8501

# Évaluation avec les labels terrain collectés via POST /feedback
python -m monitoring.feedback_eval
```

Le dashboard Grafana `Web Attack Detection - Random Forest v1-freeze`
(dossier `Web Attack Detection`) contient 16 panneaux : disponibilité API,
débit et latence, taux d'alertes, PSI/KS et statut de dérive, feedback terrain
(précision/rappel/F1), requêtes HTTP par statut, et logs Loki des prédictions
et labels. 7 règles d'alerte Prometheus sont fournies (API down, exportateur
down, dérive critique/modérée, erreurs 5xx, latence P95, F1 terrain faible).
Voir [`monitoring/README.md`](monitoring/README.md) pour le détail des
configs et des métriques.

## 7. MLOps : MLflow, DVC, CI et garde-fous

- **MLflow** : runs d'entraînement/évaluation RF et Model Registry
  (`mlflow_logging.py`, `model_registry.py`). Base locale `mlruns/mlflow.db`.
- **DVC** : `data/processed.dvc`, `models/random_forest.joblib.dvc`, et pipeline
  candidat `dvc.yaml` + `params.yaml` (sorties dans `data/processed_rf_v2/`,
  `models/candidates/`, `reports/rf_v2/` — jamais le gel). `dvc repro` nécessite
  le CSV brut CSIC absent du dépôt.
- **Garde-fous gel** :
  - `python -m src.models.random_forest` n'évalue plus `test_v1` par défaut
    (`--eval-test` explicite) et refuse d'écraser l'artefact gelé
    (`--allow-frozen-overwrite` requis) ;
  - `python -m src.preprocessing.build_csic` refuse d'écraser `train.csv`/`val.csv`
    gelés ;
  - l'API vérifie le SHA-256 du modèle au démarrage.
- **CI GitHub Actions** (`ci.yml`) : tests pytest + vérification des empreintes
  gelées et de la cohérence des constantes. Les fichiers suivis par DVC ne sont
  vérifiés que s'ils sont présents (sinon `SKIP` explicite).
- **Procédure v2** : [`docs/rf_v2_procedure.md`](docs/rf_v2_procedure.md).

## 8. Points de sécurité et limites

- **À faire hors code** : révoquer le `gdrive_client_secret` présent dans
  `.dvc/config.local` (fichier non versionné) et le régénérer ; ne jamais le committer.
- Le modèle est un composant d'**alerte/classification** : il ne bloque pas les
  requêtes et ne remplace pas un WAF.
- Écart de domaine important CSIC → Juice Shop (FPR 20,1 %) : surveiller dérive et
  faux positifs, collecter des labels terrain avant toute décision de seuil v2.
- DistilBERT et LogReg restent hors du focus de cette documentation ; leurs
  métriques/artefacts figurent dans `reports/` et `models/logreg_baseline.joblib`.
