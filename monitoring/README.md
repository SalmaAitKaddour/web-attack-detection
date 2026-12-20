# Monitoring — Web Attack Detection

Ce dossier contient le monitoring post-déploiement du modèle gelé `v1-freeze`
(Random Forest exposé par `serving/app/main.py`). Il ne modifie ni le modèle,
ni le seuil, ni le prétraitement.

## 1. Journal des prédictions

`POST /predict` ajoute une ligne JSONL par requête dans
`monitoring/logs/predictions.jsonl` (chemin modifiable via
`PREDICTION_LOG_PATH`, `PREDICTION_LOG_PATH=""` pour désactiver).

Champs : `timestamp`, `request_id`, `model`, `model_sha256`, `threshold`,
`label`, `score`, `latency_ms`, `input_mode`, `method`, `text_length`,
`text_sha256`. Le texte brut n'est pas stocké.

## 2. Rapport de dérive / synthèse

```bash
python -m monitoring.drift_check \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/report.json
```

- calcule volume, taux d'alertes, scores incertains, quantiles scores/latences,
  répartition par jour/modèle ;
- calcule PSI et KS par rapport à une référence (CSV ou JSONL) ;
- codes retour : `0` OK/avertissement, `1` alerte dérive, `2` aucune donnée.

## 3. Dashboard HTML

Génération d'un fichier autonome (CSS + SVG intégrés, aucune dépendance externe) :

```bash
python -m monitoring.drift_check  # optionnel : rapport JSON à part
python -m monitoring.dashboard \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/dashboard.html
```

Ou servir le dashboard en local avec régénération à chaque requête :

```bash
python -m monitoring.dashboard --serve --port 8501
# puis ouvrir http://127.0.0.1:8501/
```

Le dashboard affiche : KPI (volume, taux d'alertes, scores incertains, latence
p95), état de dérive PSI/KS, distribution des scores, évolution temporelle des
scores vs seuil, volume par jour, distribution des latences et les dernières
prédictions. `--refresh 30` (défaut) ajoute un rafraîchissement automatique du
HTML ; `--refresh 0` le désactive.

## 4. Alerting périodique (webhook)

`drift_check.py` accepte `--webhook-url URL` : si la dérive est en statut
`alert` (code retour 1), le rapport JSON est envoyé en POST vers l'URL (Slack,
Discord, n8n, etc.). Le webhook n'est **jamais** appelé hors alerte et une
erreur réseau n'empêche pas l'écriture du rapport local.

Exemple de cron toutes les 15 minutes :

```cron
*/15 * * * * cd /chemin/web-attack-detection && .venv/bin/python -m monitoring.drift_check \
  --log monitoring/logs/predictions.jsonl \
  --reference reports/final_eval_test_v1_predictions.csv \
  --reference-column random_forest_proba \
  --out monitoring/report.json --webhook-url "$WEBHOOK_URL" >> monitoring/logs/drift.log 2>&1
```

Avec Docker Compose (`docker compose up --build` à la racine), les services
`monitoring` (dashboard sur `:8501`) et `drift-check` tournent en continu et
partagent le volume `monitoring_logs`.

## 5. Boucle de labels terrain

`POST /feedback` enregistre `{"request_id": "...", "true_label": 0|1}` dans
`monitoring/logs/feedback.jsonl` (chemin `FEEDBACK_LOG_PATH`). Le script :

```bash
python -m monitoring.feedback_eval \
  --predictions monitoring/logs/predictions.jsonl \
  --feedback monitoring/logs/feedback.jsonl \
  --out monitoring/feedback_report.json
```

joint les prédictions et les labels par `request_id` et calcule précision,
rappel, F1, accuracy et matrice de confusion réels (code retour 2 si aucun
label apparié).

## Limites actuelles

- Le dashboard est une visualisation : pas d'authentification devant `--serve`.
- Les labels terrain doivent être fournis par un processus externe (lab,
  analyste) via `/feedback`.
- Le fichier `.dvc/config.local` contient un secret Google Drive en clair :
  à révoquer et remplacer par des secrets d'environnement/CI.
