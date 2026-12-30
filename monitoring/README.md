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

- **Stack Docker complète (API + monitoring + Grafana)**
  (`docker compose up --build` à la racine) : 10 services —
  `api`, `monitoring` (dashboard HTML), `drift-check`, `exporter`,
  `prometheus`, `alertmanager`, `alert-receiver`, `loki`, `promtail`,
  `grafana` (http://127.0.0.1:3000/, `admin`/`admin` par défaut). Grafana
  provisionne automatiquement les datasources Prometheus/Loki et le dashboard
  `web-attack-rf-v1` ; les alertes Prometheus passent par Alertmanager vers
  `alert-receiver` (journal `alerts.jsonl`) ou peuvent être redirigées vers un
  webhook externe dans `monitoring/alertmanager/alertmanager.yml`.

## 6. Stack Prometheus / Grafana / Loki / Alertmanager

```text
API FastAPI ──/metrics──┐
exporter ────/metrics───┴──► Prometheus ──► Grafana
                                 │
                                 ├──► Alertmanager ──► alert-receiver (alerts.jsonl)
                                 │                    (ou webhook externe)
logs JSONL ──► Promtail ──► Loki ──► Grafana
```

- **API (`GET /metrics`)** : compteurs et histogrammes Prometheus
  (`web_attack_http_requests_total`, `web_attack_http_request_duration_seconds`,
  `web_attack_predictions_total`, `web_attack_prediction_score`,
  `web_attack_prediction_latency_seconds`, `web_attack_feedback_total`,
  `web_attack_model_info`, `web_attack_model_threshold`) plus métriques
  process Python par défaut.
- **Exportateur (`monitoring/exporter.py`, port 9101)** : expose à chaque scrape
  le volume journalisé, le taux d'alertes, les quantiles de scores/latences,
  PSI/KS et statut de dérive, les métriques de feedback terrain et l'état du
  dernier calcul. En local :
  ```bash
  python -m monitoring.exporter --port 9101 \\
    --reference reports/final_eval_test_v1_predictions.csv \\
    --reference-column random_forest_proba
  python -m monitoring.exporter --once   # affiche les métriques et quitte
  ```
- **Prometheus** (`monitoring/prometheus/prometheus.yml`, `alerts.yml`) :
  scrape l'API, l'exportateur, Alertmanager, Loki et lui-même toutes les 15 s.
  7 règles d'alerte : `WebAttackApiDown`, `WebAttackExporterDown`,
  `WebAttackModelDriftCritical`, `WebAttackModelDriftWarning`,
  `WebAttackHighErrorRate`, `WebAttackHighLatencyP95`,
  `WebAttackLowFeedbackF1`.
- **Alertmanager** (`monitoring/alertmanager/alertmanager.yml`) : regroupe et
  route les alertes vers `alert-receiver` (`monitoring/alert_receiver.py`,
  port 5005), qui ajoute chaque notification dans
  `monitoring/logs/alerts.jsonl` et expose `/health`. Pour Slack/Discord/n8n,
  remplacer l'URL du receiver par le webhook externe.
- **Loki + Promtail** (`monitoring/loki/loki.yml`,
  `monitoring/promtail/promtail.yml`) : Promtail lit
  `/var/log/web-attack/predictions.jsonl` et `feedback.jsonl` (volume partagé
  `monitoring_logs`), ajoute les labels `job=web_attack`, `log_type`, `label`,
  `input_mode`, `true_label` et pousse vers Loki.
- **Grafana** (`monitoring/grafana/`) : datasources `Prometheus` et `Loki`
  provisionnées, dashboard `web-attack-rf-v1` dans le dossier
  `Web Attack Detection` (16 panneaux : API, débit, latences, taux d'alertes,
  PSI/KS, statut de dérive, feedback F1/précision/rappel, requêtes par statut,
  logs récents des prédictions et labels). Accès local :
  http://127.0.0.1:3000/ (`admin`/`admin`, surcharger
  `GRAFANA_ADMIN_PASSWORD`).

Requêtes utiles :

```bash
# Vérifier les cibles Prometheus
curl -s http://127.0.0.1:9090/api/v1/targets
# Vérifier les règles chargées
curl -s http://127.0.0.1:9090/api/v1/rules
# Vérifier les alertes actives Alertmanager
curl -s http://127.0.0.1:9093/api/v2/alerts
# Logs de prédiction dans Loki
curl -sG http://127.0.0.1:3100/loki/api/v1/query_range \\
  --data-urlencode 'query={job="web_attack", log_type="predictions"}' \\
  --data-urlencode "start=$(($(date +%s)-3600))000000000" \\
  --data-urlencode "end=$(date +%s)000000000"
```

Configuration : `monitoring/prometheus/`, `monitoring/alertmanager/`,
`monitoring/loki/`, `monitoring/promtail/`, `monitoring/grafana/`. Pour
désactiver complètement une pile et ses volumes : `docker compose down -v`
(attention : supprime aussi les journaux persistés).

## Limites actuelles

- Le dashboard autonome `--serve` et Grafana n'ont pas de SSO
  d'entreprise : changer le mot de passe Grafana par défaut et ne pas exposer
  les ports publiquement sans protection.
- Les labels terrain doivent être fournis par un processus externe (lab,
  analyste) via `/feedback`.
- Le fichier `.dvc/config.local` contient un secret Google Drive en clair :
  à révoquer et remplacer par des secrets d'environnement/CI.
