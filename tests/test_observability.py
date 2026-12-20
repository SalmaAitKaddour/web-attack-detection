"""Tests de la stack d'observabilité : /metrics Prometheus, exportateur, alertes."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from monitoring import alert_receiver, exporter
from serving.app import main as api
from serving.app.main import FrozenModel

FAKE_SHA = "B" * 64
FAKE_THRESHOLD = 0.5920564865853702


class _FakeClf:
    classes_ = [0, 1]

    def predict_proba(self, features):
        return [[0.1, 0.9] for _ in range(len(features))]


def _fake_frozen() -> FrozenModel:
    return FrozenModel(
        model=_FakeClf(),
        threshold=FAKE_THRESHOLD,
        sha256=FAKE_SHA,
        positive_index=1,
        path=Path("fake.joblib"),
    )


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "load_frozen_model", lambda path: _fake_frozen())
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "fake.joblib"))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    monkeypatch.setenv("FEEDBACK_LOG_PATH", str(tmp_path / "feedback.jsonl"))
    with TestClient(api.app) as test_client:
        yield test_client


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_api_metrics_endpoint_exposes_prometheus_metrics(client: TestClient) -> None:
    assert client.post("/predict", json={"text": "get /index"}).status_code == 200
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "web_attack_predictions_total" in body
    assert "web_attack_prediction_score_bucket" in body
    assert "web_attack_http_requests_total" in body
    assert "web_attack_model_info" in body
    assert "web_attack_model_threshold" in body
    assert FAKE_SHA in body


def test_api_metrics_feedback_counter(client: TestClient) -> None:
    assert client.post(
        "/feedback", json={"request_id": "req-1", "true_label": 1}
    ).status_code == 200
    body = client.get("/metrics").text
    assert 'web_attack_feedback_total{true_label="1"}' in body


def test_exporter_builds_drift_and_feedback_metrics(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [
            {
                "request_id": "r1",
                "score": 0.95,
                "label": 1,
                "latency_ms": 12.0,
                "model_sha256": FAKE_SHA,
            },
            {
                "request_id": "r2",
                "score": 0.98,
                "label": 1,
                "latency_ms": 15.0,
                "model_sha256": FAKE_SHA,
            },
        ],
    )
    feedback = tmp_path / "feedback.jsonl"
    _write_jsonl(
        feedback,
        [
            {"request_id": "r1", "true_label": 1},
            {"request_id": "r2", "true_label": 0},
        ],
    )
    reference = tmp_path / "ref.csv"
    reference.write_text(
        "random_forest_proba\n0.05\n0.10\n0.15\n0.20\n", encoding="utf-8"
    )

    text = exporter.build_metrics_text(
        log_path=predictions,
        reference_path=reference,
        reference_column="random_forest_proba",
        feedback_path=feedback,
    )
    assert "web_attack_logged_predictions 2" in text
    assert 'web_attack_logged_model_predictions{model_sha256="' + FAKE_SHA + '"} 2' in text
    assert 'web_attack_drift_status{status="alert"} 1' in text
    assert "web_attack_drift_psi " in text
    assert "web_attack_drift_ks " in text
    assert "web_attack_feedback_matched 2" in text
    assert "web_attack_feedback_precision 0.500000" in text
    assert "web_attack_feedback_recall 1.000000" in text
    assert "web_attack_feedback_f1 0.666667" in text
    assert "web_attack_exporter_last_scrape_success 1" in text


def test_exporter_http_endpoint(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    _write_jsonl(
        predictions,
        [{"request_id": "r1", "score": 0.3, "label": 0, "latency_ms": 5.0}],
    )
    text = exporter.build_metrics_text(
        log_path=predictions,
        reference_path=None,
        feedback_path=None,
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), exporter.make_handler(lambda: text)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/metrics"
        with urllib.request.urlopen(url, timeout=5) as response:
            body = response.read().decode("utf-8")
            assert response.status == 200
            assert "web_attack_logged_predictions 1" in body
    finally:
        server.shutdown()
        server.server_close()


def test_alert_receiver_appends_alert_jsonl(tmp_path: Path) -> None:
    out = tmp_path / "alerts.jsonl"
    payload = {
        "receiver": "webhook",
        "status": "firing",
        "groupKey": '{}:{alertname="WebAttackModelDriftCritical"}',
        "commonLabels": {"alertname": "WebAttackModelDriftCritical", "severity": "critical"},
        "commonAnnotations": {"summary": "Dérive critique des scores (PSI/KS)"},
        "alerts": [
            {
                "status": "firing",
                "labels": {
                    "alertname": "WebAttackModelDriftCritical",
                    "severity": "critical",
                },
                "annotations": {"summary": "Dérive critique des scores (PSI/KS)"},
                "startsAt": "2026-12-20T12:00:00Z",
                "endsAt": "0001-01-01T00:00:00Z",
            }
        ],
    }
    record = alert_receiver.append_alert_record(payload, out)
    assert record["notification"]["status"] == "firing"
    assert record["notification"]["alerts"][0]["alertname"] == "WebAttackModelDriftCritical"
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["source"] == "alertmanager"


def test_grafana_dashboard_provisionnee_et_valide() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    dashboard = json.loads(
        (root / "monitoring/grafana/dashboards/rf_v1_freeze.json").read_text(
            encoding="utf-8"
        )
    )
    assert dashboard["uid"] == "web-attack-rf-v1"
    assert len(dashboard["panels"]) == 16
    ids = [panel["id"] for panel in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    titles = [panel["title"] for panel in dashboard["panels"]]
    assert any("Dérive" in title for title in titles)
    assert any("Loki" in title for title in titles)
    assert dashboard["time"]["from"] == "now-6h"
    by_title = {panel["title"]: panel for panel in dashboard["panels"]}
    drift_status_expr = by_title["Statut dérive"]["targets"][0]["expr"]
    assert 'sum(web_attack_drift_status{status="alert"})' in drift_status_expr
    alert_rate_expr = by_title["Taux d'alertes"]["targets"][0]["expr"]
    assert "or vector(0)" in alert_rate_expr
    for filename in (
        "monitoring/prometheus/prometheus.yml",
        "monitoring/prometheus/alerts.yml",
        "monitoring/alertmanager/alertmanager.yml",
        "monitoring/loki/loki.yml",
        "monitoring/promtail/promtail.yml",
        "monitoring/grafana/provisioning/datasources/datasources.yml",
        "monitoring/grafana/provisioning/dashboards/dashboards.yml",
    ):
        assert (root / filename).is_file(), filename
