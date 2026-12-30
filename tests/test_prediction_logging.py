"""Tests de la journalisation des prédictions dans /predict (monitoring P0.1).

Utilise un faux modèle gelé pour ne dépendre ni du joblib gelé ni de la
version de scikit-learn.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.app import main as api
from serving.app.main import FrozenModel

FAKE_SHA = "A" * 64
FAKE_THRESHOLD = 0.5920564865853702


class _FakeClf:
    classes_ = [0, 1]

    def predict_proba(self, features):
        # Probabilité d'injection constante de 0,8 -> label 1 au seuil gelé.
        return [[0.2, 0.8] for _ in range(len(features))]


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
    with TestClient(api.app) as test_client:
        yield test_client


def _read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_predict_raw_logs_one_jsonl_record(client: TestClient, tmp_path: Path) -> None:
    response = client.post(
        "/predict",
        json={"method": "GET", "url": "/rest/products/search?q=1' or 1=1--"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == 1
    assert body["score"] == pytest.approx(0.8)
    assert body["threshold"] == pytest.approx(FAKE_THRESHOLD)

    records = _read_lines(tmp_path / "predictions.jsonl")
    assert len(records) == 1
    rec = records[0]
    assert rec["model_sha256"] == FAKE_SHA
    assert rec["threshold"] == pytest.approx(FAKE_THRESHOLD)
    assert rec["label"] == 1
    assert rec["score"] == pytest.approx(0.8)
    assert rec["input_mode"] == "raw"
    assert rec["method"] == "get"
    assert rec["text_length"] > 0
    assert len(rec["text_sha256"]) == 64
    assert rec["latency_ms"] >= 0
    assert len(rec["request_id"]) == 32
    assert rec["timestamp"].endswith("+00:00")


def test_predict_text_mode_is_logged(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/predict", json={"text": "get /rest/products/search?q=apple"})
    assert response.status_code == 200
    records = _read_lines(tmp_path / "predictions.jsonl")
    assert len(records) == 1
    assert records[0]["input_mode"] == "text"
    assert records[0]["method"] == "get"


def test_logging_disabled_with_empty_env(client: TestClient, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PREDICTION_LOG_PATH", "")
    response = client.post("/predict", json={"text": "get /index"})
    assert response.status_code == 200
    assert not (tmp_path / "predictions.jsonl").exists()


def test_logging_failure_does_not_break_predict(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    directory = tmp_path / "not_a_file"
    directory.mkdir()
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(directory))
    response = client.post("/predict", json={"text": "get /index"})
    assert response.status_code == 200
    assert response.json()["label"] == 1


def test_batch_predict_logs_each_item(client: TestClient, tmp_path: Path) -> None:
    response = client.post(
        "/predict/batch",
        json={
            "items": [
                {"text": "get /rest/products/search?q=apple"},
                {"method": "POST", "url": "/rest/user/login", "body": "email=a@b.c"},
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["n"] == 2
    assert len(body["results"]) == 2
    assert all(item["label"] == 1 for item in body["results"])

    records = _read_lines(tmp_path / "predictions.jsonl")
    assert len(records) == 2
    assert [r["batch_index"] for r in records] == [0, 1]
    assert records[0]["input_mode"] == "text"
    assert records[1]["input_mode"] == "raw"


def test_batch_predict_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"items": []})
    assert response.status_code == 422


def test_api_key_enforced_when_configured(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "secret-test")
    denied = client.post("/predict", json={"text": "get /index"})
    assert denied.status_code == 401
    allowed = client.post(
        "/predict",
        json={"text": "get /index"},
        headers={"X-API-Key": "secret-test"},
    )
    assert allowed.status_code == 200


def test_rate_limit_enforced_when_configured(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    api._rate_buckets.clear()
    try:
        assert client.post("/predict", json={"text": "get /index"}).status_code == 200
        assert client.post("/predict", json={"text": "get /index"}).status_code == 200
        assert client.post("/predict", json={"text": "get /index"}).status_code == 429
    finally:
        api._rate_buckets.clear()
