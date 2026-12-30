"""Tests de la boucle de labels terrain (/feedback + monitoring/feedback_eval.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from monitoring import feedback_eval
from serving.app import main as api
from serving.app.main import FrozenModel

FAKE_SHA = "A" * 64
FAKE_THRESHOLD = 0.5920564865853702


class _FakeClf:
    classes_ = [0, 1]

    def predict_proba(self, features):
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
    monkeypatch.setenv("FEEDBACK_LOG_PATH", str(tmp_path / "feedback.jsonl"))
    with TestClient(api.app) as test_client:
        yield test_client


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_feedback_endpoint_logs_label(client: TestClient, tmp_path: Path) -> None:
    prediction = client.post("/predict", json={"text": "get /index"})
    assert prediction.status_code == 200
    request_id = _read_jsonl(tmp_path / "predictions.jsonl")[0]["request_id"]

    response = client.post(
        "/feedback",
        json={"request_id": request_id, "true_label": 0},
    )
    assert response.status_code == 200
    assert response.json() == {
        "status": "recorded",
        "request_id": request_id,
        "true_label": 0,
    }
    rows = _read_jsonl(tmp_path / "feedback.jsonl")
    assert len(rows) == 1
    assert rows[0]["request_id"] == request_id
    assert rows[0]["true_label"] == 0
    assert rows[0]["timestamp"].endswith("+00:00")


def test_feedback_validates_payload(client: TestClient) -> None:
    assert client.post("/feedback", json={"request_id": "abc", "true_label": 2}).status_code == 422
    assert client.post("/feedback", json={"request_id": "", "true_label": 1}).status_code == 422


def test_feedback_disabled_with_empty_env(client: TestClient, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FEEDBACK_LOG_PATH", "")
    response = client.post("/feedback", json={"request_id": "abc", "true_label": 1})
    assert response.status_code == 200
    assert not (tmp_path / "feedback.jsonl").exists()


def test_feedback_eval_computes_metrics_and_exit_code(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.jsonl"
    feedback = tmp_path / "feedback.jsonl"
    predictions.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"request_id": "r1", "label": 1, "score": 0.9},
                {"request_id": "r2", "label": 1, "score": 0.7},
                {"request_id": "r3", "label": 0, "score": 0.2},
                {"request_id": "r4", "label": 0, "score": 0.1},
                {"request_id": "r5", "label": 1, "score": 0.6},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    feedback.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"request_id": "r1", "true_label": 1},  # TP
                {"request_id": "r2", "true_label": 0},  # FP
                {"request_id": "r3", "true_label": 1},  # FN
                {"request_id": "r4", "true_label": 0},  # TN
                {"request_id": "inconnu", "true_label": 1},  # ignoré (absent)
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = feedback_eval.evaluate(predictions, feedback)
    assert report["n_matched"] == 4
    assert report["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert report["metrics"]["precision"] == pytest.approx(0.5)
    assert report["metrics"]["recall"] == pytest.approx(0.5)
    assert report["metrics"]["f1"] == pytest.approx(0.5)
    assert report["metrics"]["accuracy"] == pytest.approx(0.5)

    out = tmp_path / "feedback_report.json"
    assert feedback_eval.main(
        ["--predictions", str(predictions), "--feedback", str(feedback), "--out", str(out)]
    ) == 0
    assert out.is_file()

    empty_feedback = tmp_path / "empty.jsonl"
    assert feedback_eval.main(
        ["--predictions", str(predictions), "--feedback", str(empty_feedback)]
    ) == 2
