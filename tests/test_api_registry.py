"""Tests du chargement optionnel du RF gelé depuis MLflow Model Registry."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from serving.app import main as api
from serving.app.main import EXPECTED_RF_SHA256


class _FakeClf:
    classes_ = [0, 1]
    n_features_in_ = 39


class _FakeVersion:
    version = "1"
    run_id = "run-1"
    tags = {"model_sha256": EXPECTED_RF_SHA256, "threshold": "0.5920564865853702"}


def _install_fake_mlflow(monkeypatch, version=_FakeVersion(), clf=None):
    saved: list[str] = []

    class FakeClient:
        def __init__(self, tracking_uri=None):
            self.tracking_uri = tracking_uri

        def get_model_version_by_alias(self, name, alias):
            saved.append(f"{name}@{alias}")
            return version

    mlflow = types.ModuleType("mlflow")
    mlflow.MlflowClient = FakeClient  # type: ignore[attr-defined]
    mlflow.set_tracking_uri = lambda uri: saved.append(uri)  # type: ignore[attr-defined]
    mlflow.sklearn = types.SimpleNamespace(  # type: ignore[attr-defined]
        load_model=lambda uri: (saved.append(uri), clf or _FakeClf())[1]
    )
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    return saved


def test_registry_loader_returns_frozen_model(monkeypatch) -> None:
    saved = _install_fake_mlflow(monkeypatch)
    frozen = api.load_frozen_model_from_registry()
    assert frozen.sha256 == EXPECTED_RF_SHA256
    assert frozen.threshold == pytest.approx(0.5920564865853702)
    assert frozen.source == "mlflow"
    assert frozen.model_version == "1"
    assert any(item.endswith("@v1-freeze") for item in saved)
    assert "models:/web-attack-random-forest@v1-freeze" in saved


def test_registry_loader_rejects_wrong_sha(monkeypatch) -> None:
    version = _FakeVersion()
    version.tags = {"model_sha256": "B" * 64, "threshold": "0.5"}
    _install_fake_mlflow(monkeypatch, version=version)
    with pytest.raises(ValueError, match="gelé"):
        api.load_frozen_model_from_registry()


def test_registry_loader_requires_mlflow(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(RuntimeError, match="MLflow n'est pas installé"):
        api.load_frozen_model_from_registry()


def test_lifespan_falls_back_to_file_when_mlflow_fails(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    fake = api.FrozenModel(
        model=_FakeClf(),
        threshold=0.5,
        sha256=EXPECTED_RF_SHA256,
        positive_index=1,
        path=tmp_path / "modele.joblib",
    )
    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    monkeypatch.setenv("PREDICTION_LOG_PATH", "")
    monkeypatch.setattr(
        api,
        "load_frozen_model_from_registry",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("registre indisponible")),
    )
    monkeypatch.setattr(api, "load_frozen_model", lambda path: fake)
    with TestClient(api.app) as client:
        body = client.get("/health").json()
    assert body["model_source"] == "file"
    assert body["model_sha256"] == EXPECTED_RF_SHA256


def test_invalid_model_source_is_rejected(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_SOURCE", "invalide")
    with pytest.raises(ValueError, match="MODEL_SOURCE"):
        with TestClient(api.app):
            pass
