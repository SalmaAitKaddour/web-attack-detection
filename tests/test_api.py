"""Tests de l'API FastAPI avec le Random Forest gelé (v1-freeze).

L'artefact gelé n'est pas versionné dans Git : fournir son chemin via la
variable d'environnement ``MODEL_PATH`` (ou placer le fichier gelé dans
``models/random_forest.joblib``). Les tests dépendant du modèle sont ignorés
si l'artefact gelé est absent ou ne correspond pas à l'empreinte du gel.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RF_SHA256 = "BD3D56D3E7A2D11FD7E5DD73A9CEE0672D68ECF2AB1AC6CA5133A8AADA196D17"

NORMAL_TEXT = "get /rest/products/search?q=apple"
ATTACK_TEXT = "get /rest/products/search?q=1' or 1=1--"
XSS_TEXT = "get /a?q=<script>alert(1)</script>"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _frozen_model_path() -> Path:
    env = os.environ.get("MODEL_PATH")
    return Path(env) if env else ROOT / "models" / "random_forest.joblib"


@pytest.fixture(scope="module")
def frozen_path() -> Path:
    path = _frozen_model_path()
    if not path.is_file() or _sha256(path) != EXPECTED_RF_SHA256:
        pytest.skip(
            "Modèle RF gelé absent ou empreinte différente : définir MODEL_PATH "
            "vers le random_forest.joblib gelé v1-freeze."
        )
    return path


@pytest.fixture(scope="module")
def client(frozen_path: Path):
    previous = os.environ.get("MODEL_PATH")
    os.environ["MODEL_PATH"] = str(frozen_path)
    try:
        from serving.app.main import app

        with TestClient(app) as test_client:
            yield test_client
    finally:
        if previous is None:
            os.environ.pop("MODEL_PATH", None)
        else:
            os.environ["MODEL_PATH"] = previous


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["freeze_tag"] == "v1-freeze"
    assert body["model_sha256"] == EXPECTED_RF_SHA256
    assert body["n_features"] == 39
    assert body["threshold"] == pytest.approx(0.5920564865853702)


@pytest.mark.parametrize(
    ("text", "expected_label"),
    [
        (NORMAL_TEXT, 0),
        (ATTACK_TEXT, 1),
        (XSS_TEXT, 1),
    ],
)
def test_predict_label_et_seuil(
    client: TestClient, text: str, expected_label: int
) -> None:
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == expected_label
    if expected_label == 1:
        assert body["score"] >= body["threshold"]
    else:
        assert body["score"] < body["threshold"]


def test_predict_champs_bruts_egal_texte_normalise(client: TestClient) -> None:
    raw = client.post(
        "/predict",
        json={"method": "GET", "url": "/rest/products/search?q=1' or 1=1--"},
    )
    normalized = client.post("/predict", json={"text": ATTACK_TEXT})
    assert raw.status_code == 200
    assert normalized.status_code == 200
    assert raw.json() == normalized.json()


def test_predict_url_encodee_est_normalisee(client: TestClient) -> None:
    response = client.post(
        "/predict",
        json={"method": "GET", "url": "/rest/products/search?q=%27%20or%201%3D1--"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == 1
    assert body["score"] >= body["threshold"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"method": "GET"},
        {"text": ""},
        {"text": "   "},
        {"url": ""},
        {"text": NORMAL_TEXT, "url": "/index.jsp"},
    ],
)
def test_predict_refuse_requete_invalide(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_chargeur_refuse_fichier_absent(tmp_path: Path) -> None:
    from serving.app.main import load_frozen_model

    with pytest.raises(FileNotFoundError):
        load_frozen_model(tmp_path / "absent.joblib")


def test_chargeur_refuse_modele_non_gele(tmp_path: Path) -> None:
    from serving.app.main import load_frozen_model

    fake = tmp_path / "random_forest.joblib"
    fake.write_bytes(b"pas le modele gele")
    with pytest.raises(ValueError, match="gelé"):
        load_frozen_model(fake)
